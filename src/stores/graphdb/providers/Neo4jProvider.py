import logging
from typing import List, Optional

from neo4j import AsyncGraphDatabase

from ..GraphDBInterface import GraphDBInterface


class Neo4jProvider(GraphDBInterface):

    def __init__(self, uri: str, user: str, password: str, database: str = "neo4j"):
        self.uri = uri
        self.auth = (user, password)
        self.database = database
        self.driver = None
        self.logger = logging.getLogger("uvicorn")

    # ───────────────────────────── lifecycle ─────────────────────────────

    async def connect(self) -> None:
        self.driver = AsyncGraphDatabase.driver(self.uri, auth=self.auth)
        await self.driver.verify_connectivity()          # fail fast
        await self.ensure_schema()
        self.logger.info("Connected to Neo4j at %s", self.uri)

    async def disconnect(self) -> None:
        if self.driver is not None:
            await self.driver.close()
            self.driver = None
            self.logger.info("Disconnected from Neo4j")

    def _require_driver(self):
        if self.driver is None:
            raise RuntimeError("Neo4jProvider is not connected. Call connect() first.")
        return self.driver

    async def ensure_schema(self) -> None:
        queries = [
            "CREATE CONSTRAINT entity_key IF NOT EXISTS "
            "FOR (e:Entity) REQUIRE (e.project_id, e.name) IS UNIQUE",
            "CREATE CONSTRAINT chunk_key IF NOT EXISTS "
            "FOR (c:Chunk) REQUIRE (c.project_id, c.chunk_id) IS UNIQUE",
            "CREATE INDEX chunk_asset IF NOT EXISTS "
            "FOR (c:Chunk) ON (c.project_id, c.asset_id)",
        ]
        async with self._require_driver().session(database=self.database) as s:
            for q in queries:
                await (await s.run(q)).consume()

    # ───────────────────────────── writes ─────────────────────────────

    async def upsert_graph(self, project_id: str, chunk_id: int, asset_id: int,
                           entities: list, relations: list) -> None:
        async with self._require_driver().session(database=self.database) as s:
            await s.execute_write(
                self._upsert_tx, project_id, int(chunk_id), int(asset_id),
                entities, relations,
            )

    @staticmethod
    async def _upsert_tx(tx, project_id, chunk_id, asset_id, entities, relations):
        await (await tx.run(
            """
            MERGE (c:Chunk {project_id: $pid, chunk_id: $cid})
                SET c.asset_id = $aid
            WITH c
            UNWIND $entities AS ent
            MERGE (e:Entity {project_id: $pid, name: ent.name})
                ON CREATE SET e.type = coalesce(ent.type, 'Other')
            MERGE (c)-[:MENTIONS]->(e)
            """,
            pid=project_id, cid=chunk_id, aid=asset_id, entities=entities,
        )).consume()

        if relations:
            await (await tx.run(
                """
                UNWIND $rels AS r
                MATCH (a:Entity {project_id: $pid, name: r.source})
                MATCH (b:Entity {project_id: $pid, name: r.target})
                MERGE (a)-[x:RELATED_TO {type: coalesce(r.type, 'related')}]->(b)
                    ON CREATE SET x.evidence_chunk_id = $cid
                """,
                pid=project_id, cid=chunk_id, rels=relations,
            )).consume()

    # ───────────────────────────── search ─────────────────────────────

    async def search(self, project_id: str, query: str,
                     seed_chunk_ids: Optional[list] = None,
                     max_hops: int = 2, limit: int = 20) -> List[dict]:
        """Entities come from two places: names found in the question, and
        entities mentioned by the seed chunks (top vector hits). From those
        entities we walk RELATED_TO up to `max_hops`, then score every chunk
        that mentions a reached entity: closer entities count more."""
        hops = max(0, min(int(max_hops), 3))      # cannot be a parameter in a pattern
        normalized_query = " ".join((query or "").lower().split())
        seeds = [int(i) for i in (seed_chunk_ids or [])]

        cypher = f"""
            CALL {{
                MATCH (e:Entity {{project_id: $pid}})
                WHERE size(e.name) >= 3 AND $q CONTAINS e.name
                RETURN e
                UNION
                MATCH (s:Chunk {{project_id: $pid}})
                WHERE s.chunk_id IN $seeds
                MATCH (s)-[:MENTIONS]->(e:Entity)
                RETURN e
            }}
            WITH DISTINCT e
            MATCH p = (e)-[:RELATED_TO*0..{hops}]-(f:Entity {{project_id: $pid}})
            WITH f, min(length(p)) AS dist
            MATCH (c:Chunk {{project_id: $pid}})-[:MENTIONS]->(f)
            WITH c, count(DISTINCT f) AS entities, sum(1.0 / (1 + dist)) AS score
            RETURN c.chunk_id AS chunk_id, score, entities
            ORDER BY score DESC, chunk_id ASC
            LIMIT $limit
        """
        async with self._require_driver().session(database=self.database) as s:
            result = await s.run(cypher, pid=project_id, q=normalized_query,
                                 seeds=seeds, limit=int(limit))
            return [dict(r) async for r in result]

    # ───────────────────────────── deletes ─────────────────────────────

    async def delete_by_asset(self, project_id: str, asset_id: int) -> int:
        async with self._require_driver().session(database=self.database) as s:
            result = await s.run(
                """
                MATCH (c:Chunk {project_id: $pid, asset_id: $aid})
                WITH collect(c) AS cs, count(c) AS n
                FOREACH (x IN cs | DETACH DELETE x)
                RETURN n
                """,
                pid=project_id, aid=int(asset_id),
            )
            record = await result.single()
            # entities that no chunk mentions anymore
            await (await s.run(
                "MATCH (e:Entity {project_id: $pid}) "
                "WHERE NOT (e)<-[:MENTIONS]-() DETACH DELETE e",
                pid=project_id,
            )).consume()
            return record["n"] if record else 0

    async def delete_project(self, project_id: str) -> int:
        async with self._require_driver().session(database=self.database) as s:
            result = await s.run(
                """
                MATCH (c:Chunk {project_id: $pid})
                WITH collect(c) AS cs, count(c) AS n
                FOREACH (x IN cs | DETACH DELETE x)
                RETURN n
                """,
                pid=project_id,
            )
            record = await result.single()
            await (await s.run(
                "MATCH (e:Entity {project_id: $pid}) DETACH DELETE e", pid=project_id
            )).consume()
            return record["n"] if record else 0