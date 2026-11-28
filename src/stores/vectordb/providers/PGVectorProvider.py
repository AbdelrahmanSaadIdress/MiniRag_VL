import json
import logging
import re
from typing import List

from helpers import get_settings

from ..VectorDBInterface import VectorDBInterface
from ..VectorDBEnums import (DistanceMethodEnums, PgVectorDistanceMethodEnums,
                             PgVectorTableSchemeEnums, PgVectorIndexTypeEnums)
from ..RetrievedDocument import RetrievedDocument
from sqlalchemy.sql import text as sql_text

_NAME_RE = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")

# distance method -> (index operator class, query operator, score expression)
# <=>  cosine distance          score = 1 - distance
# <#>  negative inner product   score = -(distance)  (higher = more similar)
_DISTANCE = {
    DistanceMethodEnums.COSINE.value: ("vector_cosine_ops", "<=>", "1 - ({v} <=> {q})"),
    DistanceMethodEnums.DOT.value:    ("vector_ip_ops",     "<#>", "-({v} <#> {q})"),
}


def _vector_literal(vector) -> str:
    return "[" + ",".join(str(float(v)) for v in vector) + "]"


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, default=str) if value is not None else "{}"


class PgVectorProvider(VectorDBInterface):

    def __init__(self, db_client, default_vector_size: int = 786,
                 distance_method: str = None, index_method: str = None,
                 index_threshold: int = 100):
        self.db_client = db_client
        self.default_vector_size = default_vector_size
        self.index_threshold = index_threshold or 100

        method = (distance_method or DistanceMethodEnums.COSINE.value).lower()
        if method not in _DISTANCE:
            raise ValueError(f"Unsupported distance method for pgvector: {distance_method}")
        self.index_ops, self.operator, self._score_tpl = _DISTANCE[method]

        index_type = (index_method or get_settings().VECTOR_DB_INDEX_METHOD or
                      PgVectorIndexTypeEnums.HNSW.value).lower()
        if index_type not in {e.value for e in PgVectorIndexTypeEnums}:
            raise ValueError(f"Unsupported pgvector index method: {index_method}")
        self.index_type = index_type

        self.default_index_name = lambda collection_name: f"{collection_name}_vector_idx"
        self.logger = logging.getLogger("uvicorn")

    # ───────────────────────────── helpers ─────────────────────────────

    @staticmethod
    def _name(collection_name: str) -> str:
        """Collection names are interpolated into SQL, so validate them once here."""
        if not _NAME_RE.match(collection_name or ""):
            raise ValueError(f"Invalid collection name: {collection_name!r}")
        return collection_name

    def create_collection_name(self, project_id: str) -> str:
        return f"collection_{project_id}".strip().lower()

    # ───────────────────────────── lifecycle ─────────────────────────────

    async def connect(self):
        async with self.db_client() as session:
            try:
                await session.execute(sql_text("CREATE EXTENSION IF NOT EXISTS vector"))
                await session.commit()
            except Exception as e:
                self.logger.warning("Vector extension setup: %s", e)
                await session.rollback()

    async def disconnect(self):
        pass

    # ───────────────────────────── collections ─────────────────────────────

    async def is_collection_existed(self, collection_name: str) -> bool:
        async with self.db_client() as session:
            result = await session.execute(
                sql_text("SELECT EXISTS (SELECT 1 FROM pg_tables "
                         "WHERE schemaname = current_schema() AND tablename = :name)"),
                {"name": collection_name},
            )
            return bool(result.scalar_one())

    async def list_all_collections(self) -> List:
        async with self.db_client() as session:
            result = await session.execute(
                sql_text("SELECT tablename FROM pg_tables "
                         "WHERE schemaname = current_schema() "
                         "AND tablename LIKE :prefix ESCAPE '\\'"),
                {"prefix": "collection\\_%"},
            )
            return result.scalars().all()

    async def get_collection_info(self, collection_name: str) -> dict:
        empty = {
            "exist": False,
            "table_info": {"schemaname": "", "tablename": "", "tableowner": "",
                           "tablespace": "", "hasindexes": ""},
            "record_count": 0,
        }
        name = self._name(collection_name)
        if not await self.is_collection_existed(name):
            self.logger.warning("Collection %s does not exist", name)
            return empty

        async with self.db_client() as session:
            info = (await session.execute(
                sql_text("SELECT schemaname, tablename, tableowner, tablespace, hasindexes "
                         "FROM pg_tables WHERE schemaname = current_schema() AND tablename = :n"),
                {"n": name},
            )).fetchone()
            if not info:
                return empty
            count = (await session.execute(sql_text(f"SELECT COUNT(*) FROM {name}"))).scalar_one()

        return {
            "exist": True,
            "table_info": {
                "schemaname": info[0], "tablename": info[1], "tableowner": info[2],
                "tablespace": info[3], "hasindexes": info[4],
            },
            "record_count": count,
        }

    async def delete_collection(self, collection_name: str):
        name = self._name(collection_name)
        if not await self.is_collection_existed(name):
            self.logger.info("Collection %s does not exist", name)
            return False

        async with self.db_client() as session:
            async with session.begin():
                self.logger.info("Deleting collection: %s", name)
                await session.execute(sql_text(f"DROP TABLE IF EXISTS {name}"))
        return True

    async def create_collection(self, collection_name: str,
                                embedding_size: int,
                                do_reset: bool = False):
        name = self._name(collection_name)
        if do_reset:
            await self.delete_collection(name)

        if await self.is_collection_existed(name):
            self.logger.info("Collection %s already exists", name)
            return False

        self.logger.info("Creating collection: %s", name)
        P = PgVectorTableSchemeEnums
        create_sql = sql_text(
            f"CREATE TABLE {name} ("
            f"{P.ID.value} bigserial PRIMARY KEY, "
            f"{P.TEXT.value} text, "
            f"{P.VECTOR.value} vector({int(embedding_size)}), "
            f"{P.METADATA.value} jsonb DEFAULT '{{}}', "
            f"{P.CHUNK_ID.value} integer NOT NULL UNIQUE "
            f"REFERENCES chunks(id) ON DELETE CASCADE"
            f")"
        )
        async with self.db_client() as session:
            async with session.begin():
                await session.execute(create_sql)
        return True

    # ───────────────────────────── index ─────────────────────────────

    async def is_index_existed(self, collection_name: str) -> bool:
        index_name = self.default_index_name(self._name(collection_name))
        async with self.db_client() as session:
            result = await session.execute(
                sql_text("SELECT 1 FROM pg_indexes "
                         "WHERE schemaname = current_schema() "
                         "AND tablename = :t AND indexname = :i"),
                {"t": collection_name, "i": index_name},
            )
            return result.scalar_one_or_none() is not None

    async def create_vector_index(self, collection_name: str):
        name = self._name(collection_name)
        if await self.is_index_existed(name):
            return False

        async with self.db_client() as session:
            async with session.begin():
                count = (await session.execute(sql_text(f"SELECT COUNT(*) FROM {name}"))).scalar_one()
                if count < self.index_threshold:
                    return False

                self.logger.info("START: creating vector index for %s", name)
                await session.execute(sql_text(
                    f"CREATE INDEX IF NOT EXISTS {self.default_index_name(name)} ON {name} "
                    f"USING {self.index_type} ({PgVectorTableSchemeEnums.VECTOR.value} {self.index_ops})"
                ))
                self.logger.info("END: created vector index for %s", name)
        return True

    # ───────────────────────────── inserts ─────────────────────────────

    def _upsert_sql(self, name: str):
        P = PgVectorTableSchemeEnums
        return sql_text(
            f"INSERT INTO {name} ({P.TEXT.value}, {P.VECTOR.value}, "
            f"{P.METADATA.value}, {P.CHUNK_ID.value}) "
            "VALUES (:text, CAST(CAST(:vector AS text) AS vector), "
            "CAST(:metadata AS jsonb), :chunk_id) "
            f"ON CONFLICT ({P.CHUNK_ID.value}) DO UPDATE SET "
            f"{P.TEXT.value} = EXCLUDED.{P.TEXT.value}, "
            f"{P.VECTOR.value} = EXCLUDED.{P.VECTOR.value}, "
            f"{P.METADATA.value} = EXCLUDED.{P.METADATA.value}"
        )

    async def insert_one(self, collection_name: str, text: str, vector: list,
                         metadata: dict = None, record_id: str = None):
        name = self._name(collection_name)
        if not await self.is_collection_existed(name):
            self.logger.error("Can not insert into non-existed collection: %s", name)
            return False
        if record_id is None:
            self.logger.error("Can not insert a record without chunk_id: %s", name)
            return False

        async with self.db_client() as session:
            async with session.begin():
                await session.execute(self._upsert_sql(name), {
                    "text": text,
                    "vector": _vector_literal(vector),
                    "metadata": _json(metadata),
                    "chunk_id": int(record_id),
                })

        await self.create_vector_index(name)
        return True

    async def insert_many(self, collection_name: str, texts: list,
                          vectors: list, metadata: list = None, chunk_ids: list = None,
                          record_ids: list = None, batch_size: int = 50):
        name = self._name(collection_name)
        if not await self.is_collection_existed(name):
            self.logger.error("Can not insert into non-existed collection: %s", name)
            return False

        if len(vectors) != len(texts):
            self.logger.error("texts (%d) and vectors (%d) differ in length", len(texts), len(vectors))
            return False
        if not chunk_ids or len(chunk_ids) != len(texts) or any(c is None for c in chunk_ids):
            self.logger.error("chunk_ids are required and must match texts")
            return False
        if not metadata:
            metadata = [None] * len(texts)
        if len(metadata) != len(texts):
            self.logger.error("metadata length does not match texts")
            return False

        stmt = self._upsert_sql(name)
        async with self.db_client() as session:
            async with session.begin():
                for i in range(0, len(texts), batch_size):
                    values = [
                        {
                            "text": t,
                            "vector": _vector_literal(v),
                            "metadata": _json(m),
                            "chunk_id": int(c),
                        }
                        for t, v, m, c in zip(
                            texts[i:i + batch_size], vectors[i:i + batch_size],
                            metadata[i:i + batch_size], chunk_ids[i:i + batch_size])
                    ]
                    await session.execute(stmt, values)

        await self.create_vector_index(name)
        return True

    # ───────────────────────────── search ─────────────────────────────

    async def search_by_vector(self, collection_name: str, vector: list,
                                limit: int = 5, score_threshold: float = None):
        name = self._name(collection_name)
        if not await self.is_collection_existed(name):
            self.logger.error("Can not search in a non-existed collection: %s", name)
            return []

        P = PgVectorTableSchemeEnums
        V, q = P.VECTOR.value, "CAST(CAST(:vector AS text) AS vector)"
        params = {"vector": _vector_literal(vector), "limit": int(limit)}
        where = ""
        if score_threshold is not None:
            where = "WHERE score >= :threshold"
            params["threshold"] = float(score_threshold)

        search_sql = sql_text(f"""
            SELECT * FROM (
                SELECT {P.TEXT.value} AS text,
                        {P.CHUNK_ID.value} AS chunk_id,
                        {P.METADATA.value} AS metadata,
                        {self._score_tpl.format(v=V, q=q)} AS score
                FROM {name}
                ORDER BY {V} {self.operator} {q}
                LIMIT :limit
            ) AS ranked
            {where}
            ORDER BY score DESC
        """)

        async with self.db_client() as session:
            records = (await session.execute(search_sql, params)).fetchall()

        return [
            RetrievedDocument(
                text=r.text, score=float(r.score),
                metadata=r.metadata or {}, chunk_id=r.chunk_id,
            )
            for r in records
        ]

    # ───────────────────────────── deletes ─────────────────────────────

    async def delete_by_chunk_ids(self, collection_name: str, chunk_ids: list) -> int:
        name = self._name(collection_name)
        if not chunk_ids or not await self.is_collection_existed(name):
            return 0
        async with self.db_client() as session:
            async with session.begin():
                result = await session.execute(
                    sql_text(f"DELETE FROM {name} WHERE chunk_id = ANY(:ids)"),
                    {"ids": [int(i) for i in chunk_ids]},
                )
        return result.rowcount