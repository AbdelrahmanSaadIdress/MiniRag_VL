from typing import List
import uuid

from helpers import Settings, get_settings

from ..VectorDBInterface import VectorDBInterface
from ..VectorDBEnums import (DistanceMethodEnums, PgVectorDistanceMethodEnums,
                            PgVectorTableSchemeEnums, PgVectorIndexTypeEnums )
from ..RetrievedDocument import RetrievedDocument
from sqlalchemy.sql import text as sql_text
import json

import logging

class PgVectorProvider(VectorDBInterface):

    def __init__(self, db_client, default_vector_size: int = 786,
            distance_method: str = None, index_method: str = None,
            index_threshold: int = 100):
        self.db_client = db_client
        self.default_vector_size = default_vector_size
        self.index_threshold = index_threshold or 100

        self.distance_method = PgVectorDistanceMethodEnums.COSINE.value
        if distance_method == DistanceMethodEnums.DOT.value:
            self.distance_method = PgVectorDistanceMethodEnums.DOT.value

        self.index_type = index_method or get_settings().VECTOR_DB_INDEX_METHOD

        self.pgvector_table_prefix = PgVectorTableSchemeEnums._PREFIX.value
        self.default_index_name = lambda collection_name: f"{collection_name}_vector_idx"

        self.logger = logging.getLogger("uvicorn")

    async def connect(self):
        # This is how we connect the PgVector.
        # We must activate "vector" extension
        async with self.db_client() as session:
            try:
                # Check if vector extension already exists
                result = await session.execute(sql_text(
                    "SELECT 1 FROM pg_extension WHERE extname = 'vector'"
                ))
                extension_exists = result.scalar_one_or_none()
                if not extension_exists:
                    # Only create if it doesn't exist
                    await session.execute(sql_text("CREATE EXTENSION vector"))
                    await session.commit()
            except Exception as e:
                # If extension already exists or any other error, just log and continue
                self.logger.warning(f"Vector extension setup: {str(e)}")
                await session.rollback()

    async def disconnect(self):
        pass

    async def is_collection_existed(self, collection_name: str) -> bool:
        async with self.db_client() as session:
            stmt = sql_text("SELECT EXISTS (SELECT 1 FROM pg_tables WHERE tablename = :name)")
            result = await session.execute(stmt, {"name":collection_name})
        return result.scalar_one_or_none()

    async def list_all_collections(self) -> List:
        async with self.db_client() as session:
            stmt = sql_text("SELECT tablename FROM pg_tables WHERE tablename LIKE :prefix")
            result = await session.execute(
                stmt,
                {"prefix": self.pgvector_table_prefix}
            )
        return result.scalars().all()


    async def get_collection_info(self, collection_name: str) -> dict:
        if await self.is_collection_existed(collection_name):
            async with self.db_client() as session:
                table_info_sql = sql_text(f'''
                    SELECT schemaname, tablename, tableowner, tablespace, hasindexes 
                    FROM pg_tables 
                    WHERE tablename = :collection_name
                ''')

                count_sql = sql_text(f'SELECT COUNT(*) FROM {collection_name}')

                table_info = await session.execute(table_info_sql, {"collection_name": collection_name})
                record_count = await session.execute(count_sql)

                table_data = table_info.fetchone()
                if not table_data:
                    return None
                
                return {
                    "exist": True,
                    "table_info": {
                        "schemaname": table_data[0],
                        "tablename": table_data[1],
                        "tableowner": table_data[2],
                        "tablespace": table_data[3],
                        "hasindexes": table_data[4],
                    },
                    "record_count": record_count.scalar_one(),
                }
        else:
            self.logger.warning(f"Collection {collection_name} does not exist")
            return {
                    "exist": False,
                    "table_info": {
                        "schemaname": "",
                        "tablename": "",
                        "tableowner": "",
                        "tablespace": "",
                        "hasindexes": "",
                    },
                    "record_count": 0,
                }

    async def delete_collection(self, collection_name: str):
        if not await self.is_collection_existed(collection_name):
            self.logger.info(f"Collection {collection_name} does not exist")
            return False

        async with self.db_client() as session:
            async with session.begin():
                self.logger.info(f"Deleting collection: {collection_name}")
                await session.execute(sql_text(f'DROP TABLE IF EXISTS "{collection_name}"'))
                await session.commit()

        return True

    async def create_collection(self, collection_name: str, 
                                embedding_size: int,
                                do_reset: bool = False):
        if do_reset:
            await self.delete_collection(collection_name)

        if await self.is_collection_existed(collection_name):
            self.logger.info(f"Collection {collection_name} already exists")
            return False

        self.logger.info(f"Creating collection: {collection_name}")

        create_sql = sql_text(
            f'CREATE TABLE {collection_name} ('
                f'{PgVectorTableSchemeEnums.ID.value} bigserial PRIMARY KEY,'
                f'{PgVectorTableSchemeEnums.TEXT.value} text, '
                f'{PgVectorTableSchemeEnums.VECTOR.value} vector({embedding_size}), '
                f'{PgVectorTableSchemeEnums.METADATA.value} jsonb DEFAULT \'{{}}\', '
                f'{PgVectorTableSchemeEnums.CHUNK_ID.value} integer, '
                f'FOREIGN KEY ({PgVectorTableSchemeEnums.CHUNK_ID.value}) REFERENCES chunks(id)'
            ')'
        )

        async with self.db_client() as session:
            async with session.begin():
                await session.execute(create_sql)
                await session.commit()

        return True

    async def is_index_existed(self, collection_name: str) -> bool:
        index_name = self.default_index_name(collection_name)
        async with self.db_client() as session:
            async with session.begin():
                check_sql = sql_text(f""" 
                                    SELECT 1 
                                    FROM pg_indexes 
                                    WHERE tablename = :collection_name
                                    AND indexname = :index_name
                                    """)
                results = await session.execute(check_sql, {"index_name": index_name, "collection_name": collection_name})
                
                return bool(results.scalar_one_or_none())

    async def create_vector_index(self, collection_name: str):
        is_index_existed = await self.is_index_existed(collection_name=collection_name)
        if is_index_existed:
            return False
        
        async with self.db_client() as session:
            async with session.begin():
                count_sql = sql_text(f'SELECT COUNT(*) FROM {collection_name}')
                result = await session.execute(count_sql)
                records_count = result.scalar_one()

                if records_count < self.index_threshold:
                    return False
                
                self.logger.info(f"START: Creating vector index for collection: {collection_name}")
                
                index_name = self.default_index_name(collection_name)
                create_idx_sql = sql_text(
                                            f'CREATE INDEX {index_name} ON {collection_name} '
                                            f'USING {self.index_type} ({PgVectorTableSchemeEnums.VECTOR.value} {self.distance_method})'
                                        )

                await session.execute(create_idx_sql)

                self.logger.info(f"END: Created vector index for collection: {collection_name}")

    async def insert_one(self, collection_name: str, text: str, vector: list,
                        metadata: dict = None, record_id: str = None):
        is_collection_existed = await self.is_collection_existed(collection_name) 
        if not is_collection_existed:
            self.logger.error(f"Can not insert new record to non-existed collection: {collection_name}")
            return False
        if not record_id:
            self.logger.error(f"Can not insert new record without chunk_id: {collection_name}")
            return False

        async with self.db_client() as session:
            async with session.begin():
                insert_sql = sql_text(
                    f'INSERT INTO {collection_name} '
                    f'({PgVectorTableSchemeEnums.TEXT.value}, {PgVectorTableSchemeEnums.VECTOR.value}, {PgVectorTableSchemeEnums.METADATA.value}, {PgVectorTableSchemeEnums.CHUNK_ID.value}) '
                    'VALUES (:text, :vector, :metadata, :chunk_id)'
                    )
                
                metadata_json = json.dumps(metadata, ensure_ascii=False) if metadata is not None else "{}"
                await session.execute(insert_sql, {
                    'text': text,
                    'vector': "[" + ",".join([ str(v) for v in vector ]) + "]",
                    'metadata': metadata_json,
                    'chunk_id': record_id
                })
                await session.commit()

                await self.create_vector_index(collection_name=collection_name)

        return True

    async def insert_many(self, collection_name: str, texts: list,
                        vectors: list, metadata: list = None, chunk_ids: list = None,
                        record_ids: list = None, batch_size: int = 50):
        
        is_collection_existed = await self.is_collection_existed(collection_name=collection_name)
        if not is_collection_existed:
            self.logger.error(f"Can not insert new records to non-existed collection: {collection_name}")
            return False
        
        if len(vectors) != len(texts):
            self.logger.error(f"Invalid data items for collection: {collection_name}")
            return False
        
        if not metadata or len(metadata) == 0:
            metadata = [None] * len(texts)
        
        async with self.db_client() as session:
            async with session.begin():
                for i in range(0, len(texts), batch_size):
                    batch_texts = texts[i:i+batch_size]
                    batch_vectors = vectors[i:i + batch_size]
                    batch_metadata = metadata[i:i + batch_size]
                    batch_chunk_ids = chunk_ids[i:i + batch_size]


                    values = []

                    for _text, _vector, _metadata, _chunk_id in zip(
                            batch_texts, batch_vectors, batch_metadata, batch_chunk_ids):
                        metadata_json = json.dumps(_metadata, ensure_ascii=False) if _metadata is not None else "{}"
                        values.append({
                            'text': _text,
                            'vector': "[" + ",".join(str(v) for v in _vector) + "]",
                            'metadata': metadata_json,
                            'chunk_id': _chunk_id,
                        })

                    batch_insert_sql = sql_text(
                        f'INSERT INTO {collection_name} '
                        f'({PgVectorTableSchemeEnums.ID.value}, {PgVectorTableSchemeEnums.TEXT.value}, '
                        f'{PgVectorTableSchemeEnums.VECTOR.value}, {PgVectorTableSchemeEnums.METADATA.value}, '
                        f'{PgVectorTableSchemeEnums.CHUNK_ID.value}) '
                        'VALUES (:chunk_id, :text, CAST(CAST(:vector AS text) AS vector), '
                        'CAST(:metadata AS jsonb), :chunk_id) '
                        f'ON CONFLICT ({PgVectorTableSchemeEnums.ID.value}) DO UPDATE SET '
                        f'{PgVectorTableSchemeEnums.TEXT.value} = EXCLUDED.{PgVectorTableSchemeEnums.TEXT.value}, '
                        f'{PgVectorTableSchemeEnums.VECTOR.value} = EXCLUDED.{PgVectorTableSchemeEnums.VECTOR.value}, '
                        f'{PgVectorTableSchemeEnums.METADATA.value} = EXCLUDED.{PgVectorTableSchemeEnums.METADATA.value}'
                    )

                    await session.execute(batch_insert_sql, values)

        await self.create_vector_index(collection_name=collection_name)

        return True
    

    async def search_by_vector(self, collection_name: str, vector: list,
                            limit: int = 5, score_threshold: float = None):
        if not await self.is_collection_existed(collection_name=collection_name):
            self.logger.error(f"Can not search in a non-existed collection: {collection_name}")
            return []

        V = PgVectorTableSchemeEnums.VECTOR.value
        params = {"vector": "[" + ",".join(str(v) for v in vector) + "]", "limit": int(limit)}
        where = ""
        if score_threshold is not None:
            where = "WHERE score >= :threshold"
            params["threshold"] = float(score_threshold)

        search_sql = sql_text(f'''
            SELECT * FROM (
                SELECT {PgVectorTableSchemeEnums.TEXT.value} AS text,
                    {PgVectorTableSchemeEnums.CHUNK_ID.value} AS chunk_id,
                    {PgVectorTableSchemeEnums.METADATA.value} AS metadata,
                    1 - ({V} <=> CAST(CAST(:vector AS text) AS vector)) AS score
                FROM {collection_name}
                ORDER BY {V} <=> CAST(CAST(:vector AS text) AS vector)
                LIMIT :limit
            ) AS ranked
            {where}
            ORDER BY score DESC
        ''')

        async with self.db_client() as session:
            result = await session.execute(search_sql, params)
            records = result.fetchall()

        return [
            RetrievedDocument(
                text=r.text, score=float(r.score),
                metadata=r.metadata or {}, chunk_id=r.chunk_id,
            )
            for r in records
        ]