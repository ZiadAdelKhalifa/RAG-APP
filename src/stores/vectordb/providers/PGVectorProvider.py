from ..VectorDBInterface import VectorDBInterface
from ..VectorDBEnums import (DistanceMethodEnums, PgVectorTableSchemeEnums, 
                             PgVectorDistanceMethodEnums, PgVectorIndexTypeEnums)
import logging
from typing import List
from models.db_schemes import RetrievedDocument
from sqlalchemy.sql import text as sql_text
import json
import re

_AR_DIACRITICS = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670\u0640]")
_SAFE_IDENT = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")
_MAX_LIMIT = 50


def _validate_collection_name(collection_name: str) -> str:
    if not collection_name or not _SAFE_IDENT.fullmatch(collection_name):
        raise ValueError(f"Invalid collection identifier: {collection_name!r}")
    return collection_name
_STOPWORDS = {
    "ما", "هو", "هي", "هل", "في", "من", "على", "الى", "عن", "مع", "كم", "كيف",
    "متى", "اين", "لماذا", "التي", "الذي", "هذا", "هذه", "ذلك", "او", "و",
    "the", "is", "are", "was", "were", "what", "who", "where", "when", "why", "how",
    "in", "on", "at", "to", "for", "of", "and", "or", "a", "an",
}

def _build_tsquery(query: str) -> str:
    cleaned = _AR_DIACRITICS.sub("", query or "")
    cleaned = re.sub(r"[أإآٱ]", "ا", cleaned)
    raw = [
        t for t in re.findall(r"[\w\u0621-\u064A]+", cleaned)
        if len(t) > 1 and t.lower() not in _STOPWORDS
    ]
    terms = []
    seen = set()
    for t in raw:
        for cand in ([t, f"ال{t}"] if re.fullmatch(r"[\u0621-\u064A]{3,}", t) and not t.startswith("ال") else [t]):
            key = cand.lower()
            if key not in seen:
                seen.add(key)
                terms.append(cand)
        if len(terms) >= 24:
            break
    return " | ".join(terms[:24])

class PGVectorProvider(VectorDBInterface):

    def __init__(self, db_client, default_vector_size: int = 786,
                       distance_method: str = None, index_threshold: int = 100,
                       hybrid_rrf_k: int = 10, hybrid_vec_weight: float = 0.8,
                       hybrid_kw_weight: float = 0.2):
        
        self.db_client = db_client
        self.default_vector_size = default_vector_size
        
        self.index_threshold = index_threshold
        self.hybrid_rrf_k = hybrid_rrf_k
        self.hybrid_vec_weight = hybrid_vec_weight
        self.hybrid_kw_weight = hybrid_kw_weight

        if distance_method == DistanceMethodEnums.COSINE.value:
            distance_method = PgVectorDistanceMethodEnums.COSINE.value
        elif distance_method == DistanceMethodEnums.DOT.value:
            distance_method = PgVectorDistanceMethodEnums.DOT.value

        self.pgvector_table_prefix = PgVectorTableSchemeEnums._PREFIX.value
        self.distance_method = distance_method

        self.logger = logging.getLogger("uvicorn")
        self.default_index_name = lambda collection_name: f"{collection_name}_vector_idx"


    async def connect(self):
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

        record = None
        async with self.db_client() as session:
            async with session.begin():
                list_tbl = sql_text(f'SELECT * FROM pg_tables WHERE tablename = :collection_name')
                results = await session.execute(list_tbl, {"collection_name": collection_name})
                record = results.scalar_one_or_none()

        return bool(record)
    
    async def list_all_collections(self) -> List:
        records = []
        async with self.db_client() as session:
            async with session.begin():
                list_tbl = sql_text('SELECT tablename FROM pg_tables WHERE tablename LIKE :prefix')
                results = await session.execute(list_tbl, {"prefix": f"{self.pgvector_table_prefix}%"})
                records = results.scalars().all()
        
        return records
    
    async def get_collection_info(self, collection_name: str) -> dict:
        _validate_collection_name(collection_name)
        async with self.db_client() as session:
            async with session.begin():
                
                table_info_sql = sql_text(f'''
                    SELECT schemaname, tablename, tableowner, tablespace, hasindexes 
                    FROM pg_tables 
                    WHERE tablename = :collection_name
                ''')

                table_info = await session.execute(table_info_sql, {"collection_name": collection_name})

                table_data = table_info.fetchone()
                if not table_data:
                    return None

                count_sql = sql_text(f'SELECT COUNT(*) FROM {collection_name}')
                record_count = await session.execute(count_sql)
                
                return {
                    "table_info": {
                        "schemaname": table_data[0],
                        "tablename": table_data[1],
                        "tableowner": table_data[2],
                        "tablespace": table_data[3],
                        "hasindexes": table_data[4],
                    },
                    "record_count": record_count.scalar_one(),
                }
            
    async def delete_collection(self, collection_name: str):
        _validate_collection_name(collection_name)
        async with self.db_client() as session:
            async with session.begin():
                self.logger.info(f"Deleting collection: {collection_name}")

                delete_sql = sql_text(f'DROP TABLE IF EXISTS {collection_name}')
                await session.execute(delete_sql)
        
        return True

    async def create_collection(self, collection_name: str,
                                      embedding_size: int,
                                      do_reset: bool = False):
        _validate_collection_name(collection_name)
        
        if do_reset:
            _ = await self.delete_collection(collection_name=collection_name)

        is_collection_existed = await self.is_collection_existed(collection_name=collection_name)
        if not is_collection_existed:
            self.logger.info(f"Creating collection: {collection_name}")
            async with self.db_client() as session:
                async with session.begin():
                    create_sql = sql_text(
                        f'CREATE TABLE {collection_name} ('
                            f'{PgVectorTableSchemeEnums.ID.value} bigserial PRIMARY KEY,'
                            f'{PgVectorTableSchemeEnums.TEXT.value} text, '
                            f'{PgVectorTableSchemeEnums.VECTOR.value} vector({embedding_size}), '
                            f'{PgVectorTableSchemeEnums.METADATA.value} jsonb DEFAULT \'{{}}\', '
                            f'{PgVectorTableSchemeEnums.CHUNK_ID.value} integer, '
                            f'FOREIGN KEY ({PgVectorTableSchemeEnums.CHUNK_ID.value}) REFERENCES chunks(chunk_id) ON DELETE CASCADE'    
                        ')'
                    )
                    await session.execute(create_sql)
                    text_col = PgVectorTableSchemeEnums.TEXT.value
                    fts_idx_sql = sql_text(
                        f"CREATE INDEX IF NOT EXISTS {collection_name}_fts_idx ON {collection_name} "
                        f"USING GIN ((to_tsvector('arabic', COALESCE({text_col}, '')) || "
                        f"to_tsvector('simple', COALESCE({text_col}, ''))))"
                    )
                    await session.execute(fts_idx_sql)
            
            return True

        return False
    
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
            
    async def create_vector_index(self, collection_name: str,
                                        index_type: str = PgVectorIndexTypeEnums.HNSW.value):
        _validate_collection_name(collection_name)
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
                                            f'USING {index_type} ({PgVectorTableSchemeEnums.VECTOR.value} {self.distance_method})'
                                          )

                await session.execute(create_idx_sql)

                text_col = PgVectorTableSchemeEnums.TEXT.value
                fts_idx_sql = sql_text(
                    f"CREATE INDEX IF NOT EXISTS {collection_name}_fts_idx ON {collection_name} "
                    f"USING GIN ((to_tsvector('arabic', COALESCE({text_col}, '')) || "
                    f"to_tsvector('simple', COALESCE({text_col}, ''))))"
                )
                await session.execute(fts_idx_sql)

                self.logger.info(f"END: Created vector index for collection: {collection_name}")

    async def reset_vector_index(self, collection_name: str, 
                                       index_type: str = PgVectorIndexTypeEnums.HNSW.value) -> bool:
        _validate_collection_name(collection_name)
        
        index_name = self.default_index_name(collection_name)
        async with self.db_client() as session:
            async with session.begin():
                drop_sql = sql_text(f'DROP INDEX IF EXISTS {index_name}')
                await session.execute(drop_sql)
        
        return await self.create_vector_index(collection_name=collection_name, index_type=index_type)

    
    async def insert_one(self, collection_name: str, text: str, vector: list,
                            metadata: dict = None,
                            record_id: str = None):
        
        is_collection_existed = await self.is_collection_existed(collection_name=collection_name)
        if not is_collection_existed:
            self.logger.error(f"Can not insert new record to non-existed collection: {collection_name}")
            return False
        
        if not record_id:
            self.logger.error(f"Can not insert new record without chunk_id: {collection_name}")
            return False
        
        async with self.db_client() as session:
            async with session.begin():
                insert_sql = sql_text(f'INSERT INTO {collection_name} '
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

        await self.create_vector_index(collection_name=collection_name)
        
        return True
    

    async def insert_many(self, collection_name: str, texts: list,
                         vectors: list, metadata: list = None,
                         record_ids: list = None, batch_size: int = 50):
        
        is_collection_existed = await self.is_collection_existed(collection_name=collection_name)
        if not is_collection_existed:
            self.logger.error(f"Can not insert new records to non-existed collection: {collection_name}")
            return False
        
        if len(vectors) != len(record_ids):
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
                    batch_record_ids = record_ids[i:i + batch_size]

                    values = []

                    for _text, _vector, _metadata, _record_id in zip(batch_texts, batch_vectors, batch_metadata, batch_record_ids):
                        
                        metadata_json = json.dumps(_metadata, ensure_ascii=False) if _metadata is not None else "{}"
                        values.append({
                            'text': _text,
                            'vector': "[" + ",".join([ str(v) for v in _vector ]) + "]",
                            'metadata': metadata_json,
                            'chunk_id': _record_id
                        })
                    
                    batch_insert_sql = sql_text(f'INSERT INTO {collection_name} '
                                    f'({PgVectorTableSchemeEnums.TEXT.value}, '
                                    f'{PgVectorTableSchemeEnums.VECTOR.value}, '
                                    f'{PgVectorTableSchemeEnums.METADATA.value}, '
                                    f'{PgVectorTableSchemeEnums.CHUNK_ID.value}) '
                                    f'VALUES (:text, :vector, :metadata, :chunk_id)')
                    
                    await session.execute(batch_insert_sql, values)

        await self.create_vector_index(collection_name=collection_name)

        return True
    
    async def search_by_vector(self, collection_name: str, vector: list, limit: int):
        _validate_collection_name(collection_name)
        limit = max(1, min(int(limit), _MAX_LIMIT))

        is_collection_existed = await self.is_collection_existed(collection_name=collection_name)
        if not is_collection_existed:
            self.logger.error(f"Can not search for records in a non-existed collection: {collection_name}")
            return False
        
        vector = "[" + ",".join([ str(v) for v in vector ]) + "]"
        async with self.db_client() as session:
            async with session.begin():
                search_sql = sql_text(f'SELECT {PgVectorTableSchemeEnums.TEXT.value} as text, 1 - ({PgVectorTableSchemeEnums.VECTOR.value} <=> :vector) as score'
                                      f' FROM {collection_name}'
                                      ' ORDER BY score DESC '
                                      'LIMIT :limit'
                                      )
                
                result = await session.execute(search_sql, {"vector": vector, "limit": limit})

                records = result.fetchall()

                return [
                    RetrievedDocument(
                        text=record.text,
                        score=record.score
                    )
                    for record in records
                ]

    async def search_by_keyword(self, collection_name: str, query_text: str, limit: int = 5):
        _validate_collection_name(collection_name)
        limit = max(1, min(int(limit), _MAX_LIMIT))
        if not await self.is_collection_existed(collection_name=collection_name):
            self.logger.error(f"Can not search for records in a non-existed collection: {collection_name}")
            return False

        tsquery = _build_tsquery(query_text)
        if not tsquery:
            return []

        text_col = PgVectorTableSchemeEnums.TEXT.value
        tsv_expr = f"(to_tsvector('arabic', COALESCE({text_col}, '')) || to_tsvector('simple', COALESCE({text_col}, '')))"
        q_expr = "(to_tsquery('arabic', :tsq) || to_tsquery('simple', :tsq))"

        try:
            async with self.db_client() as session:
                async with session.begin():
                    sql = sql_text(
                        f"SELECT {text_col} AS text, ts_rank_cd({tsv_expr}, {q_expr})::float AS score "
                        f"FROM {collection_name} "
                        f"WHERE {tsv_expr} @@ {q_expr} "
                        f"ORDER BY score DESC "
                        f"LIMIT :limit"
                    )
                    result = await session.execute(sql, {"tsq": tsquery, "limit": limit})
                    return [
                        RetrievedDocument(text=r.text, score=r.score)
                        for r in result.fetchall()
                    ]
        except Exception as e:
            self.logger.error(f"Keyword search failed on {collection_name}: {e}")
            return []

    async def hybrid_search(self, collection_name: str, query_text: str, vector: list,
                            limit: int = 5, rrf_k: int | None = None,
                            vec_weight: float | None = None, kw_weight: float | None = None):
        _validate_collection_name(collection_name)
        limit = max(1, min(int(limit), _MAX_LIMIT))
        rrf_k = self.hybrid_rrf_k if rrf_k is None else rrf_k
        vec_weight = self.hybrid_vec_weight if vec_weight is None else vec_weight
        kw_weight = self.hybrid_kw_weight if kw_weight is None else kw_weight

        if not await self.is_collection_existed(collection_name=collection_name):
            self.logger.error(f"Can not search for records in a non-existed collection: {collection_name}")
            return False

        tsquery = _build_tsquery(query_text)
        if not tsquery:
            return await self.search_by_vector(collection_name=collection_name, vector=vector, limit=limit)

        vector_str = "[" + ",".join(str(v) for v in vector) + "]"
        candidates = max(limit * 4, 20)
        id_col = PgVectorTableSchemeEnums.ID.value
        text_col = PgVectorTableSchemeEnums.TEXT.value
        vec_col = PgVectorTableSchemeEnums.VECTOR.value
        tsv_expr = f"(to_tsvector('arabic', COALESCE({text_col}, '')) || to_tsvector('simple', COALESCE({text_col}, '')))"
        q_expr = "(to_tsquery('arabic', :tsq) || to_tsquery('simple', :tsq))"

        sql = sql_text(
            f"WITH vec_ranked AS ("
            f"  SELECT {id_col} AS id, {text_col} AS text, "
            f"         ROW_NUMBER() OVER (ORDER BY {vec_col} <=> :vector ASC) AS r_vec "
            f"  FROM {collection_name} "
            f"  ORDER BY {vec_col} <=> :vector ASC "
            f"  LIMIT :candidates"
            f"), kw_ranked AS ("
            f"  SELECT id, text, ROW_NUMBER() OVER (ORDER BY kw_score DESC) AS r_kw FROM ("
            f"    SELECT {id_col} AS id, {text_col} AS text, "
            f"           ts_rank_cd({tsv_expr}, {q_expr}) AS kw_score "
            f"    FROM {collection_name} "
            f"    WHERE {tsv_expr} @@ {q_expr} "
            f"    ORDER BY kw_score DESC "
            f"    LIMIT :candidates"
            f"  ) kw_sub"
            f") "
            f"SELECT COALESCE(v.text, k.text) AS text, "
            f"       (COALESCE(CAST(:w_vec AS double precision) / (CAST(:rrf_k AS double precision) + v.r_vec), 0.0) + "
            f"        COALESCE(CAST(:w_kw AS double precision) / (CAST(:rrf_k AS double precision) + k.r_kw), 0.0))::float AS score "
            f"FROM vec_ranked v "
            f"FULL OUTER JOIN kw_ranked k ON v.id = k.id "
            f"ORDER BY score DESC "
            f"LIMIT :limit"
        )

        try:
            async with self.db_client() as session:
                async with session.begin():
                    result = await session.execute(sql, {
                        "vector": vector_str,
                        "tsq": tsquery,
                        "candidates": candidates,
                        "rrf_k": rrf_k,
                        "w_vec": vec_weight,
                        "w_kw": kw_weight,
                        "limit": limit,
                    })
                    return [
                        RetrievedDocument(text=r.text, score=r.score)
                        for r in result.fetchall()
                    ]
        except Exception as e:
            self.logger.error(f"Hybrid search failed on {collection_name}: {e}")
            return await self.search_by_vector(collection_name=collection_name, vector=vector, limit=limit)
