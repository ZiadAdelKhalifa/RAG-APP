import json
import logging
from typing import List

from sqlalchemy import create_engine, text

from models.db_schemes import RetrievedDocument
from ..VectorDBInterface import VectorDBInterface


class PGVectorDBProvider(VectorDBInterface):
    """PostgreSQL/pgvector implementation of the vector-store interface."""

    def __init__(self, database_url: str):
        self.database_url = database_url.replace("postgresql+asyncpg://", "postgresql+psycopg2://")
        self.engine = None
        self.logger = logging.getLogger(__name__)

    def connect(self):
        self.engine = create_engine(self.database_url, pool_pre_ping=True)
        with self.engine.begin() as connection:
            connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            connection.execute(text("""
                CREATE TABLE IF NOT EXISTS rag_vectors (
                    collection_name TEXT NOT NULL,
                    record_id BIGINT NOT NULL,
                    text_content TEXT NOT NULL,
                    metadata JSONB,
                    embedding vector NOT NULL,
                    PRIMARY KEY (collection_name, record_id)
                )
            """))

    def disconnect(self):
        if self.engine:
            self.engine.dispose()
            self.engine = None

    def is_collection_existed(self, collection_name: str) -> bool:
        with self.engine.connect() as connection:
            return connection.execute(
                text("SELECT EXISTS (SELECT 1 FROM rag_vectors WHERE collection_name = :name)"),
                {"name": collection_name},
            ).scalar()

    def list_all_collections(self) -> List:
        with self.engine.connect() as connection:
            return list(connection.execute(text("SELECT DISTINCT collection_name FROM rag_vectors")))

    def get_collection_info(self, collection_name: str) -> dict:
        with self.engine.connect() as connection:
            count = connection.execute(text("SELECT COUNT(*) FROM rag_vectors WHERE collection_name = :name"), {"name": collection_name}).scalar()
        return {"collection_name": collection_name, "vectors_count": count}

    def delete_collection(self, collection_name: str):
        with self.engine.begin() as connection:
            connection.execute(text("DELETE FROM rag_vectors WHERE collection_name = :name"), {"name": collection_name})
        return True

    def create_collection(self, collection_name: str, embedding_size: int, do_reset: bool = False):
        if do_reset:
            self.delete_collection(collection_name)
        return True

    @staticmethod
    def _vector(vector: list) -> str:
        return "[" + ",".join(str(value) for value in vector) + "]"

    def insert_one(self, collection_name: str, text: str, vector: list, metadata: dict = None, record_id: str = None):
        return self.insert_many(collection_name, [text], [vector], [metadata], [record_id])

    def insert_many(self, collection_name: str, texts: list, vectors: list, metadata: list = None, record_ids: list = None, batch_size: int = 50):
        metadata = metadata or [None] * len(texts)
        record_ids = record_ids or list(range(len(texts)))
        statement = text("""
            INSERT INTO rag_vectors (collection_name, record_id, text_content, metadata, embedding)
            VALUES (:collection_name, :record_id, :text_content, CAST(:metadata AS jsonb), CAST(:embedding AS vector))
            ON CONFLICT (collection_name, record_id) DO UPDATE
            SET text_content = EXCLUDED.text_content, metadata = EXCLUDED.metadata, embedding = EXCLUDED.embedding
        """)
        rows = [
            {"collection_name": collection_name, "record_id": record_ids[index], "text_content": texts[index],
             "metadata": json.dumps(metadata[index]), "embedding": self._vector(vectors[index])}
            for index in range(len(texts))
        ]
        try:
            with self.engine.begin() as connection:
                connection.execute(statement, rows)
            return True
        except Exception as exc:
            self.logger.error("Error inserting vectors into PostgreSQL: %s", exc)
            return False

    def search_by_vector(self, collection_name: str, vector: list, limit: int = 5):
        statement = text("""
            SELECT text_content, 1 - (embedding <=> CAST(:embedding AS vector)) AS score
            FROM rag_vectors WHERE collection_name = :collection_name
            ORDER BY embedding <=> CAST(:embedding AS vector) LIMIT :limit
        """)
        try:
            with self.engine.connect() as connection:
                rows = connection.execute(statement, {"collection_name": collection_name, "embedding": self._vector(vector), "limit": limit})
                return [RetrievedDocument(text=row.text_content, score=float(row.score)) for row in rows]
        except Exception as exc:
            self.logger.error("Error searching vectors in PostgreSQL: %s", exc)
            return None
