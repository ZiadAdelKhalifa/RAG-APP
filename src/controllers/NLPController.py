from .BaseController import BaseController
from models.db_schemes import Project, DataChunk, RetrievedDocument
from stores.llm.LLMEnums import DocumentTypeEnum
from typing import List
import json
import logging
import urllib.request

logger = logging.getLogger("uvicorn.error")

class NLPController(BaseController):

    def __init__(self, vectordb_client, generation_client, 
                 embedding_client, template_parser):
        super().__init__()

        self.vectordb_client = vectordb_client
        self.generation_client = generation_client
        self.embedding_client = embedding_client
        self.template_parser = template_parser

    def create_collection_name(self, project_id: str):
        return f"collection_{self.vectordb_client.default_vector_size}_{project_id}".strip()
    
    async def reset_vector_db_collection(self, project: Project):
        collection_name = self.create_collection_name(project_id=project.project_id)
        return await self.vectordb_client.delete_collection(collection_name=collection_name)
    
    async def get_vector_db_collection_info(self, project: Project):
        collection_name = self.create_collection_name(project_id=project.project_id)
        collection_info = await self.vectordb_client.get_collection_info(collection_name=collection_name)

        return json.loads(
            json.dumps(collection_info, default=lambda x: x.__dict__)
        )
    
    async def index_into_vector_db(self, project: Project, chunks: List[DataChunk],
                                   chunks_ids: List[int], 
                                   do_reset: bool = False):
        
        # step1: get collection name
        collection_name = self.create_collection_name(project_id=project.project_id)

        # step2: manage items
        texts = [ c.chunk_text for c in chunks ]
        metadata = [ c.chunk_metadata for c in  chunks]
        vectors = self.embedding_client.embed_text(text=texts, 
                                                  document_type=DocumentTypeEnum.DOCUMENT.value)
        if not vectors or len(vectors) != len(texts):
            return False

        # step3: create collection if not exists
        _ = await self.vectordb_client.create_collection(
            collection_name=collection_name,
            embedding_size=self.embedding_client.embedding_size,
            do_reset=do_reset,
        )

        # step4: insert into vector db
        is_inserted = await self.vectordb_client.insert_many(
            collection_name=collection_name,
            texts=texts,
            metadata=metadata,
            vectors=vectors,
            record_ids=chunks_ids,
        )

        return bool(is_inserted)

    def resolve_search_mode(self, mode: str = "hybrid") -> str:
        if mode == "keyword" and hasattr(self.vectordb_client, "search_by_keyword"):
            return "keyword"
        if mode == "hybrid" and hasattr(self.vectordb_client, "hybrid_search"):
            return "hybrid"
        return "vector"

    def should_rerank(self, rerank: bool | None = None) -> bool:
        use_rerank = self.app_settings.RERANK_ENABLED if rerank is None else rerank
        return bool(use_rerank and self.app_settings.OPENROUTER_API_KEY and self.app_settings.RERANK_MODEL_ID)

    def _rerank_documents(self, query: str, docs: list, top_n: int) -> tuple[list, bool]:
        if not docs or len(docs) <= 1:
            return docs[:top_n], False
        api_key = self.app_settings.OPENROUTER_API_KEY
        base_url = (self.app_settings.OPENROUTER_API_URL or "https://openrouter.ai/api/v1").rstrip("/")
        model_id = self.app_settings.RERANK_MODEL_ID
        if not api_key or not model_id:
            return docs[:top_n], False

        payload = {
            "model": model_id,
            "query": query,
            "documents": [d.text for d in docs],
            "top_n": min(top_n, len(docs)),
        }
        req = urllib.request.Request(
            f"{base_url}/rerank",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8", "replace"))
            ranked = []
            for item in data.get("results", []):
                idx = item.get("index")
                if isinstance(idx, int) and 0 <= idx < len(docs):
                    ranked.append(RetrievedDocument(
                        text=docs[idx].text,
                        score=float(item.get("relevance_score", 0.0)),
                    ))
            if ranked:
                return ranked[:top_n], True
        except Exception as e:
            logger.warning(f"Rerank failed, falling back to retrieval order: {e}")
        return docs[:top_n], False

    async def search_vector_db_collection(self, project: Project, text: str, limit: int = 10,
                                          mode: str = "hybrid", rerank: bool | None = None):

        # step1: get collection name & effective retrieval mode
        query_vector = None
        collection_name = self.create_collection_name(project_id=project.project_id)
        effective_mode = self.resolve_search_mode(mode)
        use_rerank = self.should_rerank(rerank)
        fetch_limit = max(limit, self.app_settings.RERANK_TOP_K_CANDIDATES) if use_rerank else limit

        if effective_mode == "keyword":
            results = await self.vectordb_client.search_by_keyword(
                collection_name=collection_name,
                query_text=text,
                limit=fetch_limit,
            )
            if not results:
                return False
            if use_rerank:
                results, _ = self._rerank_documents(text, results, limit)
            return results

        # step2: get text embedding vector
        vectors = self.embedding_client.embed_text(text=text, 
                                                 document_type=DocumentTypeEnum.QUERY.value)

        if not vectors or len(vectors) == 0:
            return False
        
        if isinstance(vectors, list) and len(vectors) > 0:
            query_vector = vectors[0]

        if not query_vector:
            return False    

        # step3: do semantic or hybrid (RRF) search
        if effective_mode == "hybrid":
            results = await self.vectordb_client.hybrid_search(
                collection_name=collection_name,
                query_text=text,
                vector=query_vector,
                limit=fetch_limit,
            )
        else:
            results = await self.vectordb_client.search_by_vector(
                collection_name=collection_name,
                vector=query_vector,
                limit=fetch_limit
            )

        if not results:
            return False

        if use_rerank:
            results, _ = self._rerank_documents(text, results, limit)

        return results
    
    async def answer_rag_question(self, project: Project, query: str, limit: int = 10,
                                  mode: str = "hybrid", rerank: bool | None = None):
        
        answer, full_prompt, chat_history = None, None, None

        # step1: retrieve related documents
        retrieved_documents = await self.search_vector_db_collection(
            project=project,
            text=query,
            limit=limit,
            mode=mode,
            rerank=rerank,
        )

        if not retrieved_documents or len(retrieved_documents) == 0:
            return answer, full_prompt, chat_history
        
        # step2: Construct LLM prompt
        system_prompt = self.template_parser.get("rag", "system_prompt")

        documents_prompts = "\n".join([
            self.template_parser.get("rag", "document_prompt", {
                    "doc_num": idx + 1,
                    "chunk_text": self.generation_client.process_text(doc.text),
            })
            for idx, doc in enumerate(retrieved_documents)
        ])

        footer_prompt = self.template_parser.get("rag", "footer_prompt", {
            "query": query
        })

        # step3: Construct Generation Client Prompts
        chat_history = [
            self.generation_client.construct_prompt(
                prompt=system_prompt,
                role=self.generation_client.enums.SYSTEM.value,
            )
        ]

        full_prompt = "\n\n".join([ documents_prompts,  footer_prompt])

        # step4: Retrieve the Answer
        answer = self.generation_client.generate_text(
            prompt=full_prompt,
            chat_history=chat_history
        )

        return answer, full_prompt, chat_history

