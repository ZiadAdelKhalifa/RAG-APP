from .BaseController import BaseController
from helpers.security import (
    detect_prompt_injection,
    detect_system_prompt_leak,
    redact_pii,
    sanitize_retrieved_chunks,
)
from utils.metrics import record_guardrail_event
from models.db_schemes import Project, DataChunk, RetrievedDocument
from stores.llm.LLMEnums import DocumentTypeEnum
from typing import List
import asyncio
import httpx
import json
import logging
import random
from langfuse import observe

logger = logging.getLogger("uvicorn.error")

class NLPController(BaseController):

    def __init__(self, vectordb_client, generation_client, 
                 embedding_client, template_parser, rerank_client=None):
        super().__init__()

        self.vectordb_client = vectordb_client
        self.generation_client = generation_client
        self.embedding_client = embedding_client
        self.template_parser = template_parser
        self.rerank_client = rerank_client
        self._last_reranked = False
        self._last_contexts = []
        self._last_blocked_reason = None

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
        vectors = await self.embedding_client.embed_text(text=texts, 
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

    @observe(name="rag-rerank", as_type="span")
    async def _rerank_documents(self, query: str, docs: list, top_n: int) -> tuple[list, bool]:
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
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        timeout_s = float(getattr(self.app_settings, "RERANK_TIMEOUT_SECONDS", 15.0))
        max_retries = int(getattr(self.app_settings, "LLM_MAX_RETRIES", 2))
        retryable_statuses = (429, 500, 502, 503, 504)
        owns_client = self.rerank_client is None
        client = self.rerank_client or httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_s, connect=min(5.0, timeout_s))
        )
        try:
            for attempt in range(max_retries + 1):
                try:
                    resp = await client.post(f"{base_url}/rerank", json=payload, headers=headers)
                    if resp.status_code in retryable_statuses:
                        raise httpx.HTTPStatusError(
                            f"retryable status {resp.status_code}",
                            request=resp.request,
                            response=resp,
                        )
                    resp.raise_for_status()
                    data = resp.json()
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
                    return docs[:top_n], False
                except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as e:
                    is_retryable = (
                        not isinstance(e, httpx.HTTPStatusError)
                        or e.response.status_code in retryable_statuses
                    )
                    if not is_retryable or attempt >= max_retries:
                        logger.warning(f"Rerank failed (attempt {attempt + 1}/{max_retries + 1}), falling back: {e}")
                        break
                    # Exponential backoff with jitter avoids synchronized retry storms
                    delay = min(4.0, 0.5 * (2 ** attempt)) + random.uniform(0, 0.25)
                    logger.warning(f"Rerank transient error (attempt {attempt + 1}/{max_retries + 1}), retrying in {delay:.2f}s: {e}")
                    await asyncio.sleep(delay)
                except Exception as e:
                    logger.warning(f"Rerank failed, falling back to retrieval order: {e}")
                    break
        finally:
            if owns_client:
                await client.aclose()
        return docs[:top_n], False

    def _sanitize_docs(self, docs: list) -> list:
        safe_docs, dropped_chunks, chunk_pii = sanitize_retrieved_chunks(docs)
        if dropped_chunks:
            record_guardrail_event("indirect_injection", dropped_chunks)
            logger.warning(f"Dropped {dropped_chunks} retrieved chunk(s) with indirect prompt injection")
        if chunk_pii:
            record_guardrail_event("pii_redacted", chunk_pii)
            logger.info(f"Redacted {chunk_pii} PII item(s) from retrieved context")
        return safe_docs

    @observe(name="rag-search", as_type="retriever")
    async def search_vector_db_collection(self, project: Project, text: str, limit: int = 10,
                                          mode: str = "hybrid", rerank: bool | None = None,
                                          apply_guardrails: bool = True):

        # step1: get collection name & effective retrieval mode
        query_vector = None
        self._last_reranked = False
        self._last_blocked_reason = None
        guardrails_on = bool(apply_guardrails and getattr(self.app_settings, "SECURITY_GUARDRAILS_ENABLED", True))
        if guardrails_on:
            rule = detect_prompt_injection(text)
            if rule:
                record_guardrail_event("prompt_injection")
                self._last_blocked_reason = rule
                logger.warning(f"Blocked prompt injection search ({rule}) on project_id={project.project_id}")
                return []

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
                results, self._last_reranked = await self._rerank_documents(text, results, limit)
            return self._sanitize_docs(results) if guardrails_on else results

        # step2: get text embedding vector
        vectors = await self.embedding_client.embed_text(text=text, 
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
            results, self._last_reranked = await self._rerank_documents(text, results, limit)

        return self._sanitize_docs(results) if guardrails_on else results
    
    @observe(name="rag-answer", as_type="chain")
    async def answer_rag_question(self, project: Project, query: str, limit: int = 10,
                                  mode: str = "hybrid", rerank: bool | None = None):
        
        answer, full_prompt, chat_history = None, None, None
        self._last_reranked = False
        self._last_contexts = []
        self._last_blocked_reason = None
        guardrails_on = bool(getattr(self.app_settings, "SECURITY_GUARDRAILS_ENABLED", True))

        if guardrails_on:
            rule = detect_prompt_injection(query)
            if rule:
                record_guardrail_event("prompt_injection")
                self._last_blocked_reason = rule
                logger.warning(f"Blocked prompt injection query ({rule}) on project_id={project.project_id}")
                return "عذرًا، لا يمكن تنفيذ هذا الطلب لأسباب تتعلق بالأمان.", None, None

        # step1: retrieve raw docs (guardrails run once below so calibrated rerank gate checks raw scores)
        retrieved_documents = await self.search_vector_db_collection(
            project=project,
            text=query,
            limit=limit,
            mode=mode,
            rerank=rerank,
            apply_guardrails=False,
        )

        if not retrieved_documents or len(retrieved_documents) == 0:
            return answer, full_prompt, chat_history

        safe_query = query
        if guardrails_on:
            # Only apply score gate to calibrated reranker scores (not raw RRF scores ~0.01-0.09)
            min_score = float(getattr(self.app_settings, "RERANK_MIN_SCORE", 0.0))
            if self._last_reranked and min_score > 0:
                top_score = max(float(getattr(d, "score", 0.0)) for d in retrieved_documents)
                if top_score < min_score:
                    record_guardrail_event("low_confidence")
                    logger.info(f"Low rerank confidence ({top_score:.3f} < {min_score:.3f}), skipping LLM")
                    return "عذرًا، لا توجد معلومات كافية وموثوقة في المستندات للإجابة على هذا السؤال.", None, None
            retrieved_documents = self._sanitize_docs(retrieved_documents)
            if not retrieved_documents:
                return "عذرًا، لا توجد مستندات آمنة كافية للإجابة على هذا السؤال.", None, None
            safe_query, query_pii = redact_pii(query)
            if query_pii:
                record_guardrail_event("pii_redacted", query_pii)
                logger.info(f"Redacted {query_pii} PII item(s) from user query before LLM call")
        self._last_contexts = [doc.text for doc in retrieved_documents]
        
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
            "query": safe_query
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
        answer = await self.generation_client.generate_text(
            prompt=full_prompt,
            chat_history=chat_history
        )

        if guardrails_on and answer:
            if detect_system_prompt_leak(answer, system_prompt):
                record_guardrail_event("output_leak")
                logger.warning("Blocked system prompt leak in generated answer")
                return "عذرًا، تم حجب الإجابة لأسباب تتعلق بالأمان.", full_prompt, chat_history
            answer, out_pii = redact_pii(answer)
            if out_pii:
                record_guardrail_event("pii_redacted", out_pii)
                logger.info(f"Redacted {out_pii} PII item(s) from generated answer")

        return answer, full_prompt, chat_history

