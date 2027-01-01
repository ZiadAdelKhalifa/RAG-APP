import asyncio
import os
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from controllers.NLPController import NLPController
from helpers.config import Settings
from routes.schemes.nlp import SearchRequest
from stores.vectordb.VectorDBProviderFactory import VectorDBProviderFactory
from stores.vectordb.providers.PGVectorProvider import (
    PGVectorProvider,
    _build_tsquery,
    _validate_collection_name,
)


def _dummy_settings(**overrides):
    env_example = os.path.join(os.path.dirname(__file__), "..", "docker", "env", ".env.example.app")
    return Settings(_env_file=env_example, **overrides)


def test_build_tsquery_arabic_and_exact_terms():
    tsq = _build_tsquery("ما هي أعراض سرطان BRCA1 و BRCA2؟!!")
    assert "BRCA1" in tsq and "BRCA2" in tsq
    assert "اعراض" in tsq and "سرطان" in tsq and "السرطان" in tsq
    parts = tsq.split(" | ")
    assert "ما" not in parts and "هي" not in parts
    assert "!" not in tsq and "؟" not in tsq
    assert _build_tsquery("ما هي في من ؟") == ""


@pytest.mark.parametrize("bad", ["", "col; DROP TABLE projects;--", "col-name", "1bad", "a b"])
def test_validate_collection_name_rejects_unsafe(bad):
    with pytest.raises(ValueError):
        _validate_collection_name(bad)


def test_validate_collection_name_accepts_safe():
    assert _validate_collection_name("collection_1536_777") == "collection_1536_777"


def test_search_request_bounds():
    assert SearchRequest(text="hello").mode == "hybrid"
    assert SearchRequest(text="hello", limit=50, mode="vector").limit == 50
    for payload in (
        {"text": ""},
        {"text": "x" * 2001},
        {"text": "hi", "limit": 0},
        {"text": "hi", "limit": 51},
        {"text": "hi", "mode": "invalid"},
    ):
        with pytest.raises(Exception):
            SearchRequest(**payload)


def test_factory_forwards_hybrid_settings():
    s = _dummy_settings(HYBRID_RRF_K=15, HYBRID_VEC_WEIGHT=0.75, HYBRID_KW_WEIGHT=0.25)
    with patch("controllers.BaseController.get_settings", return_value=s):
        vdb = VectorDBProviderFactory(config=s, db_client=MagicMock()).create("PGVECTOR")
    assert (vdb.hybrid_rrf_k, vdb.hybrid_vec_weight, vdb.hybrid_kw_weight) == (15, 0.75, 0.25)


def test_controller_routing_and_qdrant_fallback():
    from models.db_schemes import RetrievedDocument

    async def _run():
        with patch("controllers.BaseController.get_settings", return_value=_dummy_settings()):
            kw_doc = RetrievedDocument(text="kw", score=1.0)
            hyb_doc = RetrievedDocument(text="hyb", score=1.0)
            vec_doc = RetrievedDocument(text="vec", score=1.0)
            emb = MagicMock()
            emb.embed_text = AsyncMock(return_value=[[0.1, 0.2]])
            pg = MagicMock(default_vector_size=1536)
            pg.search_by_keyword = AsyncMock(return_value=[kw_doc])
            pg.hybrid_search = AsyncMock(return_value=[hyb_doc])
            pg.search_by_vector = AsyncMock(return_value=[vec_doc])
            ctrl = NLPController(pg, MagicMock(), emb, MagicMock())
            proj = MagicMock(project_id=777)

            assert await ctrl.search_vector_db_collection(proj, "q", limit=3, mode="keyword") == [kw_doc]
            emb.embed_text.assert_not_called()
            assert await ctrl.search_vector_db_collection(proj, "q", limit=3, mode="hybrid") == [hyb_doc]
            assert await ctrl.search_vector_db_collection(proj, "q", limit=3, mode="vector") == [vec_doc]

            qd = MagicMock(spec=["default_vector_size", "search_by_vector"])
            qd.default_vector_size = 1536
            qd.search_by_vector = AsyncMock(return_value=[vec_doc])
            ctrl_qd = NLPController(qd, MagicMock(), emb, MagicMock())
            assert ctrl_qd.resolve_search_mode("hybrid") == "vector"
            assert ctrl_qd.resolve_search_mode("keyword") == "vector"
            assert await ctrl_qd.search_vector_db_collection(proj, "q", limit=3, mode="hybrid") == [vec_doc]

    asyncio.run(_run())


def test_pgvector_error_fallback():
    async def _run():
        class _Ctx:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                pass

            def begin(self):
                return self

            async def execute(self, *a, **kw):
                raise RuntimeError("db boom")

        pg = PGVectorProvider(db_client=lambda: _Ctx(), distance_method="cosine")
        pg.is_collection_existed = AsyncMock(return_value=True)
        assert await pg.search_by_keyword("collection_1536_777", "جامعة القاهرة", limit=5) == []
        pg.search_by_vector = AsyncMock(return_value=["fallback"])
        assert await pg.hybrid_search("collection_1536_777", "جامعة القاهرة", [0.1], limit=5) == ["fallback"]

    asyncio.run(_run())


def test_reranker_reorders_and_falls_back_on_error():
    import httpx
    from models.db_schemes import RetrievedDocument

    async def _run():
        settings = _dummy_settings(
            OPENROUTER_API_KEY="dummy-key",
            OPENROUTER_API_URL="https://openrouter.ai/api/v1",
            RERANK_ENABLED=True,
            RERANK_MODEL_ID="cohere/rerank-5-fast",
            LLM_MAX_RETRIES=2,
            RERANK_TIMEOUT_SECONDS=5.0,
        )
        docs = [
            RetrievedDocument(text="doc0", score=0.9),
            RetrievedDocument(text="doc1", score=0.5),
        ]

        # Reorder success path
        ok_resp = httpx.Response(
            200,
            json={"results": [{"index": 1, "relevance_score": 0.95}, {"index": 0, "relevance_score": 0.1}]},
            request=httpx.Request("POST", "https://openrouter.ai/api/v1/rerank"),
        )
        ok_client = MagicMock()
        ok_client.post = AsyncMock(return_value=ok_resp)
        with patch("controllers.BaseController.get_settings", return_value=settings):
            ctrl = NLPController(MagicMock(default_vector_size=1536), MagicMock(), MagicMock(), MagicMock(), rerank_client=ok_client)
        assert ctrl.should_rerank(None) is True
        assert ctrl.should_rerank(False) is False
        ranked, ok = await ctrl._rerank_documents("q", docs, top_n=2)
        assert ok is True and [d.text for d in ranked] == ["doc1", "doc0"] and ranked[0].score == 0.95

        # Transient 429 retries with backoff then succeeds
        req = httpx.Request("POST", "https://openrouter.ai/api/v1/rerank")
        retry_client = MagicMock()
        retry_client.post = AsyncMock(side_effect=[httpx.Response(429, request=req), ok_resp])
        with patch("controllers.BaseController.get_settings", return_value=settings):
            ctrl_retry = NLPController(MagicMock(default_vector_size=1536), MagicMock(), MagicMock(), MagicMock(), rerank_client=retry_client)
        with patch("asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
            ranked, ok = await ctrl_retry._rerank_documents("q", docs, top_n=2)
        assert ok is True and retry_client.post.await_count == 2 and mock_sleep.await_count == 1

        # Non-retryable 400 fails fast without sleeping
        bad_client = MagicMock()
        bad_client.post = AsyncMock(return_value=httpx.Response(400, request=req))
        with patch("controllers.BaseController.get_settings", return_value=settings):
            ctrl_bad = NLPController(MagicMock(default_vector_size=1536), MagicMock(), MagicMock(), MagicMock(), rerank_client=bad_client)
        with patch("asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
            fallback, ok = await ctrl_bad._rerank_documents("q", docs, top_n=1)
        assert ok is False and [d.text for d in fallback] == ["doc0"] and bad_client.post.await_count == 1 and mock_sleep.await_count == 0

        # Exhausted timeouts fall back cleanly to retrieval order
        to_client = MagicMock()
        to_client.post = AsyncMock(side_effect=httpx.ReadTimeout("timeout"))
        with patch("controllers.BaseController.get_settings", return_value=settings):
            ctrl_to = NLPController(MagicMock(default_vector_size=1536), MagicMock(), MagicMock(), MagicMock(), rerank_client=to_client)
        with patch("asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
            fallback, ok = await ctrl_to._rerank_documents("q", docs, top_n=1)
        assert ok is False and [d.text for d in fallback] == ["doc0"] and to_client.post.await_count == 3 and mock_sleep.await_count == 2

    asyncio.run(_run())


def test_reranker_concurrent_non_blocking():
    import time
    import httpx
    from models.db_schemes import RetrievedDocument

    async def _slow_post(*args, **kwargs):
        await asyncio.sleep(0.2)
        return httpx.Response(
            200,
            json={"results": [{"index": 0, "relevance_score": 0.9}, {"index": 1, "relevance_score": 0.2}]},
            request=httpx.Request("POST", "https://openrouter.ai/api/v1/rerank"),
        )

    async def _run():
        settings = _dummy_settings(
            OPENROUTER_API_KEY="dummy-key",
            OPENROUTER_API_URL="https://openrouter.ai/api/v1",
            RERANK_ENABLED=True,
            RERANK_MODEL_ID="cohere/rerank-5-fast",
        )
        client = MagicMock()
        client.post = AsyncMock(side_effect=_slow_post)
        with patch("controllers.BaseController.get_settings", return_value=settings):
            ctrl = NLPController(MagicMock(default_vector_size=1536), MagicMock(), MagicMock(), MagicMock(), rerank_client=client)
        docs = [RetrievedDocument(text="a", score=0.5), RetrievedDocument(text="b", score=0.4)]
        t0 = time.perf_counter()
        results = await asyncio.gather(*(ctrl._rerank_documents("q", docs, top_n=1) for _ in range(5)))
        elapsed = time.perf_counter() - t0
        assert all(ok for _, ok in results)
        # 5 concurrent 0.2s calls complete in ~0.2s rather than 1.0s
        assert elapsed < 0.5, f"expected concurrent execution, got {elapsed:.2f}s"

    asyncio.run(_run())


def test_openrouter_provider_timeout_retry_and_error_handling():
    from stores.llm.providers.OpenRouterProvider import OpenRouterProvider

    async def _run():
        p = OpenRouterProvider(api_key="dummy", request_timeout=12.0, max_retries=3)
        assert p.client.max_retries == 3
        assert p.client.timeout.read == 12.0
        p.set_generation_model("openai/gpt-4.1-mini")
        p.set_embedding_model("openai/text-embedding-3-small", 1536)

        with patch.object(p.client.chat.completions, "create", new_callable=AsyncMock, side_effect=RuntimeError("boom")):
            assert await p.generate_text("hi") is None
        with patch.object(p.client.embeddings, "create", new_callable=AsyncMock, side_effect=RuntimeError("boom")):
            assert await p.embed_text("hi") is None
        await p.close()

    asyncio.run(_run())
