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
    async def _run():
        with patch("controllers.BaseController.get_settings", return_value=_dummy_settings()):
            emb = MagicMock()
            emb.embed_text.return_value = [[0.1, 0.2]]
            pg = MagicMock(default_vector_size=1536)
            pg.search_by_keyword = AsyncMock(return_value=["kw"])
            pg.hybrid_search = AsyncMock(return_value=["hyb"])
            pg.search_by_vector = AsyncMock(return_value=["vec"])
            ctrl = NLPController(pg, MagicMock(), emb, MagicMock())
            proj = MagicMock(project_id=777)

            assert await ctrl.search_vector_db_collection(proj, "q", limit=3, mode="keyword") == ["kw"]
            emb.embed_text.assert_not_called()
            assert await ctrl.search_vector_db_collection(proj, "q", limit=3, mode="hybrid") == ["hyb"]
            assert await ctrl.search_vector_db_collection(proj, "q", limit=3, mode="vector") == ["vec"]

            qd = MagicMock(spec=["default_vector_size", "search_by_vector"])
            qd.default_vector_size = 1536
            qd.search_by_vector = AsyncMock(return_value=["vec"])
            ctrl_qd = NLPController(qd, MagicMock(), emb, MagicMock())
            assert ctrl_qd.resolve_search_mode("hybrid") == "vector"
            assert ctrl_qd.resolve_search_mode("keyword") == "vector"
            assert await ctrl_qd.search_vector_db_collection(proj, "q", limit=3, mode="hybrid") == ["vec"]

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
    from models.db_schemes import RetrievedDocument

    settings = _dummy_settings(
        OPENROUTER_API_KEY="dummy-key",
        OPENROUTER_API_URL="https://openrouter.ai/api/v1",
        RERANK_ENABLED=True,
        RERANK_MODEL_ID="cohere/rerank-5-fast",
    )
    with patch("controllers.BaseController.get_settings", return_value=settings):
        ctrl = NLPController(MagicMock(default_vector_size=1536), MagicMock(), MagicMock(), MagicMock())
    assert ctrl.should_rerank(None) is True
    assert ctrl.should_rerank(False) is False

    docs = [
        RetrievedDocument(text="doc0", score=0.9),
        RetrievedDocument(text="doc1", score=0.5),
    ]
    fake_resp = MagicMock()
    fake_resp.__enter__.return_value.read.return_value = (
        b'{"results":[{"index":1,"relevance_score":0.95},{"index":0,"relevance_score":0.1}]}'
    )
    with patch("urllib.request.urlopen", return_value=fake_resp):
        ranked, ok = ctrl._rerank_documents("q", docs, top_n=2)
    assert ok is True and [d.text for d in ranked] == ["doc1", "doc0"] and ranked[0].score == 0.95

    with patch("urllib.request.urlopen", side_effect=RuntimeError("timeout")):
        fallback, ok = ctrl._rerank_documents("q", docs, top_n=1)
    assert ok is False and [d.text for d in fallback] == ["doc0"]
