from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
import httpx
import inspect
import logging
from routes import base, data, nlp
from helpers.config import get_settings
from helpers.security import RedisSlidingWindowRateLimiter, SlidingWindowRateLimiter, verify_api_key
from stores.llm.LLMProviderFactory import LLMProviderFactory
from stores.vectordb.VectorDBProviderFactory import VectorDBProviderFactory
from stores.llm.templates.template_parser import TemplateParser
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker

# Import metrics setup
from utils.metrics import record_guardrail_event, setup_metrics
from langfuse import get_client

logger = logging.getLogger("uvicorn.error")

app = FastAPI()

_PROTECTED_PREFIXES = ("/api/v1/data", "/api/v1/nlp")


@app.middleware("http")
async def security_middleware(request: Request, call_next):
    path = request.url.path
    if path.startswith(_PROTECTED_PREFIXES):
        settings = getattr(app, "security_settings", None)
        if settings is None:
            settings = get_settings()
        api_key = request.headers.get("X-API-Key")
        if not verify_api_key(api_key, settings.APP_API_KEY):
            record_guardrail_event("auth_failed")
            return JSONResponse(status_code=401, content={"signal": "unauthorized"})
        if settings.RATE_LIMIT_ENABLED:
            limiter = getattr(app, "rate_limiter", None)
            if limiter is None:
                limiter = SlidingWindowRateLimiter(
                    max_requests=settings.RATE_LIMIT_REQUESTS_PER_MINUTE,
                    window_seconds=60,
                )
                app.rate_limiter = limiter
            # Trust X-Real-IP (set by Nginx from $remote_addr), never spoofable X-Forwarded-For
            real_ip = (request.headers.get("X-Real-IP") or "").strip()
            client_id = api_key or real_ip or (request.client.host if request.client else "unknown")
            res = limiter.allow(client_id)
            allowed, retry_after = await res if inspect.isawaitable(res) else res
            if not allowed:
                record_guardrail_event("rate_limited")
                return JSONResponse(
                    status_code=429,
                    content={"signal": "rate_limit_exceeded"},
                    headers={"Retry-After": str(retry_after)},
                )
    return await call_next(request)


# Register Prometheus after security_middleware so 401/429 responses are tracked too
setup_metrics(app)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception(f"Unhandled error on {request.method} {request.url.path}: {exc}")
    return JSONResponse(status_code=500, content={"signal": "internal_server_error"})


async def startup_span():
    settings = get_settings()
    app.security_settings = settings
    if settings.REDIS_URL:
        app.rate_limiter = RedisSlidingWindowRateLimiter(
            redis_url=settings.REDIS_URL,
            max_requests=settings.RATE_LIMIT_REQUESTS_PER_MINUTE,
            window_seconds=60,
        )
        logger.info("Rate limiter using Redis backend")
    else:
        app.rate_limiter = SlidingWindowRateLimiter(
            max_requests=settings.RATE_LIMIT_REQUESTS_PER_MINUTE,
            window_seconds=60,
        )
        logger.info("Rate limiter using in-memory backend (set REDIS_URL for distributed mode)")

    postgres_conn = f"postgresql+asyncpg://{settings.POSTGRES_USERNAME}:{settings.POSTGRES_PASSWORD}@{settings.POSTGRES_HOST}:{settings.POSTGRES_PORT}/{settings.POSTGRES_MAIN_DATABASE}"

    app.db_engine = create_async_engine(postgres_conn)
    app.db_client = sessionmaker(
        app.db_engine, class_=AsyncSession, expire_on_commit=False
    )

    llm_provider_factory = LLMProviderFactory(settings)
    vectordb_provider_factory = VectorDBProviderFactory(config=settings,db_client=app.db_client)

    # generation client
    app.generation_client = llm_provider_factory.create(provider=settings.GENERATION_BACKEND)
    app.generation_client.set_generation_model(model_id = settings.GENERATION_MODEL_ID)

    # embedding client
    app.embedding_client = llm_provider_factory.create(provider=settings.EMBEDDING_BACKEND)
    app.embedding_client.set_embedding_model(model_id=settings.EMBEDDING_MODEL_ID,
                                             embedding_size=settings.EMBEDDING_MODEL_SIZE)
    
    # vector db client
    app.vectordb_client = vectordb_provider_factory.create(
        provider=settings.VECTOR_DB_BACKEND
    )
    await app.vectordb_client.connect()

    app.template_parser = TemplateParser(
        language=settings.PRIMARY_LANG,
        default_language=settings.DEFAULT_LANG,
    )
    app.rerank_client = httpx.AsyncClient(
        timeout=httpx.Timeout(
            settings.RERANK_TIMEOUT_SECONDS,
            connect=min(5.0, settings.RERANK_TIMEOUT_SECONDS),
        )
    )


async def shutdown_span():
    for resource_name, method_name in (
        ("rate_limiter", "aclose"),
        ("rerank_client", "aclose"),
        ("generation_client", "close"),
        ("embedding_client", "close"),
        ("db_engine", "dispose"),
        ("vectordb_client", "disconnect"),
    ):
        resource = getattr(app, resource_name, None)
        closer = getattr(resource, method_name, None) if resource is not None else None
        if closer is not None:
            try:
                await closer()
            except Exception as e:
                logger.warning(f"Error closing {resource_name}: {e}")
    try:
        get_client().flush()
    except Exception as e:
        logger.warning(f"Error flushing Langfuse: {e}")

app.on_event("startup")(startup_span)
app.on_event("shutdown")(shutdown_span)

app.include_router(base.base_router)
app.include_router(data.data_router)
app.include_router(nlp.nlp_router)