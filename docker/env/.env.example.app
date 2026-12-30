#############################
# Application
#############################

APP_NAME=mini-RAG
APP_VERSION=0.1

#############################
# File Upload
#############################

FILE_ALLOWED_TYPES=["text/plain","application/pdf"]
FILE_MAX_SIZE=10
FILE_DEFAULT_CHUNK_SIZE=512000
FILE_UPLOAD_SUCCESS=FILE_UPLOAD_SUCCESS

#############################
# PostgreSQL
#############################

POSTGRES_USERNAME=postgres
POSTGRES_PASSWORD=postgres_password
POSTGRES_HOST=pgvector
POSTGRES_PORT=5432
POSTGRES_MAIN_DATABASE=minirag

#############################
# LLM Backend
#############################

GENERATION_BACKEND=OPENROUTER
EMBEDDING_BACKEND=OPENROUTER

OPENAI_API_KEY=
OPENAI_API_URL=https://api.openai.com/v1

COHERE_API_KEY=

OPENROUTER_API_KEY=
OPENROUTER_API_URL=https://openrouter.ai/api/v1

#############################
# Observability (Langfuse)
#############################

LANGFUSE_PUBLIC_KEY=
LANGFUSE_SECRET_KEY=
LANGFUSE_BASE_URL=https://cloud.langfuse.com

#############################
# Security & Rate Limiting
#############################

SECURITY_GUARDRAILS_ENABLED=true
# Leave empty to disable API key auth in local dev; set a strong random key in production
APP_API_KEY=
RATE_LIMIT_ENABLED=true
RATE_LIMIT_REQUESTS_PER_MINUTE=60
# Optional: set redis://:YOUR_REDIS_PASSWORD@redis:6379/0 for distributed multi-worker rate limiting
REDIS_URL=

#############################
# Models
#############################

GENERATION_MODEL_ID=openai/gpt-4.1-mini

EMBEDDING_MODEL_ID=openai/text-embedding-3-small
EMBEDDING_MODEL_SIZE=1536

INPUT_DAFAULT_MAX_CHARACTERS=1024
GENERATION_DAFAULT_MAX_TOKENS=200
GENERATION_DAFAULT_TEMPERATURE=0.1

#############################
# Vector DB
#############################

VECTOR_DB_BACKEND=QDRANT
VECTOR_DB_PATH=qdrant_db
QDRANT_URL=http://qdrant:6333
VECTOR_DB_DISTANCE_METHOD=cosine
VECTOR_DB_PGVEC_INDEX_THRESHOLD=100
RERANK_ENABLED=true
RERANK_MODEL_ID=cohere/rerank-5-fast
RERANK_TOP_K_CANDIDATES=20
RERANK_MIN_SCORE=0.15
RERANK_TIMEOUT_SECONDS=15
LLM_REQUEST_TIMEOUT_SECONDS=30
LLM_MAX_RETRIES=2

#############################
# Language
#############################

PRIMARY_LANG=ar
DEFAULT_LANG=en
