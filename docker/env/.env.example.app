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

OPENROUTER_API_KEY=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
OPENROUTER_API_URL=https://openrouter.ai/api/v1

#############################
# Models
#############################

GENERATION_MODEL_ID=openai/gpt-4o-mini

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
QDRANT_URL=http://localhost:6333
VECTOR_DB_DISTANCE_METHOD=cosine

#############################
# Language
#############################

PRIMARY_LANG=ar
DEFAULT_LANG=en

#############################
# Celery (Optional)
#############################

CELERY_BROKER_URL=amqp://minirag_user:minirag_rabbitmq_2222@localhost:5672/minirag_vhost
CELERY_RESULT_BACKEND=redis://:minirag_redis_2222@localhost:6379/0
CELERY_FLOWER_PASSWORD=minirag_flower_2222
