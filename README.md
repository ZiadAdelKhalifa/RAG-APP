# RAG-APP — Production-Oriented Multilingual RAG Backend

A modular, multi-tenant **Retrieval-Augmented Generation (RAG)** backend built with **FastAPI**, **MongoDB (Motor)**, **Qdrant**, **LangChain**, and a pluggable **Multi-Provider LLM Factory** supporting **OpenAI**, **Cohere**, and **OpenRouter**.

Designed around a clean **MVC / Factory Architecture**, `RAG-APP` isolates documents and vector indexes per `project_id`, supports **English & Arabic** grounded prompt templates, and runs MongoDB in Docker Compose for repeatable local and production workflows.

---

## System Architecture

```mermaid
flowchart TD
    Client[Client / Swagger UI] --> API[FastAPI REST API - /api/v1]

    subgraph Ingestion & Indexing Pipeline
        API -->|POST /data/upload| DC[DataController + aiofiles]
        DC -->|Store File & Metadata| FS[(Local Project Assets)]
        DC --> MDB[(MongoDB - Projects, Assets, Chunks)]
        API -->|POST /data/process| PC[ProcessController: PyMuPDF / TextLoader + RecursiveCharacterTextSplitter]
        PC --> MDB
        API -->|POST /nlp/index/push| NC1[NLPController: Paginated Batch Indexing]
        MDB --> NC1
        NC1 -->|Generate Embeddings| EMB[LLMProviderFactory: OpenAI / Cohere / OpenRouter]
        NC1 -->|Upsert Vectors| QDR[(Qdrant Vector DB)]
    end

    subgraph Retrieval & Grounded RAG Pipeline
        API -->|POST /nlp/index/search & /answer| NC2[NLPController]
        NC2 -->|Embed Query| EMB
        NC2 -->|Top-K Similarity Search| QDR
        NC2 -->|Localized Prompt Templates: EN / AR| TPL[TemplateParser]
        NC2 -->|Grounded Generation| GEN[LLMProviderFactory: OpenAI / Cohere / OpenRouter]
        GEN --> API
    end
```

---

## Key Features

- **Multi-Project Isolation**: Every upload, document chunk, and Qdrant vector collection is scoped by `project_id`, enabling clean multi-tenant knowledge bases.
- **Pluggable Multi-Provider LLM Factory**: Decouples both **generation** and **embedding** backends behind `LLMInterface` + `LLMProviderFactory`, allowing independent mixing of **OpenAI**, **Cohere**, and **OpenRouter** via `.env` configuration.
- **Pluggable Vector Database Layer**: Abstracts vector operations behind `VectorDBInterface` + `VectorDBProviderFactory`, powered by **Qdrant** (`QdrantDBProvider`) with configurable distance metrics (`cosine`, `dot`).
- **Multilingual Grounded Prompting (`EN` & `AR`)**: `TemplateParser` dynamically resolves localized system, document, and footer templates (`stores/llm/templates/locales/en` and `ar`) to keep answers strictly grounded in retrieved chunks and in the user's query language.
- **Async File Streaming & Chunking**: Streams uploads asynchronously with `aiofiles`, validates allowed file types and size limits, parses `.pdf` (`PyMuPDFLoader`) and `.txt` (`TextLoader`), and splits text with configurable `chunk_size` and `overlap_size`.
- **Paginated Batch Vector Indexing**: Reads chunks from MongoDB in pages and indexes embeddings cleanly into Qdrant with optional full collection reset (`do_reset`).
- **Containerized Database Infrastructure**: Ships with a Docker Compose setup for **MongoDB 7** (`mongo:7-jammy`) using named volumes and an isolated bridge network.

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Web Framework & Validation** | FastAPI, Uvicorn, Pydantic v2, `pydantic-settings`, `aiofiles` |
| **LLM & Embedding Providers** | OpenAI, Cohere, OpenRouter (via Factory Pattern) |
| **Document Processing** | LangChain (`PyMuPDFLoader`, `TextLoader`, `RecursiveCharacterTextSplitter`), PyMuPDF |
| **Databases** | MongoDB 7 (`motor`, `pydantic-mongo`), Qdrant (`qdrant-client`) |
| **Infrastructure** | Docker, Docker Compose |

---

## Project Structure

```text
RAG-APP/
├── docker/
│   ├── docker-compose.yml              # MongoDB 7 container, named volume & network
│   └── .env.example                    # MongoDB container credentials template
├── src/
│   ├── main.py                         # FastAPI app, startup/shutdown lifecycle & routers
│   ├── requirements.txt                # Pinned Python dependencies
│   ├── .env.example                    # Safe environment configuration template
│   ├── helpers/
│   │   └── config.py                   # Pydantic BaseSettings environment configuration
│   ├── routes/
│   │   ├── base.py                     # Health & app metadata endpoint
│   │   ├── data.py                     # Upload & document chunking endpoints
│   │   ├── nlp.py                      # Indexing, collection info, search & RAG answer endpoints
│   │   └── schemes/                    # Request schemas (ProcessRequest, PushRequest, SearchRequest)
│   ├── controllers/
│   │   ├── DataController.py           # File validation & unique asset path generation
│   │   ├── ProcessController.py        # PDF/TXT loading & recursive text chunking
│   │   ├── ProjectController.py        # Per-project storage path management
│   │   └── NLPController.py            # Vector indexing, semantic search & RAG orchestration
│   ├── models/
│   │   ├── ProjectModel.py             # Async MongoDB CRUD for projects
│   │   ├── AssetModel.py               # Async MongoDB CRUD for uploaded file assets
│   │   ├── ChunkModel.py               # Async MongoDB CRUD & paginated chunk queries
│   │   ├── db_schemes/                 # MongoDB Pydantic models (Project, Asset, DataChunk)
│   │   └── enums/                      # Response signals, DB collections, asset & processing enums
│   └── stores/
│       ├── llm/
│       │   ├── LLMinterface.py         # Abstract LLM/Embedding interface
│       │   ├── LLMProviderFactory.py   # Provider factory (OpenAI, Cohere, OpenRouter)
│       │   ├── providers/              # OpenAIProvider, CoHereProvider, OpenRouterProvider
│       │   └── templates/              # TemplateParser & localized EN / AR RAG templates
│       └── vectordb/
│           ├── VectorDBInterface.py    # Abstract VectorDB interface
│           ├── VectorDBProviderFactory.py
│           └── providers/              # QdrantDBProvider
└── README.md
```

---

## REST API Reference

Interactive Swagger documentation is available at `http://localhost:5000/docs` once the server is running.

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/v1/` | Returns `app_name` and `app_version` (health check). |
| `POST` | `/api/v1/data/upload/{project_id}` | Uploads a PDF/TXT file (`multipart/form-data`) and registers it in MongoDB. |
| `POST` | `/api/v1/data/process/{project_id}` | Parses and chunks uploaded project files into MongoDB. |
| `POST` | `/api/v1/nlp/index/push/{project_id}` | Generates embeddings and upserts all project chunks into Qdrant. |
| `GET` | `/api/v1/nlp/index/info/{project_id}` | Returns Qdrant vector collection stats for the project. |
| `POST` | `/api/v1/nlp/index/search/{project_id}` | Runs semantic similarity search and returns top-`limit` chunks. |
| `POST` | `/api/v1/nlp/index/answer/{project_id}` | Executes full grounded RAG answering (`answer`, `full_prompt`, `chat_history`). |

### Example Workflow Requests

**1. Process Uploaded Files into Chunks**
```json
// POST /api/v1/data/process/demo-project
{
  "file_id": null,
  "chunk_size": 500,
  "overlap_size": 50,
  "do_reset": 0
}
```

**2. Push Chunks to Qdrant Vector Index**
```json
// POST /api/v1/nlp/index/push/demo-project
{
  "do_reset": 1
}
```

**3. Ask a Grounded RAG Question**
```json
// POST /api/v1/nlp/index/answer/demo-project
{
  "text": "Summarize the key findings from the uploaded document.",
  "limit": 5
}
```

---

## Quickstart

### 1. Clone the Repository

```bash
git clone https://github.com/ZiadAdelKhalifa/RAG-APP.git
cd RAG-APP
```

### 2. Start MongoDB with Docker Compose

Copy `docker/.env.example` to `docker/.env` and set your MongoDB root credentials:

```dotenv
MONGO_INITDB_ROOT_USERNAME=admin
MONGO_INITDB_ROOT_PASSWORD=your_secure_password
```

Launch MongoDB:

```bash
cd docker
docker compose up -d
cd ..
```

### 3. Set Up Python Environment & Install Dependencies

```bash
python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

pip install -r src/requirements.txt
```

### 4. Configure Application Environment (`src/.env`)

Copy `src/.env.example` to `src/.env` and fill in your API keys (matching `src/helpers/config.py`):

```dotenv
APP_NAME="RAG-APP"
APP_VERSION="1.0.0"

# File Upload Constraints
FILE_ALLOWED_TYPES=["text/plain", "application/pdf"]
FILE_MAX_SIZE=10
FILE_DEFAULT_CHUNK_SIZE=512000
FILE_UPLOAD_SUCCESS="file_upload_success"

# MongoDB Connection (mapped to port 27007 in docker-compose.yml)
MONGODB_URL="mongodb://admin:your_secure_password@localhost:27007"
MONGODB_DATABASE="mini-rag"

# PostgreSQL Settings (if configured in Settings)
POSTGRES_USERNAME="postgres"
POSTGRES_PASSWORD="postgres_password"
POSTGRES_HOST="localhost"
POSTGRES_PORT=5432
POSTGRES_MAIN_DATABASE="minirag"

# LLM & Embedding Backends ("OPENAI" | "COHERE" | "OPENROUTER")
GENERATION_BACKEND="OPENROUTER"
EMBEDDING_BACKEND="COHERE"

OPENAI_API_KEY="your_openai_api_key"
OPENAI_API_URL=""
COHERE_API_KEY="your_cohere_api_key"
OPENROUTER_API_KEY="your_openrouter_api_key"
OPENROUTER_API_URL="https://openrouter.ai/api/v1"

GENERATION_MODEL_ID="openai/gpt-4o-mini"
EMBEDDING_MODEL_ID="embed-multilingual-light-v3.0"
EMBEDDING_MODEL_SIZE=384

INPUT_DAFAULT_MAX_CHARACTERS=1024
GENERATION_DAFAULT_MAX_TOKENS=512
GENERATION_DAFAULT_TEMPERATURE=0.2

# Vector Database (Qdrant)
VECTOR_DB_BACKEND="QDRANT"
VECTOR_DB_PATH="qdrant_db"
VECTOR_DB_DISTANCE_METHOD="cosine"

# Prompt Localization ("en" or "ar")
PRIMARY_LANG="en"
DEFAULT_LANG="en"
```

### 5. Run the FastAPI Server

```bash
cd src
uvicorn main:app --reload --host 0.0.0.0 --port 5000
```

Open `http://localhost:5000/docs` to test every endpoint interactively via Swagger UI.
