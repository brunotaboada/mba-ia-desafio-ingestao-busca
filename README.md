# MBA Software Engineering with AI - Full Cycle

## Semantic Ingestion and Search with LangChain and Postgres

This project implements a RAG (Retrieval-Augmented Generation) system that allows users to ask questions about a PDF document and receive answers based solely on its content.

## Features

- **PDF Ingestion**: Reads a PDF file, splits it into chunks, generates embeddings, and stores them in PostgreSQL with pgVector.
- **Semantic Search**: Vectorizes user questions and retrieves the most relevant chunks from the database.
- **LLM-Powered Answers**: Uses Ollama (local) by default, with optional OpenAI or Google Gemini support.
- **Interactive CLI**: Simple command-line interface for asking questions.

## Prerequisites

- Python 3.10+
- Docker and Docker Compose
- Ollama installed locally (recommended), OR OpenAI/Google API Key

## Setup

### 1. Clone and navigate to the project

```bash
cd mba-ia-desafio-ingestao-busca
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Copy the example file and fill in your settings:

```bash
cp .env.example .env
```

Edit `.env` and configure your preferred provider:

```env
# === Default: Ollama (local, free) ===
FORCE_OLLAMA=true
OLLAMA_MODEL=llama3.2
OLLAMA_EMBEDDING_MODEL=llama3.2

# === Optional: OpenAI ===
# OPENAI_API_KEY=your_openai_api_key_here

# === Optional: Google Gemini ===
# GOOGLE_API_KEY=your_google_api_key_here

# Database (pre-configured):
DATABASE_URL=postgresql://postgres:postgres@localhost:5432/rag
PG_VECTOR_COLLECTION_NAME=pdf_documents
PDF_PATH=document.pdf
```

### 5. Install and start Ollama (optional, for local LLM)

```bash
# Install Ollama
curl -fsSL https://ollama.com/install.sh | sh

# Pull required models
ollama pull llama3.2
ollama pull qwen3-embedding:latest
```

## Execution

### Step 1: Start the Database

```bash
docker compose up -d
```

This will start PostgreSQL with the pgVector extension.

### Step 2: Ingest the PDF

```bash
python src/ingest.py
```

This will:
- Load the PDF file (by default: `document.pdf` in project root)
- Split it into chunks
- Generate embeddings using Ollama
- Store vectors in PostgreSQL

### Step 3: Start the Chat

```bash
python src/chat.py
```

Now you can ask questions about the PDF content!

Example:
```
QUESTION: What is the revenue of Company SuperTechIABrazil?
ANSWER: The revenue was R$ 10.000.000,00.
```

To exit, type `exit`, `quit`, or press Ctrl+C.

## Providers

### Ollama (Default)
- **Embedding**: `qwen3-embedding:latest`
- **LLM**: `llama3.2` or `gpt-oss:120b-cloud`
- Free, runs locally

### OpenAI
- **Embedding**: `text-embedding-3-small`
- **LLM**: `gpt-4o-mini`
- Requires API key

### Google Gemini
- **Embedding**: `models/embedding-001`
- **LLM**: `gemini-2.0-flash`
- Requires API key

## Technologies

- **Language**: Python 3.10+
- **Framework**: LangChain
- **Database**: PostgreSQL + pgVector
- **Embedding Models**: Ollama `qwen3-embedding:latest` (default), OpenAI, or Google
- **LLM Models**: Ollama (default), OpenAI, or Google Gemini
- **PDF Loader**: PyPDFLoader
- **Text Splitter**: RecursiveCharacterTextSplitter

## Project Structure

```
├── docker-compose.yml      # PostgreSQL with pgVector setup
├── requirements.txt        # Python dependencies
├── .env.example           # Environment variables template
├── .env                   # Your environment variables (not committed)
├── src/
│   ├── ingest.py          # PDF ingestion script
│   ├── search.py          # Search and LLM integration
│   └── chat.py            # CLI for user interaction
├── document.pdf           # PDF file to ingest
└── README.md              # This file
```

## Troubleshooting

### Database connection errors

Make sure Docker is running and the database is healthy:

```bash
docker compose ps
docker compose logs postgres
```

### Ollama not running

Start Ollama and pull required models:

```bash
ollama serve
ollama pull llama3.2
ollama pull qwen3-embedding:latest
```

### No documents found

Make sure you have the PDF file in the proper location (`./document.pdf` from project root), or check that the ingestion completed successfully.

## License

This project is for educational purposes as part of the MBA in Software Engineering with AI at Full Cycle.
