# MBA Software Engineering with AI - Full Cycle

## Semantic Ingestion and Search with LangChain and Postgres

This project implements a RAG (Retrieval-Augmented Generation) system that allows users to ask questions about a PDF document and receive answers based solely on its content.

## Features

- **PDF Ingestion**: Reads a PDF file, splits it into chunks, generates embeddings, and stores them in PostgreSQL with pgVector.
- **Semantic Search**: Vectorizes user questions and retrieves the most relevant chunks from the database.
- **LLM-Powered Answers**: Uses OpenAI or Gemini to generate answers based on the retrieved context.
- **Interactive CLI**: Simple command-line interface for asking questions.

## Prerequisites

- Python 3.10+
- Docker and Docker Compose
- OpenAI API Key OR Google API Key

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

Copy the example file and fill in your API keys:

```bash
cp .env.example .env
```

Edit `.env` and add your API keys:

```env
# Choose one of the following:
OPENAI_API_KEY=your_openai_api_key_here
# OR
GOOGLE_API_KEY=your_google_api_key_here

# The other variables are pre-configured:
DATABASE_URL=postgresql://postgres:postgres@localhost:5432/rag
PG_VECTOR_COLLECTION_NAME=pdf_documents
PDF_PATH=document.pdf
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
- Load the PDF file
- Split it into 1000-character chunks with 150-character overlap
- Generate embeddings
- Store vectors in PostgreSQL

### Step 3: Start the Chat

```bash
python src/chat.py
```

Now you can ask questions about the PDF content!

Example:
```
QUESTION: What is the revenue of Company SuperTechIABrazil?
ANSWER: The revenue was 10 million reais.
```

To exit, type `exit`, `quit`, or press Ctrl+C.

## Technologies

- **Language**: Python 3.10+
- **Framework**: LangChain
- **Database**: PostgreSQL + pgVector
- **Embedding Models**: OpenAI `text-embedding-3-small` or Google `models/embedding-001`
- **LLM Models**: OpenAI `gpt-5-nano` or Google `gemini-2.5-flash-lite`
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

### API key errors

Ensure you've set either `OPENAI_API_KEY` or `GOOGLE_API_KEY` in the `.env` file.

### No documents found

Make sure you've run the ingestion step before asking questions:

```bash
python src/ingest.py
```

## License

This project is for educational purposes as part of the MBA in Software Engineering with AI at Full Cycle.
