# Semantic Ingestion and Search with LangChain and Postgres

## Objective

You must deliver a software capable of:

**Ingestion:** Read a PDF file and save its information in a PostgreSQL database with pgVector extension.

**Search:** Allow users to ask questions via command line (CLI) and receive answers based solely on the PDF content.

## CLI Example

Make your question:

```
QUESTION: What is the revenue of Company SuperTechIABrazil?
ANSWER: The revenue was 10 million reais.
```

---

Questions outside the context:

```
QUESTION: How many customers do we have in 2024?
ANSWER: I don't have the necessary information to answer your question.
```

## Mandatory Technologies

- **Language:** Python
- **Framework:** LangChain
- **Database:** PostgreSQL + pgVector
- **Database execution:** Docker & Docker Compose (docker-compose provided in the example repository)

## Recommended Packages

- **Split:** `from langchain_text_splitters import RecursiveCharacterTextSplitter`
- **Embeddings (OpenAI):** `from langchain_openai import OpenAIEmbeddings`
- **Embeddings (Gemini):** `from langchain_google_genai import GoogleGenerativeAIEmbeddings`
- **PDF:** `from langchain_community.document_loaders import PyPDFLoader`
- **Ingestion:** `from langchain_postgres import PGVector`
- **Search:** `similarity_search_with_score(query, k=10)`

## OpenAI

Create an OpenAI API Key.

- **Embedding model:** text-embedding-3-small
- **LLM model for answers:** gpt-5-nano

## Gemini

Create a Google API Key.

- **Embedding model:** models/embedding-001
- **LLM model for answers:** gemini-2.5-flash-lite

## Requirements

### 1. PDF Ingestion

- The PDF must be divided into chunks of 1000 characters with an overlap of 150.
- Each chunk must be converted into an embedding.
- The vectors must be stored in the PostgreSQL database with pgVector.

### 2. CLI Query

Create a Python script to simulate a chat in the terminal.

Steps when receiving a question:

1. Vectorize the question.
2. Search for the 10 most relevant results (k=10) in the vector database.
3. Build the prompt and call the LLM.
4. Return the answer to the user.

### Prompt to be used:

```
CONTEXT:
{concatenated results from the database}

RULES:
- Answer only based on the CONTEXT.
- If the information is not explicitly in the CONTEXT, answer:
  "I don't have the necessary information to answer your question."
- Never invent or use external knowledge.
- Never produce opinions or interpretations beyond what is written.

EXAMPLES OF QUESTIONS OUTSIDE THE CONTEXT:
Question: "What is the capital of France?"
Answer: "I don't have the necessary information to answer your question."

Question: "How many customers do we have in 2024?"
Answer: "I don't have the necessary information to answer your question."

Question: "Do you think this is good or bad?"
Answer: "I don't have the necessary information to answer your question."

USER QUESTION:
{user's question}

ANSWER THE "USER QUESTION"
```

## Mandatory Project Structure

Fork the repository to use the structure below: [Click here](#)

```
├── docker-compose.yml
├── requirements.txt      # Dependencies
├── .env.example          # Template for OPENAI_API_KEY variable
├── src/
│   ├── ingest.py         # PDF ingestion script
│   ├── search.py         # Search script
│   ├── chat.py           # CLI for user interaction
├── document.pdf          # PDF for ingestion
└── README.md             # Execution instructions
```

## Useful Repositories:

- LangChain Leveling Course
- Basic Template with Project Structure

## VirtualEnv for Python

Create and activate a virtual environment before installing dependencies:

```bash
python3 -m venv venv
source venv/bin/activate
```

## Execution Order

### 1. Start the database:

```bash
docker compose up -d
```

### 2. Run PDF ingestion:

```bash
python src/ingest.py
```

### 3. Run the chat:

```bash
python src/chat.py
```
