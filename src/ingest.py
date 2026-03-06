"""Object-oriented Ingest System for PDF ingestion."""

import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_postgres import PGVector


class OllamaManager:
    """Manager for Ollama model operations."""
    
    _ollama_available = None
    
    @classmethod
    def check_ollama(cls) -> bool:
        """Check if langchain_ollama is available."""
        if cls._ollama_available is not None:
            return cls._ollama_available
        try:
            from langchain_ollama import OllamaEmbeddings
            cls._ollama_available = True
        except ImportError:
            cls._ollama_available = False
        return cls._ollama_available
    
    @staticmethod
    def pull_model(model_name: str, verbose: bool = False) -> bool:
        """Pull an Ollama model if not already available."""
        import subprocess
        try:
            if verbose:
                print(f"Checking/pulling Ollama model: {model_name}")
            result = subprocess.run(
                ["ollama", "pull", model_name],
                capture_output=True,
                text=True,
                timeout=300
            )
            if result.returncode == 0:
                if verbose:
                    print(f"Model {model_name} is ready")
                return True
            else:
                if verbose:
                    print(f"Failed to pull model: {result.stderr}")
                return False
        except Exception as e:
            if verbose:
                print(f"Error pulling model: {e}")
            return False


class EmbeddingsManager:
    """Manager for embeddings operations."""
    
    def __init__(self):
        from dotenv import load_dotenv
        load_dotenv()
        
        self.ollama_embedding_model = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
        self.force_ollama = os.getenv("FORCE_OLLAMA", "true").lower() == "true"
        self._embeddings = None
    
    def get_embeddings(self):
        """Get embeddings model based on available providers."""
        if self._embeddings is not None:
            return self._embeddings
        
        if OllamaManager.check_ollama():
            from langchain_ollama import OllamaEmbeddings
            if OllamaManager.pull_model(self.ollama_embedding_model):
                print(f"Using Ollama embeddings: {self.ollama_embedding_model}")
                self._embeddings = OllamaEmbeddings(model=self.ollama_embedding_model)
                return self._embeddings
            elif self.force_ollama:
                raise ValueError(
                    f"Ollama model '{self.ollama_embedding_model}' failed to load. "
                    f"Please ensure Ollama is running: ollama serve"
                )
        elif self.force_ollama:
            raise ValueError(
                "Ollama is not available but FORCE_OLLAMA=true. "
                "Please install: pip install langchain-ollama"
            )
        
        # Fallback to OpenAI or Google
        openai_key = os.getenv("OPENAI_API_KEY")
        google_key = os.getenv("GOOGLE_API_KEY")
        
        if openai_key:
            from langchain_openai import OpenAIEmbeddings
            model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
            print(f"Using OpenAI embeddings: {model}")
            self._embeddings = OpenAIEmbeddings(model=model, openai_api_key=openai_key)
            return self._embeddings
        elif google_key:
            from langchain_google_genai import GoogleGenerativeAIEmbeddings
            model = os.getenv("GOOGLE_EMBEDDING_MODEL", "models/embedding-001")
            print(f"Using Gemini embeddings: {model}")
            self._embeddings = GoogleGenerativeAIEmbeddings(model=model, google_api_key=google_key)
            return self._embeddings
        else:
            raise ValueError("No embeddings provider available.")


class VectorStoreManager:
    """Manager for vector store operations."""
    
    def __init__(self, embeddings_manager: EmbeddingsManager):
        from dotenv import load_dotenv
        load_dotenv()
        
        self.embeddings_manager = embeddings_manager
        self.database_url = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/rag")
        self.collection_name = os.getenv("PG_VECTOR_COLLECTION_NAME", "pdf_documents")
        self._vector_store = None
    
    def get_vector_store(self) -> PGVector:
        if self._vector_store is not None:
            return self._vector_store
        
        embeddings = self.embeddings_manager.get_embeddings()
        self._vector_store = PGVector(
            embeddings=embeddings,
            collection_name=self.collection_name,
            connection=self.database_url,
        )
        return self._vector_store
    
    def delete_collection(self):
        vs = self.get_vector_store()
        vs.delete_collection()
        self._vector_store = None


class PDFIngestor:
    """Manager for PDF ingestion operations."""
    
    def __init__(self, vector_store_manager: VectorStoreManager):
        from dotenv import load_dotenv
        load_dotenv()
        
        self.vector_store_manager = vector_store_manager
        self.pdf_path = os.getenv("PDF_PATH", "document.pdf")
        self.chunk_size = 1000
        self.chunk_overlap = 150
    
    def ingest(self, pre_delete: bool = True) -> int:
        """Ingest PDF file into the vector store."""
        print(f"Loading PDF from: {self.pdf_path}")
        
        # Load PDF
        loader = PyPDFLoader(self.pdf_path)
        documents = loader.load()
        print(f"Loaded {len(documents)} pages from PDF")
        
        # Split into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            is_separator_regex=False,
        )
        chunks = text_splitter.split_documents(documents)
        print(f"Split into {len(chunks)} chunks")
        
        # Get vector store and ingest
        if pre_delete:
            self.vector_store_manager.delete_collection()
        
        vector_store = self.vector_store_manager.get_vector_store()
        vector_store.add_documents(documents=chunks)
        
        print(f"Successfully ingested {len(chunks)} chunks into the database!")
        return len(chunks)
    
    def search_similar(self, query: str, k: int = 10):
        """Search for similar documents."""
        vector_store = self.vector_store_manager.get_vector_store()
        return vector_store.similarity_search_with_score(query, k=k)


# Main function
def main():
    """Main function to ingest PDF into the database."""
    embeddings_manager = EmbeddingsManager()
    vector_store_manager = VectorStoreManager(embeddings_manager)
    ingestor = PDFIngestor(vector_store_manager)
    ingestor.ingest(pre_delete=True)


if __name__ == "__main__":
    main()
