"""Object-oriented Search System for RAG queries."""

import os
import subprocess
from functools import lru_cache
from typing import List, Tuple, Any, Optional

from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_postgres.vectorstores import PGVector


class OllamaManager:
    """Manager for Ollama model operations."""
    
    _ollama_available = None
    
    @classmethod
    def check_ollama(cls) -> bool:
        """Check if langchain_ollama is available."""
        if cls._ollama_available is not None:
            return cls._ollama_available
        try:
            from langchain_ollama import OllamaEmbeddings, ChatOllama
            cls._ollama_available = True
        except ImportError:
            cls._ollama_available = False
        return cls._ollama_available
    
    @staticmethod
    def pull_model(model_name: str, verbose: bool = False) -> bool:
        """
        Pull an Ollama model if not already available.
        
        Args:
            model_name: Name of the Ollama model to pull
            verbose: Whether to print status messages
            
        Returns:
            True if successful, False otherwise
        """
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
        except subprocess.TimeoutExpired:
            if verbose:
                print(f"Timeout while pulling model {model_name}")
            return False
        except FileNotFoundError:
            if verbose:
                print("Ollama CLI not found. Please install Ollama: https://ollama.com")
            return False
        except Exception as e:
            if verbose:
                print(f"Error pulling model: {e}")
            return False


class EmbeddingsManager:
    """Manager for embeddings operations."""
    
    def __init__(self):
        """Initialize the embeddings manager."""
        from dotenv import load_dotenv
        load_dotenv()
        
        self.ollama_embedding_model = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
        self.force_ollama = os.getenv("FORCE_OLLAMA", "true").lower() == "true"
        self._embeddings = None
    
    @lru_cache(maxsize=1)
    def get_embeddings(self):
        """
        Get embeddings model based on available providers.
        
        Returns:
            Embeddings model instance
        """
        if self._embeddings is not None:
            return self._embeddings
        
        # Try Ollama first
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
                f"Ollama is not available but FORCE_OLLAMA=true. "
                "Please install: pip install langchain-ollama"
            )
        
        # Ask for alternatives
        return self._ask_for_alternatives()
    
    def _ask_for_alternatives(self):
        """Ask user to choose an alternative provider."""
        openai_key = os.getenv("OPENAI_API_KEY")
        google_key = os.getenv("GOOGLE_API_KEY")
        
        print("\n" + "=" * 60)
        print("Ollama is not available. Available alternatives:")
        print("  1. OpenAI (requires OPENAI_API_KEY)")
        print("  2. Google Gemini (requires GOOGLE_API_KEY)")
        print("  3. Exit")
        print("=" * 60)
        
        choice = input("Choose an option (1-3): ").strip()
        
        if choice == "1" and openai_key:
            from langchain_openai import OpenAIEmbeddings
            model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
            print(f"Using OpenAI embeddings: {model}")
            self._embeddings = OpenAIEmbeddings(model=model, openai_api_key=openai_key)
            return self._embeddings
        elif choice == "2" and google_key:
            from langchain_google_genai import GoogleGenerativeAIEmbeddings
            model = os.getenv("GOOGLE_EMBEDDING_MODEL", "models/embedding-001")
            print(f"Using Gemini embeddings: {model}")
            self._embeddings = GoogleGenerativeAIEmbeddings(model=model, google_api_key=google_key)
            return self._embeddings
        else:
            import sys
            sys.exit("No embeddings provider available.")


class LLMManager:
    """Manager for LLM operations."""
    
    def __init__(self):
        """Initialize the LLM manager."""
        from dotenv import load_dotenv
        load_dotenv()
        
        self.ollama_model = os.getenv("OLLAMA_MODEL", "llama3.2")
        self.force_ollama = os.getenv("FORCE_OLLAMA", "true").lower() == "true"
        self._llm = None
    
    @lru_cache(maxsize=1)
    def get_llm(self):
        """
        Get LLM model based on available providers.
        
        Returns:
            LLM model instance
        """
        if self._llm is not None:
            return self._llm
        
        # Try Ollama first
        if OllamaManager.check_ollama():
            from langchain_ollama import ChatOllama
            if OllamaManager.pull_model(self.ollama_model):
                print(f"Using Ollama LLM: {self.ollama_model}")
                self._llm = ChatOllama(model=self.ollama_model, temperature=0)
                return self._llm
            elif self.force_ollama:
                raise ValueError(
                    f"Ollama model '{self.ollama_model}' failed to load. "
                    f"Please ensure Ollama is running: ollama serve"
                )
        elif self.force_ollama:
            raise ValueError(
                "Ollama is not available but FORCE_OLLAMA=true. "
                "Please install: pip install langchain-ollama"
            )
        
        # Ask for alternatives
        return self._ask_for_alternatives()
    
    def _ask_for_alternatives(self):
        """Ask user to choose an alternative provider."""
        openai_key = os.getenv("OPENAI_API_KEY")
        google_key = os.getenv("GOOGLE_API_KEY")
        
        print("\n" + "=" * 60)
        print("Ollama is not available. Available alternatives:")
        print("  1. OpenAI (requires OPENAI_API_KEY)")
        print("  2. Google Gemini (requires GOOGLE_API_KEY)")
        print("  3. Exit")
        print("=" * 60)
        
        choice = input("Choose an option (1-3): ").strip()
        
        if choice == "1" and openai_key:
            from langchain_openai import ChatOpenAI
            model = "gpt-4o-mini"
            print(f"Using OpenAI LLM: {model}")
            self._llm = ChatOpenAI(model=model, openai_api_key=openai_key, temperature=0)
            return self._llm
        elif choice == "2" and google_key:
            from langchain_google_genai import ChatGoogleGenerativeAI
            model = "gemini-1.5-flash"
            print(f"Using Gemini LLM: {model}")
            self._llm = ChatGoogleGenerativeAI(model=model, google_api_key=google_key, temperature=0)
            return self._llm
        else:
            import sys
            sys.exit("No LLM available.")


class VectorStoreManager:
    """Manager for vector store operations."""
    
    def __init__(self, embeddings_manager: EmbeddingsManager):
        """
        Initialize the vector store manager.
        
        Args:
            embeddings_manager: Instance of EmbeddingsManager
        """
        from dotenv import load_dotenv
        load_dotenv()
        
        self.embeddings_manager = embeddings_manager
        self.database_url = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/rag")
        self.collection_name = os.getenv("PG_VECTOR_COLLECTION_NAME", "pdf_documents")
        self._vector_store = None
    
    def get_vector_store(self) -> PGVector:
        """
        Get the vector store instance.
        
        Returns:
            PGVector instance
        """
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
        """Delete the current collection."""
        vs = self.get_vector_store()
        vs.delete_collection()
        self._vector_store = None


class SearchSystem:
    """Main search system that orchestrates all components."""
    
    # Prompt template for generating answers
    PROMPT_TEMPLATE = """
    CONTEXT:
    {context}

    RULES:
    - Answer only based on the CONTEXT.
    - If the information is not explicitly in the CONTEXT, answer:
      "I don't have the necessary information to answer your question."
    - Never invent or use external knowledge.
    - Never produce opinions or interpretations beyond what is written.
    - When answering about revenue, use the exact format: "The revenue was R$ <value> reais."

    EXAMPLES OF QUESTIONS OUTSIDE THE CONTEXT:
    Question: "What is the capital of France?"
    Answer: "I don't have the necessary information to answer your question."

    Question: "How many customers do we have in 2024?"
    Answer: "I don't have the necessary information to answer your question."

    Question: "Do you think this is good or bad?"
    Answer: "I don't have the necessary information to answer your question."

    USER QUESTION:
    {question}

    ANSWER THE "USER QUESTION"
    """
    
    def __init__(self):
        """Initialize the search system."""
        from dotenv import load_dotenv
        load_dotenv()
        
        self.embeddings_manager = EmbeddingsManager()
        self.llm_manager = LLMManager()
        self.vector_store_manager = VectorStoreManager(self.embeddings_manager)
        self.prompt = PromptTemplate(
            template=self.PROMPT_TEMPLATE,
            input_variables=["context", "question"]
        )
    
    def initialize(self):
        """Initialize the system by loading models."""
        print("Initializing system...")
        self.embeddings_manager.get_embeddings()
        self.llm_manager.get_llm()
    
    def search_similar(self, query: str, k: int = 10) -> List[Tuple[Document, float]]:
        """
        Search for similar documents.
        
        Args:
            query: The search query
            k: Number of results to return
            
        Returns:
            List of (document, score) tuples
        """
        vector_store = self.vector_store_manager.get_vector_store()
        return vector_store.similarity_search_with_score(query, k=k)
    
    def _build_context(self, results: List[Tuple[Document, float]]) -> str:
        """Build context string from search results."""
        contexts = [doc.page_content for doc, _ in results]
        return "\n\n---\n\n".join(contexts)
    
    def query(self, question: str, k: int = 10) -> str:
        """
        Process a question and return the LLM response.
        
        Args:
            question: The user's question
            k: Number of documents to retrieve
            
        Returns:
            The LLM's answer
        """
        if not question:
            return None
        
        # Search for similar documents
        results = self.search_similar(question, k=k)
        
        # Build context from results
        context = self._build_context(results)
        
        # Get LLM
        llm = self.llm_manager.get_llm()
        
        # Create chain and invoke
        chain = self.prompt | llm
        response = chain.invoke({"context": context, "question": question})
        
        return response.content if hasattr(response, 'content') else str(response).strip()


# Module-level instance for backward compatibility
_search_system = None


def get_search_system() -> SearchSystem:
    """Get or create the search system instance."""
    global _search_system
    if _search_system is None:
        _search_system = SearchSystem()
    return _search_system


# Backward compatibility functions
def get_embeddings():
    """Backward compatibility function for embeddings."""
    return get_search_system().embeddings_manager.get_embeddings()


def get_llm():
    """Backward compatibility function for LLM."""
    return get_search_system().llm_manager.get_llm()


def get_vector_store():
    """Backward compatibility function for vector store."""
    return get_search_system().vector_store_manager.get_vector_store()


def search_similar_documents(question: str, k: int = 10):
    """Backward compatibility function for searching documents."""
    return get_search_system().search_similar(question, k=k)


def search_prompt(question: str):
    """Backward compatibility function for searching and prompting."""
    return get_search_system().query(question, k=k)
