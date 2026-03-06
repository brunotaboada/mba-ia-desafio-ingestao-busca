"""CLI Chat application using the Search system."""

import sys
import subprocess
import os
from search import get_search_system
from search import detect_language


# Interface messages for different languages
MESSAGES = {
    'en': {
        'title': 'RAG Chat - Ask questions about the PDF document',
        'prompt': 'QUESTION: ',
        'exit_prompt': "Type your questions below. Type 'exit', 'quit', or 'q' to exit.",
        'goodbye': 'Goodbye!',
        'no_answer': "I don't have the necessary information to answer your question.",
        'answer_prefix': 'ANSWER: ',
        'error': 'Error processing your question: ',
        'error_hint': 'Please ensure the database is running and the PDF has been ingested.',
        'error_command': 'Run: python src/ingest.py',
    },
    'pt': {
        'title': 'RAG Chat - Faça perguntas sobre o documento PDF',
        'prompt': 'PERGUNTA: ',
        'exit_prompt': "Digite suas perguntas abaixo. Digite 'exit', 'quit' ou 'q' para sair.",
        'goodbye': 'Até logo!',
        'no_answer': "Não tenho informações necessárias para responder sua pergunta.",
        'answer_prefix': 'RESPOSTA: ',
        'error': 'Erro ao processar sua pergunta: ',
        'error_hint': 'Certifique-se de que o banco de dados está em execução e o PDF foi ingerido.',
        'error_command': 'Execute: python src/ingest.py',
    }
}


def check_docker_services():
    """
    Check if PostgreSQL service is available.
    Attempts to start docker-compose if not running.
    
    Returns:
        True if services are available, False otherwise
    """
    import socket
    
    # Check if PostgreSQL is accepting connections on port 5432
    def is_postgres_running():
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(2)
            result = sock.connect_ex(('localhost', 5432))
            sock.close()
            return result == 0
        except Exception:
            return False
    
    # Check if PostgreSQL is already running
    if is_postgres_running():
        return True
    
    # PostgreSQL is not running, try to start docker-compose
    print("PostgreSQL is not running. Attempting to start services...")
    print("Run: docker-compose up -d")
    
    try:
        # Get the directory of the script
        script_dir = os.path.dirname(os.path.abspath(__file__))
        compose_dir = os.path.dirname(script_dir)
        
        result = subprocess.run(
            ['docker-compose', 'up', '-d'],
            cwd=compose_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=120
        )
        
        if result.returncode == 0:
            print("Services started successfully. Waiting for PostgreSQL to be ready...")
            import time
            # Wait up to 30 seconds for PostgreSQL to be ready
            for _ in range(30):
                time.sleep(1)
                if is_postgres_running():
                    print("PostgreSQL is now ready!")
                    return True
            
            print("WARNING: Services started but PostgreSQL is not responding yet.")
            print("Please wait a few seconds and try again.")
            return False
        else:
            error_msg = result.stderr.decode('utf-8', errors='ignore') if result.stderr else "Unknown error"
            print(f"ERROR: Failed to start services: {error_msg}")
            print("Please run 'docker-compose up -d' manually.")
            return False
            
    except FileNotFoundError:
        print("ERROR: docker-compose command not found.")
        print("Please install docker-compose or run 'docker-compose up -d' manually.")
        return False
    except subprocess.TimeoutExpired:
        print("ERROR: docker-compose command timed out.")
        print("Please run 'docker-compose up -d' manually.")
        return False
    except Exception as e:
        print(f"ERROR: Failed to start services: {str(e)}")
        print("Please run 'docker-compose up -d' manually.")
        return False


def get_interface_language():
    """
    Determine the interface language based on user input.
    
    Returns:
        'pt' for Portuguese, 'en' for English
    """
    print("=" * 60)
    print("  Choose your language / Escolha seu idioma:")
    print("  1. English")
    print("  2. Português")
    print("=" * 60)
    
    while True:
        try:
            choice = input("Choice/Escolha (1-2): ").strip()
            if choice == '1':
                return 'en'
            elif choice == '2':
                return 'pt'
            else:
                print("Invalid choice. Please enter 1 or 2.")
                print("Escolha inválida. Por favor, digite 1 ou 2.")
        except KeyboardInterrupt:
            print("\nOperation cancelled.")
            sys.exit(0)
        except EOFError:
            print("\n\nInput closed. Exiting.")
            sys.exit(0)


def main():
    """
    Main function to run the interactive CLI chat.
    """
    # Check if Docker/PostgreSQL services are running
    if not check_docker_services():
        print("\nCannot start chat without database services.")
        sys.exit(1)
    
    # Get interface language
    lang = get_interface_language()
    msgs = MESSAGES[lang]
    
    print("=" * 60)
    print(f"  {msgs['title']}")
    print("=" * 60)
    
    # Initialize the search system
    search = get_search_system()
    search.initialize()
    
    print(f"\n{msgs['exit_prompt']}")
    print("-" * 60)
    
    while True:
        try:
            # Get user input
            print(msgs['prompt'], end="", flush=True)
            user_input = sys.stdin.readline()
            
            if not user_input:
                break
                
            user_input = user_input.strip()
            
            # Check for exit commands
            if user_input.lower() in ['exit', 'quit', 'q']:
                print(f"\n{msgs['goodbye']}")
                break
            
            # Skip empty inputs
            if not user_input:
                continue
            
            # Get answer from the search function
            try:
                answer = search.query(user_input, k=15)
                
                if answer:
                    print(f"{msgs['answer_prefix']}{answer}")
                else:
                    print(f"{msgs['answer_prefix']}{msgs['no_answer']}")
                    
            except Exception as e:
                print(f"\n{msgs['error']}{str(e)}")
                print(msgs['error_hint'])
                print(msgs['error_command'])
                
        except KeyboardInterrupt:
            print(f"\n\n{msgs['goodbye']}")
            break
        except EOFError:
            print(f"\n\n{msgs['goodbye']}")
            break


if __name__ == "__main__":
    main()
