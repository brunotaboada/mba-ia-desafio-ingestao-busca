"""CLI Chat application using the Search system."""

import sys
from search import get_search_system


def main():
    """
    Main function to run the interactive CLI chat.
    """
    print("=" * 60)
    print("  RAG Chat - Ask questions about the PDF document")
    print("=" * 60)
    
    # Initialize the search system
    search = get_search_system()
    search.initialize()
    
    print("\nType your questions below. Type 'exit', 'quit', or 'q' to exit.")
    print("-" * 60)
    
    while True:
        try:
            # Get user input
            print("QUESTION: ", end="", flush=True)
            user_input = sys.stdin.readline()
            
            if not user_input:
                break
                
            user_input = user_input.strip()
            
            # Check for exit commands
            if user_input.lower() in ['exit', 'quit', 'q']:
                print("\nGoodbye!")
                break
            
            # Skip empty inputs
            if not user_input:
                continue
            
            # Get answer from the search function
            try:
                answer = search.query(user_input, k=15)
                
                if answer:
                    print(f"ANSWER: {answer}")
                else:
                    print("ANSWER: I don't have the necessary information to answer your question.")
                    
            except Exception as e:
                print(f"\nError processing your question: {str(e)}")
                print("Please ensure the database is running and the PDF has been ingested.")
                print("Run: python src/ingest.py")
                
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except EOFError:
            print("\n\nGoodbye!")
            break


if __name__ == "__main__":
    main()
