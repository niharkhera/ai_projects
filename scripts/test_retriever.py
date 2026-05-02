
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import sys
import os
import pandas as pd

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.retriever import Retriever

def main():
    print("--- Testing Local Embeddings and FAISS ---")
    
    # Use the HuggingFace model we specified in Patch 2
    embed_model_name = "all-MiniLM-L6-v2"
    test_db_dir = os.path.join(os.path.dirname(__file__), "test_db")
    
    # Create a tiny dummy dataframe
    df = pd.DataFrame({
        'Employee_Name': ['Alice', 'Bob', 'Charlie'],
        'Department': ['Sales', 'Engineering', 'Sales'],
        'Salary': [70000, 90000, 72000]
    })
    
    try:
        # Initialize Retriever in 'embed' mode (dense retrieval)
        retriever = Retriever(
            agent_type='TableRAG', 
            mode='embed', 
            embed_model_name=embed_model_name, 
            top_k=2, 
            db_dir=test_db_dir, 
            verbose=True
        )
        print(f"✅ Retriever initialized with {embed_model_name}.")
    except Exception as e:
        print(f"❌ Failed to initialize retriever: {e}")
        return

    try:
        print("\nBuilding vector index for dummy dataframe...")
        # This will trigger get_docs -> build_schema_corpus -> FAISS indexing
        retriever.init_retriever(table_id="dummy_test_001", df=df)
        print("✅ FAISS index built successfully.")
        
        # Test retrieval
        query = "Which column contains information about where people work?"
        print(f"\nQuerying schema for: '{query}'")
        
        # We search the schema index
        results = retriever.retrieve_schema(query)
        
        print("\n✅ Retrieved Schema Metadata:")
        for res in results:
            print(f" - {res}")
            
    except Exception as e:
        print(f"❌ Failed during retrieval or DB creation: {e}")

if __name__ == "__main__":
    main()