import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import sys
import os

# Add the parent directory to the Python path so we can import the 'agent' module
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.model import Model

def main():
    print("--- Testing Local LLM Integration ---")
    
    # Change this to 'ollama/mistral' if you pulled mistral instead
    model_name = "ollama/llama3.1"
    
    try:
        model = Model(model_name)
        print(f"✅ Model '{model_name}' initialized successfully.")
    except Exception as e:
        print(f"❌ Failed to initialize model: {e}")
        return

    prompt = "Respond with exactly two words: 'Systems online'."
    print(f"\nSending prompt: '{prompt}'")
    
    try:
        tokens = model.get_token_count(prompt)
        print(f"Token count for prompt: {tokens}")
        
        response = model.query(prompt)
        print(f"Response received:\n{response.strip()}")
        print("\n✅ LLM test passed!")
    except Exception as e:
        print(f"❌ Failed to query model: {e}")

if __name__ == "__main__":
    main()