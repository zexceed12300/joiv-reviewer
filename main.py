import os
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Initialize OpenAI client
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def test_chat_completion():
    """Test basic chat completion"""
    try:
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Hello! Can you help me test the OpenAI API?"}
            ],
            max_tokens=100
        )
        
        print("✓ Chat Completion Test Success!")
        print(f"Response: {response.choices[0].message.content}")
        print(f"Model used: {response.model}")
        print(f"Tokens used: {response.usage.total_tokens}")
        return True
    except Exception as e:
        print(f"✗ Chat Completion Test Failed: {e}")
        return False

def test_streaming():
    """Test streaming response"""
    try:
        print("\n✓ Streaming Test:")
        stream = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "user", "content": "Count from 1 to 5 slowly."}
            ],
            stream=True
        )
        
        for chunk in stream:
            if chunk.choices[0].delta.content:
                print(chunk.choices[0].delta.content, end="", flush=True)
        print("\n✓ Streaming Test Success!")
        return True
    except Exception as e:
        print(f"\n✗ Streaming Test Failed: {e}")
        return False

def test_embeddings():
    """Test embeddings generation"""
    try:
        response = client.embeddings.create(
            model="text-embedding-ada-002",
            input="This is a test sentence for embedding."
        )
        
        print("\n✓ Embeddings Test Success!")
        print(f"Embedding dimension: {len(response.data[0].embedding)}")
        print(f"First 5 values: {response.data[0].embedding[:5]}")
        return True
    except Exception as e:
        print(f"\n✗ Embeddings Test Failed: {e}")
        return False

def main():
    print("=== OpenAI API Testing ===\n")
    
    # Check if API key is set
    if not os.getenv("OPENAI_API_KEY"):
        print("⚠️  Warning: OPENAI_API_KEY not found!")
        print("Please create a .env file with: OPENAI_API_KEY=your-api-key")
        return
    
    # Run tests
    results = []
    results.append(("Chat Completion", test_chat_completion()))
    results.append(("Streaming", test_streaming()))
    results.append(("Embeddings", test_embeddings()))
    
    # Summary
    print("\n=== Test Summary ===")
    passed = sum(1 for _, result in results if result)
    print(f"Passed: {passed}/{len(results)}")
    for test_name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status}: {test_name}")

if __name__ == "__main__":
    main()
