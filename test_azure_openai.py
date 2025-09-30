#!/usr/bin/env python3
"""
Test script to verify Azure OpenAI connectivity and model functionality
"""

import os
from openai import AzureOpenAI
import json
from datetime import datetime

# Azure OpenAI Configuration - Use environment variables for security
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT", "https://josephtest.openai.azure.com/")
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-01")

# Your current deployments
MODELS_TO_TEST = {
    "gpt-4": "gpt-4",                                    # Chat completion
    "gpt-4o": "gpt-4o",                                  # Chat completion  
    "text-embedding-3-small": "text-embedding-3-small"  # Embeddings
}

def test_azure_openai_connection():
    """Test basic connection to Azure OpenAI"""
    print("🔗 Testing Azure OpenAI Connection...")
    print(f"Endpoint: {AZURE_OPENAI_ENDPOINT}")
    print(f"API Version: {AZURE_OPENAI_API_VERSION}")
    print("-" * 60)
    
    try:
        client = AzureOpenAI(
            api_key=AZURE_OPENAI_API_KEY,
            api_version=AZURE_OPENAI_API_VERSION,
            azure_endpoint=AZURE_OPENAI_ENDPOINT
        )
        print("✅ Azure OpenAI client initialized successfully")
        return client
    except Exception as e:
        print(f"❌ Failed to initialize Azure OpenAI client: {e}")
        return None

def test_chat_completion(client, model_name, deployment_name):
    """Test chat completion with a model"""
    print(f"\n💬 Testing Chat Completion: {model_name}")
    print(f"Deployment: {deployment_name}")
    
    try:
        # Simple test prompt
        response = client.chat.completions.create(
            model=deployment_name,
            messages=[
                {"role": "system", "content": "You are a helpful financial analyst AI."},
                {"role": "user", "content": "What is Apple's main business? Keep it brief."}
            ],
            max_tokens=100,
            temperature=0.3
        )
        
        answer = response.choices[0].message.content
        usage = response.usage
        
        print(f"✅ {model_name} Response:")
        print(f"   Answer: {answer}")
        print(f"   Tokens Used: {usage.total_tokens} (Prompt: {usage.prompt_tokens}, Completion: {usage.completion_tokens})")
        return True
        
    except Exception as e:
        print(f"❌ {model_name} Failed: {e}")
        return False

def test_embeddings(client, model_name, deployment_name):
    """Test embeddings with a model"""
    print(f"\n🔢 Testing Embeddings: {model_name}")
    print(f"Deployment: {deployment_name}")
    
    try:
        # Simple embedding test
        response = client.embeddings.create(
            model=deployment_name,
            input="Apple reported strong quarterly revenue growth"
        )
        
        embedding = response.data[0].embedding
        usage = response.usage
        
        print(f"✅ {model_name} Embedding:")
        print(f"   Dimensions: {len(embedding)}")
        print(f"   First 5 values: {embedding[:5]}")
        print(f"   Tokens Used: {usage.total_tokens}")
        return True
        
    except Exception as e:
        print(f"❌ {model_name} Failed: {e}")
        return False

def test_structured_output(client, deployment_name):
    """Test structured JSON output capability"""
    print(f"\n🏗️ Testing Structured Output: {deployment_name}")
    
    try:
        response = client.chat.completions.create(
            model=deployment_name,
            messages=[
                {"role": "system", "content": "You are a financial data extractor. Return only valid JSON."},
                {"role": "user", "content": """Extract key financial information from this text as JSON:
                'Apple reported Q4 2023 revenue of $89.5 billion, up 1% year-over-year.'
                
                Return format: {"company": "", "quarter": "", "year": "", "revenue": "", "growth": ""}"""}
            ],
            max_tokens=150,
            temperature=0.1
        )
        
        answer = response.choices[0].message.content
        
        # Try to parse as JSON
        try:
            parsed_json = json.loads(answer)
            print(f"✅ Structured Output Success:")
            print(f"   JSON: {json.dumps(parsed_json, indent=2)}")
            return True
        except json.JSONDecodeError:
            print(f"⚠️ Response not valid JSON, but model responded:")
            print(f"   Raw: {answer}")
            return False
            
    except Exception as e:
        print(f"❌ Structured output test failed: {e}")
        return False

def test_conversational_context(client, deployment_name):
    """Test multi-turn conversation capability"""
    print(f"\n💭 Testing Conversational Context: {deployment_name}")
    
    try:
        # Multi-turn conversation
        messages = [
            {"role": "system", "content": "You are a helpful financial analyst. Keep responses brief."},
            {"role": "user", "content": "What was Apple's revenue in 2020?"},
        ]
        
        # First response
        response1 = client.chat.completions.create(
            model=deployment_name,
            messages=messages,
            max_tokens=80,
            temperature=0.3
        )
        
        first_answer = response1.choices[0].message.content
        messages.append({"role": "assistant", "content": first_answer})
        
        # Follow-up question
        messages.append({"role": "user", "content": "How did that compare to 2019?"})
        
        response2 = client.chat.completions.create(
            model=deployment_name,
            messages=messages,
            max_tokens=80,
            temperature=0.3
        )
        
        second_answer = response2.choices[0].message.content
        
        print(f"✅ Conversational Context Success:")
        print(f"   Q1: What was Apple's revenue in 2020?")
        print(f"   A1: {first_answer}")
        print(f"   Q2: How did that compare to 2019?")
        print(f"   A2: {second_answer}")
        return True
        
    except Exception as e:
        print(f"❌ Conversational context test failed: {e}")
        return False

def main():
    """Run all tests"""
    print("🧪 Azure OpenAI Model Testing")
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    
    # Initialize client
    client = test_azure_openai_connection()
    if not client:
        return
    
    results = {}
    
    # Test each model
    for model_name, deployment_name in MODELS_TO_TEST.items():
        print(f"\n{'='*60}")
        print(f"🎯 TESTING: {model_name.upper()}")
        print(f"{'='*60}")
        
        if "embedding" in model_name.lower():
            # Test embeddings
            success = test_embeddings(client, model_name, deployment_name)
            results[model_name] = {"embeddings": success}
        else:
            # Test chat models
            basic_success = test_chat_completion(client, model_name, deployment_name)
            structured_success = test_structured_output(client, deployment_name)
            conversational_success = test_conversational_context(client, deployment_name)
            
            results[model_name] = {
                "basic_chat": basic_success,
                "structured_output": structured_success,
                "conversational": conversational_success
            }
    
    # Summary
    print(f"\n{'='*60}")
    print("📊 TESTING SUMMARY")
    print(f"{'='*60}")
    
    all_passed = True
    for model_name, tests in results.items():
        print(f"\n{model_name}:")
        for test_name, passed in tests.items():
            status = "✅ PASS" if passed else "❌ FAIL"
            print(f"  {test_name}: {status}")
            if not passed:
                all_passed = False
    
    print(f"\n{'='*60}")
    if all_passed:
        print("🎉 ALL TESTS PASSED! Azure OpenAI is working correctly.")
        print("\n🚀 Ready to proceed with:")
        print("   - GPT-4o for conversational QA")
        print("   - Request o1, gpt-4o-mini, text-embedding-3-large deployments")
    else:
        print("⚠️  Some tests failed. Check the errors above.")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
