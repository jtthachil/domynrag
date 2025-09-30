#!/usr/bin/env python3
"""
LLM Integration Module - Azure OpenAI with Gemini Fallback
Handles structured extraction, QA responses, and evaluation using Azure OpenAI models
"""

import json
import time
from typing import Any, Dict, Optional
from openai import AzureOpenAI
import instructor
from instructor import Mode

# Keep Gemini as fallback
try:
    from google.genai import types
    from google import genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    print("Warning: Google Gemini libraries not available. Azure OpenAI will be primary.")

from config.settings import (
    AZURE_OPENAI_ENDPOINT, 
    AZURE_OPENAI_API_KEY, 
    AZURE_OPENAI_API_VERSION,
    AZURE_OPENAI_API_VERSION_O1,
    QA_MODEL, 
    EVAL_MODEL, 
    BULK_MODEL,
    GOOGLE_API_KEY, 
    GEMINI_MODEL_NAME
)

# Initialize Azure OpenAI clients
azure_client = None
azure_client_o1 = None
azure_instructor = None

if AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY:
    try:
        # Standard client for gpt-4o, gpt-4o-mini, embeddings
        azure_client = AzureOpenAI(
            api_key=AZURE_OPENAI_API_KEY,
            api_version=AZURE_OPENAI_API_VERSION,
            azure_endpoint=AZURE_OPENAI_ENDPOINT
        )
        azure_instructor = instructor.from_openai(azure_client, mode=Mode.TOOLS)
        print(f"✅ Azure OpenAI client initialized successfully (API version: {AZURE_OPENAI_API_VERSION})")
        
        # Separate client for o1 model with preview API version
        azure_client_o1 = AzureOpenAI(
            api_key=AZURE_OPENAI_API_KEY,
            api_version=AZURE_OPENAI_API_VERSION_O1,
            azure_endpoint=AZURE_OPENAI_ENDPOINT
        )
        print(f"✅ Azure OpenAI o1 client initialized successfully (API version: {AZURE_OPENAI_API_VERSION_O1})")
        print("ℹ️  Note: O1 model uses max_completion_tokens and doesn't support system messages or temperature")
        
    except Exception as e:
        print(f"❌ Failed to initialize Azure OpenAI clients: {e}")
        azure_client = None
        azure_client_o1 = None
        azure_instructor = None
else:
    print("Warning: Azure OpenAI configuration missing. Please check your settings.")

# Initialize Gemini as fallback
gemini_client = None
if GEMINI_AVAILABLE and GOOGLE_API_KEY:
    try:
        gemini_client = genai.Client(api_key=GOOGLE_API_KEY)
        print("✅ Gemini client initialized as fallback")
    except Exception as e:
        print(f"Warning: Gemini fallback initialization failed: {e}")
        gemini_client = None


def call_azure_openai(
    prompt: str, 
    model: str, 
    max_tokens: int = 1000, 
    temperature: float = 0.1,
    max_retries: int = 3
) -> str:
    """Call Azure OpenAI with retry logic, using appropriate client for model"""
    # Use o1-specific client for o1 model, standard client for others
    client = azure_client_o1 if model == EVAL_MODEL and azure_client_o1 else azure_client
    
    if not client:
        raise ValueError(f"Azure OpenAI client not available for model {model}")
    
    for attempt in range(max_retries):
        try:
            # O1 models use different parameters
            if model == EVAL_MODEL:  # O1 model
                response = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "user", "content": prompt}  # O1 doesn't use system messages
                    ],
                    max_completion_tokens=max_tokens,  # O1 uses max_completion_tokens
                    # O1 doesn't support temperature parameter
                )
            else:  # Standard models (gpt-4o, gpt-4o-mini)
                response = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": "You are a helpful AI assistant specialized in financial analysis."},
                        {"role": "user", "content": prompt}
                    ],
                    max_tokens=max_tokens,
                    temperature=temperature
                )
            return response.choices[0].message.content
            
        except Exception as e:
            print(f"Azure OpenAI call attempt {attempt + 1} failed: {e}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)  # Exponential backoff
            else:
                raise Exception(f"Failed to get response from Azure OpenAI after {max_retries} attempts")


def call_azure_openai_no_continuation(
    prompt: str, 
    model: str, 
    max_tokens: int = 800, 
    temperature: float = 0.1,
    max_retries: int = 3
) -> str:
    """Call Azure OpenAI without continuation logic (for structured responses like JSON)"""
    # Use o1-specific client for o1 model, standard client for others
    client = azure_client_o1 if model == EVAL_MODEL and azure_client_o1 else azure_client
    
    if not client:
        raise ValueError(f"Azure OpenAI client not available for model {model}")
    
    for attempt in range(max_retries):
        try:
            # O1 models use different parameters
            if model == EVAL_MODEL:  # O1 model
                response = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "user", "content": prompt}  # O1 doesn't use system messages
                    ],
                    max_completion_tokens=max_tokens,  # O1 uses max_completion_tokens
                    # O1 doesn't support temperature parameter
                )
            else:  # Standard models (gpt-4o, gpt-4o-mini)
                response = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": "You are a helpful AI assistant specialized in financial analysis. Respond with valid JSON only."},
                        {"role": "user", "content": prompt}
                    ],
                    max_tokens=max_tokens,
                    temperature=temperature
                )
            return response.choices[0].message.content
            
        except Exception as e:
            print(f"Azure OpenAI call attempt {attempt + 1} failed: {e}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                raise e
    
    raise Exception(f"Failed to get response from Azure OpenAI after {max_retries} attempts")


def call_azure_openai_structured(
    prompt: str, 
    response_model,
    model: str,
    max_tokens: int = 1000,
    temperature: float = 0.1,
    max_retries: int = 3
):
    """Call Azure OpenAI with structured output using instructor"""
    if not azure_instructor:
        raise ValueError("Azure OpenAI instructor not available")
    
    for attempt in range(max_retries):
        try:
            response = azure_instructor.chat.completions.create(
                model=model,
                response_model=response_model,
                messages=[
                    {"role": "system", "content": "You are an expert at extracting structured information from financial documents. Return accurate, well-formatted data."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=max_tokens,
                temperature=temperature
            )
            return response
            
        except Exception as e:
            print(f"Azure OpenAI structured call attempt {attempt + 1} failed: {e}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)  # Exponential backoff
    
    raise Exception(f"Failed to get structured response from Azure OpenAI after {max_retries} attempts")


def generate_response(system_prompt: str, response_model) -> Any:
    """
    Generate structured response using Azure OpenAI (gpt-4o-mini for bulk processing)
    Falls back to manual JSON parsing if instructor fails
    """
    try:
        # Try structured response with instructor first
        full_prompt = f"{system_prompt}\n\nIMPORTANT: Return the response in the exact format requested."
        return call_azure_openai_structured(
            full_prompt, 
            response_model, 
            BULK_MODEL,
            max_tokens=1500,
            temperature=0.1
        )
    
    except Exception as e:
        print(f"Structured extraction failed, trying manual JSON parsing: {e}")
        
        # Fallback: Get JSON response and parse manually
        try:
            json_prompt = f"""{system_prompt}

IMPORTANT: Return ONLY valid JSON in the exact format requested. No other text or explanation."""
            
            raw_response = call_azure_openai(
                json_prompt, 
                BULK_MODEL,
                max_tokens=1500,
                temperature=0.1
            )
            
            # Clean and parse JSON
            cleaned_response = raw_response.strip()
            if cleaned_response.startswith("```json"):
                cleaned_response = cleaned_response[7:]
            if cleaned_response.startswith("```"):
                cleaned_response = cleaned_response[3:]
            if cleaned_response.endswith("```"):
                cleaned_response = cleaned_response[:-3]
            
            json_data = json.loads(cleaned_response.strip())
            validated_response = response_model(**json_data)
            return validated_response
            
        except Exception as parse_error:
            print(f"Manual JSON parsing also failed: {parse_error}")
            print(f"Raw response: {raw_response if 'raw_response' in locals() else 'N/A'}")
            
            # Return empty response matching the model structure
            if hasattr(response_model, '__fields__'):
                return response_model()
            else:
                raise parse_error


def is_response_truncated(response: str) -> bool:
    """
    Detect if a response was truncated by checking for incomplete sentences or abrupt endings
    """
    if not response or len(response.strip()) < 50:
        return False
    
    # Check for common truncation indicators
    truncation_indicators = [
        # Incomplete sentences
        not response.strip().endswith(('.', '!', '?', ':', '"', '```', ')')),
        # Ends mid-word or mid-sentence
        response.strip().endswith((',', ';', 'and', 'or', 'but', 'the', 'a', 'an')),
        # Ends with incomplete formatting
        response.count('```') % 2 == 1,  # Unclosed code blocks
        response.count('**') % 2 == 1,   # Unclosed bold text
        # Ends with incomplete table or list
        response.strip().endswith('|') or response.strip().endswith('-'),
    ]
    
    return any(truncation_indicators)


def continue_response_if_truncated(initial_response: str, original_prompt: str, max_tokens: int, max_continuations: int = 2) -> str:
    """
    Check if response is truncated and automatically continue it
    """
    if not is_response_truncated(initial_response):
        return initial_response
    
    print("🔄 Response appears truncated, attempting continuation...")
    
    full_response = initial_response
    continuation_count = 0
    
    while is_response_truncated(full_response) and continuation_count < max_continuations:
        continuation_count += 1
        print(f"📝 Continuation attempt {continuation_count}/{max_continuations}")
        
        # Create continuation prompt
        continuation_prompt = f"""
{original_prompt}

Previous partial response:
{full_response}

The response above was cut off. Please continue from where it ended and complete the analysis. 
Do not repeat the previous content, just continue seamlessly from the last point.
"""
        
        try:
            continuation = call_azure_openai(
                continuation_prompt,
                QA_MODEL,
                max_tokens=max_tokens,
                temperature=0.1
            )
            
            # Merge responses
            if continuation and continuation.strip():
                # Clean up potential overlap
                continuation_clean = continuation.strip()
                if continuation_clean.lower().startswith(('continue', 'continuing', 'as mentioned')):
                    # Skip redundant continuation phrases
                    lines = continuation_clean.split('\n')
                    if len(lines) > 1:
                        continuation_clean = '\n'.join(lines[1:]).strip()
                
                full_response += "\n\n" + continuation_clean
                print(f"✅ Added {len(continuation_clean)} characters in continuation {continuation_count}")
            else:
                print("⚠️ Empty continuation received, stopping")
                break
                
        except Exception as e:
            print(f"❌ Continuation attempt {continuation_count} failed: {e}")
            break
    
    if continuation_count > 0:
        print(f"🎉 Successfully completed response with {continuation_count} continuation(s)")
    
    return full_response


def generate_qa_response(prompt: str, max_tokens: int = 4096) -> str:
    """
    Generate QA response using Azure OpenAI GPT-4o for high-quality conversational responses
    Falls back to Gemini if Azure fails. Includes automatic continuation for truncated responses.
    """
    try:
        initial_response = call_azure_openai(
            prompt, 
            QA_MODEL,
            max_tokens=max_tokens,
            temperature=0.1
        )
        
        # Check for truncation and continue if needed
        return continue_response_if_truncated(initial_response, prompt, max_tokens)
    
    except Exception as e:
        print(f"Azure OpenAI QA call failed: {e}")
        
        # Fallback to Gemini if available
        if gemini_client:
            try:
                print("Falling back to Gemini for QA...")
                response = gemini_client.models.generate_content(
            model=GEMINI_MODEL_NAME, 
                    contents=prompt,
                    config=types.GenerateContentConfig(temperature=0.1)
                )
                return response.text
            except Exception as gemini_error:
                print(f"Gemini fallback also failed: {gemini_error}")
        
        raise Exception(f"Both Azure OpenAI and Gemini failed for QA: {e}")


def generate_evaluation_response(prompt: str) -> str:
    """
    Generate evaluation response using Azure OpenAI o1 for superior reasoning
    Falls back to GPT-4o if o1 fails. No continuation logic for structured responses.
    """
    try:
        return call_azure_openai(
            prompt, 
            EVAL_MODEL,
            max_tokens=800,  # Shorter for structured JSON responses
            temperature=0.1
        )
    
    except Exception as e:
        print(f"Azure OpenAI evaluation with {EVAL_MODEL} failed: {e}")
        
        # Fallback to GPT-4o for evaluation (no continuation)
        try:
            print(f"Falling back to {QA_MODEL} for evaluation...")
            return call_azure_openai_no_continuation(
                prompt, 
                QA_MODEL,
                max_tokens=800,  # Shorter for JSON responses
                temperature=0.1
            )
        except Exception as fallback_error:
            print(f"Evaluation fallback also failed: {fallback_error}")
            raise Exception(f"Both {EVAL_MODEL} and {QA_MODEL} failed for evaluation: {e}")


def generate_simple_response(prompt: str) -> str:
    """
    Generate simple string response using Azure OpenAI (for non-structured outputs)
    Uses bulk processing model for cost efficiency
    """
    try:
        return call_azure_openai(
            prompt, 
            BULK_MODEL,
            max_tokens=500,
            temperature=0.2
        )
    
    except Exception as e:
        print(f"Azure OpenAI simple response failed: {e}")
        raise Exception(f"Failed to generate simple response: {e}")


def get_available_models() -> Dict[str, str]:
    """Get the currently configured models"""
    return {
        "qa_model": QA_MODEL,
        "eval_model": EVAL_MODEL, 
        "bulk_model": BULK_MODEL,
        "azure_available": azure_client is not None,
        "gemini_available": gemini_client is not None
    }


def test_connection() -> Dict[str, bool]:
    """Test connections to all configured services"""
    results = {}
    
    # Test Azure OpenAI
    try:
        test_response = call_azure_openai("Say 'Hello' in one word.", BULK_MODEL, max_tokens=10)
        results["azure_openai"] = "Hello" in test_response or "hello" in test_response.lower()
    except Exception as e:
        print(f"Azure OpenAI test failed: {e}")
        results["azure_openai"] = False
    
    # Test Gemini fallback
    if gemini_client:
        try:
            response = gemini_client.models.generate_content(
                model=GEMINI_MODEL_NAME,
                contents="Say 'Hello' in one word.",
                config=types.GenerateContentConfig(temperature=0.1)
            )
            results["gemini_fallback"] = "Hello" in response.text or "hello" in response.text.lower()
        except Exception as e:
            print(f"Gemini test failed: {e}")
            results["gemini_fallback"] = False
    else:
        results["gemini_fallback"] = False
    
    return results


# Example usage:
# structured_response = generate_response(system_prompt, response_model)  # Uses gpt-4o-mini for bulk processing
# qa_answer = generate_qa_response(prompt)  # Uses gpt-4o for high-quality QA
# eval_result = generate_evaluation_response(prompt)  # Uses o1 for evaluation
# simple_response = generate_simple_response(prompt)  # Uses gpt-4o-mini for simple tasks