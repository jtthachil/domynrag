#!/usr/bin/env python3
"""
Embedding Module - Azure OpenAI with SentenceTransformers Fallback
Maintains backward compatibility while upgrading to Azure OpenAI embeddings
"""

from typing import List, Optional
import numpy as np

# Import the new unified embedding generator
from models.embeddings import get_embedding_generator, EmbeddingGenerator

# Initialize the embedding generator
try:
    embedding_generator = get_embedding_generator()
    print("✅ Embedding system initialized successfully")
    print(f"Primary provider: {embedding_generator.get_model_info()['primary_provider']}")
except Exception as e:
    print(f"❌ Failed to initialize embedding system: {e}")
    raise


def get_embedding(text: str, task_type: str = "SEMANTIC_SIMILARITY") -> Optional[List[float]]:
    """
    Get embedding for a text using Azure OpenAI or SentenceTransformer fallback.
    Maintains backward compatibility with the original function signature.
    
    Args:
        text: Text to embed
        task_type: Type of embedding task (maintained for compatibility, not used)
        
    Returns:
        List of floats representing the embedding, or None if failed
    """
    try:
        text = str(text).strip()
        if not text:
            print("Warning: Empty text provided for embedding")
            return None
        
        # Get embedding using the unified generator
        embedding = embedding_generator.get_embeddings(text)
        return embedding.tolist()
        
    except Exception as e:
        print(f"Error getting embedding: {str(e)}")
        return None


def get_embeddings_batch(texts: List[str], task_type: str = "SEMANTIC_SIMILARITY") -> List[List[float]]:
    """
    Get embeddings for a batch of texts using Azure OpenAI or SentenceTransformer fallback.
    Maintains backward compatibility with the original function signature.
    
    Args:
        texts: List of texts to embed
        task_type: Type of embedding task (maintained for compatibility, not used)
        
    Returns:
        List of embedding vectors
    """
    try:
        texts = [str(text).strip() for text in texts]
        valid_texts = [text for text in texts if text]
        
        if not valid_texts:
            print("Warning: No valid texts provided for embedding")
            return []
        
        # Get embeddings using the unified generator
        embeddings = embedding_generator.get_embeddings(valid_texts)
        return embeddings.tolist()
        
    except Exception as e:
        print(f"Error getting batch embeddings: {str(e)}")
        # Return zero embeddings as fallback
        embedding_dim = embedding_generator.get_embedding_dimension()
        return [[0.0] * embedding_dim for _ in texts]


def compute_similarity(embedding1: List[float], embedding2: List[float]) -> float:
    """
    Compute cosine similarity between two embeddings.
    Maintains backward compatibility with the original function signature.
    
    Args:
        embedding1: First embedding vector
        embedding2: Second embedding vector
        
    Returns:
        Cosine similarity score between -1 and 1
    """
    try:
        # Convert to numpy arrays
        a = np.array(embedding1)
        b = np.array(embedding2)
        
        # Use the embedding generator's similarity function
        return embedding_generator.compute_similarity(a, b)
        
    except Exception as e:
        print(f"Error computing similarity: {str(e)}")
        return 0.0


def get_embedding_info() -> dict:
    """
    Get information about the current embedding setup.
    New function to help with debugging and monitoring.
    
    Returns:
        Dictionary with embedding model information
    """
    try:
        return embedding_generator.get_model_info()
    except Exception as e:
        return {"error": str(e)}


def test_embeddings() -> dict:
    """
    Test the embedding functionality.
    New function to help with system verification.
    
    Returns:
        Dictionary with test results
    """
    try:
        # Test single embedding
        single_result = get_embedding("Apple reported strong quarterly revenue.")
        
        # Test batch embeddings
        batch_texts = [
            "Apple reported strong quarterly revenue.",
            "Microsoft's cloud business grew significantly.", 
            "Google's advertising revenue declined."
        ]
        batch_result = get_embeddings_batch(batch_texts)
        
        # Test similarity
        if batch_result and len(batch_result) >= 2:
            similarity = compute_similarity(batch_result[0], batch_result[1])
        else:
            similarity = None
        
        return {
            "success": True,
            "single_embedding_length": len(single_result) if single_result else 0,
            "batch_embeddings_count": len(batch_result),
            "similarity_example": similarity,
            "model_info": get_embedding_info()
        }
        
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "model_info": get_embedding_info()
        }


# Backward compatibility: expose the sentence_model-like interface
class BackwardCompatibilityModel:
    """Provides backward compatibility for code that expects a sentence_model object"""
    
    def encode(self, texts, convert_to_tensor=False, device=None, batch_size=32):
        """Encode texts to embeddings with SentenceTransformer-like interface"""
        if isinstance(texts, str):
            embeddings = embedding_generator.get_embeddings(texts)
            return np.array([embeddings])
        else:
            embeddings = embedding_generator.get_embeddings(texts)
            return embeddings
    
    def get_sentence_embedding_dimension(self):
        """Get embedding dimension with SentenceTransformer-like interface"""
        return embedding_generator.get_embedding_dimension()


# Create backward compatibility instance
sentence_model = BackwardCompatibilityModel()

# Print initialization summary
print(f"📊 Embedding system ready:")
print(f"   - Provider: {embedding_generator.get_model_info()['primary_provider']}")
print(f"   - Model: {embedding_generator.get_model_info().get('azure_model') or embedding_generator.get_model_info().get('sentence_model')}")
print(f"   - Dimensions: {embedding_generator.get_embedding_dimension()}")
print(f"   - Fallback available: {embedding_generator.get_model_info()['sentence_available']}")

# Example usage (maintains backward compatibility):
# embedding = get_embedding("some text")
# embeddings = get_embeddings_batch(["text1", "text2"])
# similarity = compute_similarity(embedding1, embedding2)
#
# # Or use the sentence_model interface:
# embeddings = sentence_model.encode(["text1", "text2"])
# dimension = sentence_model.get_sentence_embedding_dimension()