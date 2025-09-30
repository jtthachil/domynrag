#!/usr/bin/env python3
"""
Embeddings Module - Azure OpenAI with SentenceTransformers Fallback
Handles text embedding generation for semantic similarity and FAISS indexing
"""

import numpy as np
import time
from typing import List, Union, Optional
from openai import AzureOpenAI

# Fallback to SentenceTransformers
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    print("Warning: SentenceTransformers not available. Azure OpenAI will be primary for embeddings.")

from config.settings import (
    AZURE_OPENAI_ENDPOINT, 
    AZURE_OPENAI_API_KEY, 
    AZURE_OPENAI_API_VERSION,
    EMBEDDING_MODEL
)

# Initialize Azure OpenAI client
azure_client = None

if AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY:
    try:
        azure_client = AzureOpenAI(
            api_key=AZURE_OPENAI_API_KEY,
            api_version=AZURE_OPENAI_API_VERSION,
            azure_endpoint=AZURE_OPENAI_ENDPOINT
        )
        print(f"✅ Azure OpenAI embeddings client initialized with model: {EMBEDDING_MODEL} (1536 dimensions)")
    except Exception as e:
        print(f"❌ Failed to initialize Azure OpenAI embeddings client: {e}")
        azure_client = None
else:
    print("Warning: Azure OpenAI configuration missing for embeddings.")

# Initialize SentenceTransformers fallback
sentence_model = None
if SENTENCE_TRANSFORMERS_AVAILABLE:
    try:
        sentence_model = SentenceTransformer('BAAI/bge-small-en-v1.5')
        print("✅ SentenceTransformers fallback initialized (BGE-small)")
    except Exception as e:
        print(f"Warning: SentenceTransformers fallback initialization failed: {e}")
        sentence_model = None


class EmbeddingGenerator:
    """Unified embedding generator with Azure OpenAI primary and SentenceTransformers fallback"""
    
    def __init__(self):
        self.azure_available = azure_client is not None
        self.sentence_available = sentence_model is not None
        
        if not self.azure_available and not self.sentence_available:
            raise ValueError("No embedding models available. Please configure Azure OpenAI or install SentenceTransformers.")
    
    def get_embeddings(
        self, 
        texts: Union[str, List[str]], 
        max_retries: int = 3,
        batch_size: int = 100
    ) -> np.ndarray:
        """
        Generate embeddings for text(s) using Azure OpenAI or fallback to SentenceTransformers
        
        Args:
            texts: Single text string or list of texts
            max_retries: Number of retry attempts for Azure OpenAI
            batch_size: Batch size for processing multiple texts
            
        Returns:
            numpy array of embeddings
        """
        # Convert single string to list
        if isinstance(texts, str):
            texts = [texts]
            single_text = True
        else:
            single_text = False
        
        # Try Azure OpenAI first
        if self.azure_available:
            try:
                embeddings = self._get_azure_embeddings(texts, max_retries, batch_size)
                return embeddings[0] if single_text else embeddings
            except Exception as e:
                print(f"Azure OpenAI embeddings failed: {e}")
                if not self.sentence_available:
                    raise e
                print("Falling back to SentenceTransformers...")
        
        # Fallback to SentenceTransformers
        if self.sentence_available:
            try:
                embeddings = self._get_sentence_embeddings(texts)
                return embeddings[0] if single_text else embeddings
            except Exception as e:
                print(f"SentenceTransformers embeddings also failed: {e}")
                raise e
        
        raise ValueError("All embedding methods failed")
    
    def _get_azure_embeddings(
        self, 
        texts: List[str], 
        max_retries: int,
        batch_size: int
    ) -> np.ndarray:
        """Get embeddings from Azure OpenAI"""
        all_embeddings = []
        
        # Process in batches to handle rate limits
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            
            for attempt in range(max_retries):
                try:
                    response = azure_client.embeddings.create(
                        model=EMBEDDING_MODEL,
                        input=batch_texts
                    )
                    
                    batch_embeddings = [data.embedding for data in response.data]
                    all_embeddings.extend(batch_embeddings)
                    break
                    
                except Exception as e:
                    print(f"Azure embeddings batch {i//batch_size + 1} attempt {attempt + 1} failed: {e}")
                    if attempt < max_retries - 1:
                        time.sleep(2 ** attempt)  # Exponential backoff
                    else:
                        raise e
        
        return np.array(all_embeddings)
    
    def _get_sentence_embeddings(self, texts: List[str]) -> np.ndarray:
        """Get embeddings from SentenceTransformers"""
        return sentence_model.encode(texts, convert_to_numpy=True)
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings"""
        if self.azure_available:
            # text-embedding-3-large has 3072 dimensions
            # text-embedding-3-small has 1536 dimensions
            if "large" in EMBEDDING_MODEL.lower():
                return 3072
            elif "small" in EMBEDDING_MODEL.lower():
                return 1536
            else:
                return 1536  # default to small
        elif self.sentence_available:
            return sentence_model.get_sentence_embedding_dimension()
        else:
            raise ValueError("No embedding models available")
    
    def compute_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """Compute cosine similarity between two embeddings"""
        # Normalize embeddings
        norm1 = np.linalg.norm(embedding1)
        norm2 = np.linalg.norm(embedding2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        # Compute cosine similarity
        similarity = np.dot(embedding1, embedding2) / (norm1 * norm2)
        return float(similarity)
    
    def get_model_info(self) -> dict:
        """Get information about the current embedding models"""
        return {
            "azure_model": EMBEDDING_MODEL if self.azure_available else None,
            "azure_available": self.azure_available,
            "sentence_model": "BAAI/bge-small-en-v1.5" if self.sentence_available else None,
            "sentence_available": self.sentence_available,
            "embedding_dimension": self.get_embedding_dimension(),
            "primary_provider": "Azure OpenAI" if self.azure_available else "SentenceTransformers"
        }


# Global embedding generator instance
_embedding_generator = None

def get_embedding_generator() -> EmbeddingGenerator:
    """Get the global embedding generator instance"""
    global _embedding_generator
    if _embedding_generator is None:
        _embedding_generator = EmbeddingGenerator()
    return _embedding_generator


def get_embeddings(texts: Union[str, List[str]]) -> np.ndarray:
    """Convenience function to get embeddings"""
    generator = get_embedding_generator()
    return generator.get_embeddings(texts)


def compute_similarity(text1: str, text2: str) -> float:
    """Convenience function to compute similarity between two texts"""
    generator = get_embedding_generator()
    embeddings = generator.get_embeddings([text1, text2])
    return generator.compute_similarity(embeddings[0], embeddings[1])


def test_embeddings() -> dict:
    """Test embedding functionality"""
    generator = get_embedding_generator()
    
    try:
        # Test single embedding
        single_embedding = generator.get_embeddings("Apple reported strong quarterly revenue.")
        
        # Test batch embeddings
        batch_texts = [
            "Apple reported strong quarterly revenue.",
            "Microsoft's cloud business grew significantly.",
            "Google's advertising revenue declined."
        ]
        batch_embeddings = generator.get_embeddings(batch_texts)
        
        # Test similarity
        similarity = generator.compute_similarity(batch_embeddings[0], batch_embeddings[1])
        
        return {
            "success": True,
            "single_embedding_shape": single_embedding.shape,
            "batch_embeddings_shape": batch_embeddings.shape,
            "similarity_example": similarity,
            "model_info": generator.get_model_info()
        }
        
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "model_info": generator.get_model_info()
        }


# Example usage:
# generator = get_embedding_generator()
# embeddings = generator.get_embeddings(["text1", "text2"])
# similarity = generator.compute_similarity(embeddings[0], embeddings[1])
# 
# # Or use convenience functions:
# embeddings = get_embeddings("some text")
# similarity = compute_similarity("text1", "text2")
