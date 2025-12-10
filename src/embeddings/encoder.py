import time
from typing import List, Dict, Optional
from openai import OpenAI
from openai import RateLimitError, APIError

from src.config import get_settings
from src.utils.logger import get_logger

settings = get_settings()
logger = get_logger(__name__, settings.log_level, settings.verbose_logging)


class EmbeddingEncoder:
    def __init__(self, api_key: Optional[str] = None):
        self.client = OpenAI(api_key=api_key or settings.openai_api_key)
        self.model = settings.openai_embedding_model
        self.batch_size = settings.embedding_batch_size
        self.max_retries = settings.max_retries
        self.retry_backoff = settings.retry_backoff
        self.cache: Dict[str, List[float]] = {}
    
    def encode(self, texts: List[str], use_cache: bool = True) -> List[List[float]]:
        logger.info("Starting embedding encoding", total_texts=len(texts), batch_size=self.batch_size)
        
        results = []
        texts_to_encode = []
        
        for idx, text in enumerate(texts):
            if use_cache and text in self.cache:
                results.append((idx, self.cache[text]))
                logger.debug("Using cached embedding", text_length=len(text))
            else:
                texts_to_encode.append((idx, text))
        
        if texts_to_encode:
            for i in range(0, len(texts_to_encode), self.batch_size):
                batch = texts_to_encode[i:i + self.batch_size]
                batch_texts = [text for _, text in batch]
                batch_indices = [idx for idx, _ in batch]
                
                logger.debug("Processing embedding batch", batch_start=i, batch_size=len(batch_texts))
                
                embeddings = self._encode_batch(batch_texts)
                
                for idx, embedding in zip(batch_indices, embeddings):
                    text = texts[idx]
                    if use_cache:
                        self.cache[text] = embedding
                    results.append((idx, embedding))
                
                if i + self.batch_size < len(texts_to_encode):
                    time.sleep(0.1)
        
        results.sort(key=lambda x: x[0])
        embeddings_list = [emb for _, emb in results]
        
        logger.info(
            "Embedding encoding completed",
            total_embeddings=len(embeddings_list),
            cached=len(texts) - len(texts_to_encode),
            new=len(texts_to_encode)
        )
        
        return embeddings_list
    
    def _encode_batch(self, texts: List[str]) -> List[List[float]]:
        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.embeddings.create(
                    model=self.model,
                    input=texts
                )
                
                embeddings = [item.embedding for item in response.data]
                
                logger.debug("Batch encoding successful", batch_size=len(texts))
                
                return embeddings
            
            except (RateLimitError, APIError) as e:
                if attempt < self.max_retries:
                    wait_time = self.retry_backoff ** attempt
                    logger.warning(
                        "API error during embedding, retrying",
                        error=str(e),
                        attempt=attempt + 1,
                        wait_time=wait_time
                    )
                    time.sleep(wait_time)
                else:
                    logger.error("API error after retries", error=str(e))
                    raise
            
            except Exception as e:
                logger.error("Unexpected error during embedding", error=str(e))
                raise
        
        return []
    
    def encode_single(self, text: str, use_cache: bool = True) -> List[float]:
        if use_cache and text in self.cache:
            logger.debug("Using cached embedding for single text")
            return self.cache[text]
        
        embeddings = self.encode([text], use_cache=use_cache)
        return embeddings[0] if embeddings else []
    
    def compute_similarity(self, embedding1: List[float], embedding2: List[float]) -> float:
        import numpy as np
        
        vec1 = np.array(embedding1)
        vec2 = np.array(embedding2)
        
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        similarity = dot_product / (norm1 * norm2)
        return float(similarity)
    
    def find_similar(
        self,
        query_embedding: List[float],
        candidate_embeddings: Dict[str, List[float]],
        top_k: int = 10
    ) -> Dict[str, float]:
        similarities = {}
        
        for key, embedding in candidate_embeddings.items():
            similarity = self.compute_similarity(query_embedding, embedding)
            similarities[key] = similarity
        
        sorted_similarities = dict(
            sorted(similarities.items(), key=lambda x: x[1], reverse=True)[:top_k]
        )
        
        logger.debug("Similarity computation completed", top_k=len(sorted_similarities))
        
        return sorted_similarities
    
    def clear_cache(self):
        self.cache.clear()
        logger.info("Embedding cache cleared")