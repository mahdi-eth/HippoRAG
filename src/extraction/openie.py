import json
import time
from typing import List, Optional
from openai import OpenAI
from openai import RateLimitError, APIError

from src.config import get_settings
from src.models.graph import Entity, Relationship, ExtractedTriple
from src.utils.logger import get_logger

settings = get_settings()
logger = get_logger(__name__, settings.log_level, settings.verbose_logging)


OPENIE_PROMPT = """Extract entities and relationships from the following text. Return ONLY a valid JSON object with this exact structure (no markdown, no code blocks):

{{
  "entities": [
    {{"name": "entity_name", "type": "entity_type"}}
  ],
  "relationships": [
    {{"subject": "entity1", "predicate": "relationship_type", "object": "entity2", "confidence": 0.9}}
  ]
}}

Guidelines:
- Extract all named entities (people, places, organizations, concepts)
- Extract relationships between entities (e.g., "lives_in", "works_at", "knows", "located_in")
- Use clear, normalized entity names
- Use descriptive relationship predicates
- Set confidence between 0.0 and 1.0 based on extraction certainty
- Return empty arrays if nothing can be extracted
- The JSON must be valid and parseable

Text to extract from:
{text}"""


class OpenIEExtractor:
    def __init__(self, api_key: Optional[str] = None):
        self.client = OpenAI(api_key=api_key or settings.openai_api_key)
        self.model = settings.openai_model
        self.max_retries = settings.max_retries
        self.retry_backoff = settings.retry_backoff
        self.batch_size = settings.extraction_batch_size
        self.supports_json_format = self._check_json_format_support()
    
    def _check_json_format_support(self) -> bool:
        json_supported_models = [
            "gpt-4-turbo", "gpt-4-turbo-preview", "gpt-4-0125-preview", "gpt-4-1106-preview",
            "gpt-4o", "gpt-4o-mini", "gpt-3.5-turbo", "o1-preview", "o1-mini"
        ]
        return any(model in self.model.lower() for model in json_supported_models)
    
    def _extract_single(self, text: str, chunk_id: Optional[str] = None) -> ExtractedTriple:
        logger.debug("Extracting entities and relationships", text_length=len(text), chunk_id=chunk_id)
        
        prompt = OPENIE_PROMPT.format(text=text)
        
        for attempt in range(self.max_retries + 1):
            try:
                request_params = {
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": "You are an expert at extracting structured information from text. Always return valid JSON only, no markdown, no explanations."},
                        {"role": "user", "content": prompt}
                    ],
                    "temperature": 0.0,
                }
                
                if self.supports_json_format:
                    request_params["response_format"] = {"type": "json_object"}
                
                response = self.client.chat.completions.create(**request_params)
                
                result_text = response.choices[0].message.content.strip()
                
                if result_text.startswith("```json"):
                    lines = result_text.split("\n")
                    result_text = "\n".join(lines[1:-1]) if len(lines) > 2 else result_text
                    result_text = result_text.strip()
                elif result_text.startswith("```"):
                    lines = result_text.split("\n")
                    result_text = "\n".join(lines[1:-1]) if len(lines) > 2 else result_text
                    result_text = result_text.strip()
                
                if result_text.startswith("{") and result_text.endswith("}"):
                    pass
                elif "{" in result_text and "}" in result_text:
                    start_idx = result_text.find("{")
                    end_idx = result_text.rfind("}") + 1
                    result_text = result_text[start_idx:end_idx]
                
                try:
                    result_json = json.loads(result_text)
                except json.JSONDecodeError as e:
                    logger.error(
                        "JSON decode error", 
                        error=str(e), 
                        response_preview=result_text[:500],
                        chunk_id=chunk_id
                    )
                    return ExtractedTriple(
                        entities=[],
                        relationships=[],
                        source_text=text,
                        chunk_id=chunk_id
                    )
                
                entities = []
                for entity_data in result_json.get("entities", []):
                    try:
                        if isinstance(entity_data, dict) and "name" in entity_data and "type" in entity_data:
                            entities.append(Entity(**entity_data))
                        else:
                            logger.warning("Invalid entity data", data=entity_data)
                    except Exception as e:
                        logger.warning("Failed to create entity", error=str(e), data=entity_data)
                
                relationships = []
                for rel_data in result_json.get("relationships", []):
                    try:
                        if isinstance(rel_data, dict) and all(k in rel_data for k in ["subject", "predicate", "object"]):
                            relationships.append(Relationship(**rel_data))
                        else:
                            logger.warning("Invalid relationship data", data=rel_data)
                    except Exception as e:
                        logger.warning("Failed to create relationship", error=str(e), data=rel_data)
                
                logger.debug(
                    "Extraction completed",
                    entities_count=len(entities),
                    relationships_count=len(relationships),
                    chunk_id=chunk_id
                )
                
                return ExtractedTriple(
                    entities=entities,
                    relationships=relationships,
                    source_text=text,
                    chunk_id=chunk_id
                )
            
            except (RateLimitError, APIError) as e:
                if attempt < self.max_retries:
                    wait_time = self.retry_backoff ** attempt
                    logger.warning(
                        "API error, retrying",
                        error=str(e),
                        attempt=attempt + 1,
                        wait_time=wait_time
                    )
                    time.sleep(wait_time)
                else:
                    logger.error("API error after retries", error=str(e))
                    raise
            
            except json.JSONDecodeError as e:
                logger.error(
                    "Failed to parse JSON response", 
                    error=str(e), 
                    response_preview=result_text[:500] if 'result_text' in locals() else "N/A",
                    chunk_id=chunk_id
                )
                return ExtractedTriple(
                    entities=[],
                    relationships=[],
                    source_text=text,
                    chunk_id=chunk_id
                )
            
            except Exception as e:
                logger.error(
                    "Unexpected error during extraction", 
                    error=str(e), 
                    error_type=type(e).__name__,
                    chunk_id=chunk_id,
                    response_preview=result_text[:500] if 'result_text' in locals() else "N/A"
                )
                return ExtractedTriple(
                    entities=[],
                    relationships=[],
                    source_text=text,
                    chunk_id=chunk_id
                )
        
        return ExtractedTriple(
            entities=[],
            relationships=[],
            source_text=text,
            chunk_id=chunk_id
        )
    
    def extract(self, texts: List[str], chunk_ids: Optional[List[str]] = None) -> List[ExtractedTriple]:
        if chunk_ids is None:
            chunk_ids = [None] * len(texts)
        
        logger.info("Starting batch extraction", total_texts=len(texts), batch_size=self.batch_size)
        
        results = []
        for i in range(0, len(texts), self.batch_size):
            batch_texts = texts[i:i + self.batch_size]
            batch_ids = chunk_ids[i:i + self.batch_size]
            
            logger.debug("Processing batch", batch_start=i, batch_size=len(batch_texts))
            
            for text, chunk_id in zip(batch_texts, batch_ids):
                try:
                    triple = self._extract_single(text, chunk_id)
                    results.append(triple)
                except Exception as e:
                    import traceback
                    error_details = traceback.format_exc()
                    logger.error(
                        "Failed to extract from text", 
                        error=str(e), 
                        error_type=type(e).__name__,
                        chunk_id=chunk_id,
                        text_preview=text[:100] if text else "N/A",
                        traceback=error_details[-500:] if len(error_details) > 500 else error_details
                    )
                    results.append(ExtractedTriple(
                        entities=[],
                        relationships=[],
                        source_text=text,
                        chunk_id=chunk_id
                    ))
            
            if i + self.batch_size < len(texts):
                time.sleep(0.1)
        
        total_entities = sum(len(r.entities) for r in results)
        total_relationships = sum(len(r.relationships) for r in results)
        
        logger.info(
            "Batch extraction completed",
            total_results=len(results),
            total_entities=total_entities,
            total_relationships=total_relationships
        )
        
        return results


