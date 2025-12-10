import networkx as nx
from typing import List, Optional, Set, Dict
from openai import OpenAI
from openai import RateLimitError, APIError
import time

from src.config import get_settings
from src.models.graph import KnowledgeGraph
from src.models.retrieval import Query, RAGResponse
from src.extraction.openie import OpenIEExtractor
from src.graph.builder import KnowledgeGraphBuilder
from src.graph.retrieval import GraphRetriever
from src.embeddings.encoder import EmbeddingEncoder
from src.utils.text_processing import chunk_text, normalize_text
from src.utils.logger import get_logger

settings = get_settings()
logger = get_logger(__name__, settings.log_level, settings.verbose_logging)


RAG_PROMPT = """You are a helpful assistant that answers questions based on the provided context from a knowledge graph.

Context from knowledge graph:
{context}

Question: {query}

Answer the question based on the context above. If the context doesn't contain enough information to answer the question, say so. Be concise and accurate.
"""


class HippoRAG:
    def __init__(self, api_key: Optional[str] = None):
        self.settings = settings
        self.extractor = OpenIEExtractor(api_key)
        self.builder = KnowledgeGraphBuilder()
        self.encoder = EmbeddingEncoder(api_key)
        self.client = OpenAI(api_key=api_key or settings.openai_api_key)
        
        self.knowledge_graph: Optional[KnowledgeGraph] = None
        self.graph: Optional[nx.DiGraph] = None
        self.retriever: Optional[GraphRetriever] = None
        self.entity_embeddings: Dict[str, List[float]] = {}
        
        logger.info("HippoRAG initialized")
    
    def index(self, documents: List[str]) -> KnowledgeGraph:
        logger.info("Starting document indexing", total_documents=len(documents))
        
        all_chunks = []
        chunk_ids = []
        
        for doc_idx, doc in enumerate(documents):
            normalized = normalize_text(doc)
            chunks = chunk_text(normalized)
            
            for chunk_idx, chunk in enumerate(chunks):
                chunk_id = f"doc_{doc_idx}_chunk_{chunk_idx}"
                all_chunks.append(chunk)
                chunk_ids.append(chunk_id)
        
        logger.info("Documents chunked", total_chunks=len(all_chunks))
        
        extracted_triples = self.extractor.extract(all_chunks, chunk_ids)
        
        self.knowledge_graph = self.builder.build(extracted_triples)
        self.graph = self.builder.get_graph()
        self.retriever = GraphRetriever(self.graph, self.knowledge_graph)
        
        entity_names = list(self.knowledge_graph.entities.keys())
        entity_texts = [f"{name} ({entity.type})" for name, entity in self.knowledge_graph.entities.items()]
        
        logger.info("Computing entity embeddings", total_entities=len(entity_names))
        
        embeddings = self.encoder.encode(entity_texts)
        self.entity_embeddings = {name: emb for name, emb in zip(entity_names, embeddings)}
        
        logger.info(
            "Indexing completed",
            entities=len(self.knowledge_graph.entities),
            relationships=len(self.knowledge_graph.relationships),
            graph_nodes=self.graph.number_of_nodes(),
            graph_edges=self.graph.number_of_edges()
        )
        
        return self.knowledge_graph
    
    def retrieve(self, query: Query) -> Dict:
        if not self.retriever or not self.knowledge_graph:
            raise ValueError("Knowledge graph not indexed. Call index() first.")
        
        logger.info("Starting retrieval", query=query.text)
        
        query_embedding = self.encoder.encode_single(query.text)
        
        similarities = self.encoder.find_similar(
            query_embedding,
            self.entity_embeddings,
            top_k=settings.retrieval_top_k * 2
        )
        
        seed_nodes = set[str](similarities.keys())
        
        logger.debug("Seed nodes identified", count=len(seed_nodes))
        
        retrieval_result = self.retriever.retrieve(
            query=query,
            seed_nodes=seed_nodes,
            embedding_similarities=similarities
        )
        
        logger.info("Retrieval completed", top_nodes=len(retrieval_result.top_nodes))
        
        return {
            "retrieval_result": retrieval_result,
            "query_embedding": query_embedding,
            "seed_nodes": seed_nodes
        }
    
    def rag_qa(self, query: Query) -> RAGResponse:
        if not self.retriever or not self.knowledge_graph:
            raise ValueError("Knowledge graph not indexed. Call index() first.")
        
        logger.info("Starting RAG QA", query=query.text)
        
        retrieval_data = self.retrieve(query)
        retrieval_result = retrieval_data["retrieval_result"]
        
        context = retrieval_result.context_text
        
        if not context:
            logger.warning("No context retrieved for query")
            context = "No relevant information found in the knowledge graph."
        
        prompt = RAG_PROMPT.format(context=context, query=query.text)
        
        logger.debug("Generating answer with LLM", context_length=len(context))
        
        for attempt in range(settings.max_retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=settings.openai_model,
                    messages=[
                        {"role": "system", "content": "You are a helpful assistant that answers questions based on provided context."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.0,
                )
                
                answer = response.choices[0].message.content
                
                logger.info("Answer generated", answer_length=len(answer))
                
                return RAGResponse(
                    query=query,
                    answer=answer,
                    retrieved_context=retrieval_result,
                    metadata={
                        "model": settings.openai_model,
                        "context_length": len(context),
                        "top_nodes": len(retrieval_result.top_nodes)
                    }
                )
            
            except (RateLimitError, APIError) as e:
                if attempt < settings.max_retries:
                    wait_time = settings.retry_backoff ** attempt
                    logger.warning(
                        "API error during generation, retrying",
                        error=str(e),
                        attempt=attempt + 1,
                        wait_time=wait_time
                    )
                    time.sleep(wait_time)
                else:
                    logger.error("API error after retries", error=str(e))
                    raise
            
            except Exception as e:
                logger.error("Unexpected error during generation", error=str(e))
                raise
        
        raise RuntimeError("Failed to generate answer after retries")
    
    def get_stats(self) -> Dict:
        if not self.knowledge_graph:
            return {}
        
        return {
            "entities": len(self.knowledge_graph.entities),
            "relationships": len(self.knowledge_graph.relationships),
            "graph_nodes": self.graph.number_of_nodes() if self.graph else 0,
            "graph_edges": self.graph.number_of_edges() if self.graph else 0,
            "entity_embeddings": len(self.entity_embeddings),
            **self.knowledge_graph.stats
        }