from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any


class Query(BaseModel):
    text: str = Field(..., description="Query text")
    query_id: Optional[str] = Field(default=None, description="Optional query identifier")


class RetrievalNode(BaseModel):
    entity_name: str = Field(..., description="Entity name")
    ppr_score: float = Field(..., description="Personalized PageRank score")
    embedding_similarity: Optional[float] = Field(default=None, description="Semantic similarity score")
    combined_score: float = Field(..., description="Final combined retrieval score")
    relationships: List[str] = Field(default_factory=list, description="Connected relationships")


class RetrievalResult(BaseModel):
    query: Query = Field(..., description="Original query")
    top_nodes: List[RetrievalNode] = Field(default_factory=list, description="Top retrieved nodes")
    subgraph_entities: List[str] = Field(default_factory=list, description="Entities in retrieved subgraph")
    paths: List[List[str]] = Field(default_factory=list, description="Relationship paths found")
    context_text: str = Field(default="", description="Assembled context from retrieved subgraph")


class RAGResponse(BaseModel):
    query: Query = Field(..., description="Original query")
    answer: str = Field(..., description="Generated answer")
    retrieved_context: RetrievalResult = Field(..., description="Retrieved context used")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional response metadata")