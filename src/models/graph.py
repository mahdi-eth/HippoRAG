from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any


class Entity(BaseModel):
    name: str = Field(..., description="Entity name")
    type: str = Field(..., description="Entity type/category")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional entity metadata")


class Relationship(BaseModel):
    subject: str = Field(..., description="Subject entity name")
    predicate: str = Field(..., description="Relationship type")
    object: str = Field(..., description="Object entity name")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Extraction confidence score")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional relationship metadata")


class ExtractedTriple(BaseModel):
    entities: List[Entity] = Field(default_factory=list, description="Extracted entities")
    relationships: List[Relationship] = Field(default_factory=list, description="Extracted relationships")
    source_text: str = Field(..., description="Source text that was extracted from")
    chunk_id: Optional[str] = Field(default=None, description="Identifier for the text chunk")


class KnowledgeGraph(BaseModel):
    entities: Dict[str, Entity] = Field(default_factory=dict, description="Entity name -> Entity mapping")
    relationships: List[Relationship] = Field(default_factory=list, description="All relationships")
    entity_to_relationships: Dict[str, List[int]] = Field(
        default_factory=dict, description="Entity name -> relationship indices"
    )
    stats: Dict[str, Any] = Field(default_factory=dict, description="Graph statistics")