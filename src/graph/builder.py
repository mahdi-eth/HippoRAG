import networkx as nx
from typing import List, Dict, Set
from collections import defaultdict

from src.models.graph import Entity, Relationship, KnowledgeGraph, ExtractedTriple
from src.utils.logger import get_logger
from src.config import get_settings

settings = get_settings()
logger = get_logger(__name__, settings.log_level, settings.verbose_logging)


class KnowledgeGraphBuilder:
    def __init__(self):
        self.graph = nx.DiGraph()
        self.entities: Dict[str, Entity] = {}
        self.relationships: List[Relationship] = []
        self.entity_to_relationships: Dict[str, List[int]] = defaultdict(list)
    
    def build(self, extracted_triples: List[ExtractedTriple]) -> KnowledgeGraph:
        logger.info("Building knowledge graph", total_triples=len(extracted_triples))
        
        entity_count = 0
        relationship_count = 0
        
        for triple in extracted_triples:
            for entity in triple.entities:
                if entity.name not in self.entities:
                    self.entities[entity.name] = entity
                    self.graph.add_node(entity.name, **entity.metadata)
                    entity_count += 1
                    logger.debug("Added entity", entity_name=entity.name, entity_type=entity.type)
                else:
                    existing = self.entities[entity.name]
                    existing.metadata.update(entity.metadata)
            
            for relationship in triple.relationships:
                subj = relationship.subject
                obj = relationship.object
                
                if subj not in self.entities:
                    subj_entity = Entity(name=subj, type="UNKNOWN")
                    self.entities[subj] = subj_entity
                    self.graph.add_node(subj)
                    entity_count += 1
                    logger.debug("Added implicit entity", entity_name=subj)
                
                if obj not in self.entities:
                    obj_entity = Entity(name=obj, type="UNKNOWN")
                    self.entities[obj] = obj_entity
                    self.graph.add_node(obj)
                    entity_count += 1
                    logger.debug("Added implicit entity", entity_name=obj)
                
                rel_idx = len(self.relationships)
                self.relationships.append(relationship)
                
                self.entity_to_relationships[subj].append(rel_idx)
                self.entity_to_relationships[obj].append(rel_idx)
                
                if not self.graph.has_edge(subj, obj):
                    self.graph.add_edge(subj, obj, predicate=relationship.predicate, 
                                      confidence=relationship.confidence, **relationship.metadata)
                    relationship_count += 1
                    logger.debug(
                        "Added relationship",
                        subject=subj,
                        predicate=relationship.predicate,
                        object=obj,
                        confidence=relationship.confidence
                    )
                else:
                    edge_data = self.graph[subj][obj]
                    if relationship.confidence > edge_data.get('confidence', 0.0):
                        self.graph[subj][obj].update({
                            'predicate': relationship.predicate,
                            'confidence': relationship.confidence,
                            **relationship.metadata
                        })
                        logger.debug("Updated relationship with higher confidence", subject=subj, object=obj)
        
        stats = self._compute_stats()
        
        logger.info(
            "Knowledge graph construction completed",
            total_entities=len(self.entities),
            total_relationships=len(self.relationships),
            graph_nodes=self.graph.number_of_nodes(),
            graph_edges=self.graph.number_of_edges(),
            **stats
        )
        
        return KnowledgeGraph(
            entities=self.entities,
            relationships=self.relationships,
            entity_to_relationships=dict(self.entity_to_relationships),
            stats=stats
        )
    
    def _compute_stats(self) -> Dict:
        if self.graph.number_of_nodes() == 0:
            return {
                "avg_degree": 0.0,
                "max_degree": 0,
                "connected_components": 0,
                "density": 0.0
            }
        
        degrees = dict(self.graph.degree())
        avg_degree = sum(degrees.values()) / len(degrees) if degrees else 0.0
        max_degree = max(degrees.values()) if degrees else 0
        
        undirected = self.graph.to_undirected()
        connected_components = nx.number_connected_components(undirected)
        
        density = nx.density(self.graph)
        
        return {
            "avg_degree": round(avg_degree, 2),
            "max_degree": max_degree,
            "connected_components": connected_components,
            "density": round(density, 4)
        }
    
    def get_graph(self) -> nx.DiGraph:
        return self.graph
    
    def get_entity_relationships(self, entity_name: str) -> List[Relationship]:
        rel_indices = self.entity_to_relationships.get(entity_name, [])
        return [self.relationships[idx] for idx in rel_indices]
    
    def get_neighbors(self, entity_name: str) -> Set[str]:
        if entity_name not in self.graph:
            return set()
        
        neighbors = set(self.graph.successors(entity_name))
        neighbors.update(self.graph.predecessors(entity_name))
        return neighbors