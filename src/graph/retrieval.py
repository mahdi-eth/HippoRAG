import networkx as nx
from typing import Dict, List, Set, Optional
from collections import defaultdict, deque

from src.models.retrieval import RetrievalNode, RetrievalResult, Query
from src.graph.pagerank import PersonalizedPageRank
from src.config import get_settings
from src.utils.logger import get_logger

settings = get_settings()
logger = get_logger(__name__, settings.log_level, settings.verbose_logging)


class GraphRetriever:
    def __init__(self, graph: nx.DiGraph, knowledge_graph):
        self.graph = graph
        self.knowledge_graph = knowledge_graph
        self.ppr = PersonalizedPageRank(graph)
        self.top_k = settings.retrieval_top_k
        self.subgraph_depth = settings.subgraph_depth
    
    def retrieve(
        self,
        query: Query,
        seed_nodes: Optional[Set[str]] = None,
        embedding_similarities: Optional[Dict[str, float]] = None
    ) -> RetrievalResult:
        logger.info("Starting graph retrieval", query=query.text, seed_nodes_count=len(seed_nodes) if seed_nodes else 0)
        
        ppr_scores = self.ppr.compute(seed_nodes=seed_nodes)
        
        if not ppr_scores:
            logger.warning("No PPR scores computed, returning empty result")
            return RetrievalResult(
                query=query,
                top_nodes=[],
                subgraph_entities=[],
                paths=[],
                context_text=""
            )
        
        retrieval_nodes = self._combine_scores(ppr_scores, embedding_similarities)
        retrieval_nodes.sort(key=lambda x: x.combined_score, reverse=True)
        top_nodes = retrieval_nodes[:self.top_k]
        
        logger.info(
            "Top nodes retrieved",
            top_k=len(top_nodes),
            max_score=top_nodes[0].combined_score if top_nodes else 0.0
        )
        
        subgraph_entities = self._extract_subgraph(top_nodes)
        paths = self._find_paths(top_nodes)
        context_text = self._assemble_context(subgraph_entities, paths)
        
        logger.info(
            "Graph retrieval completed",
            subgraph_size=len(subgraph_entities),
            paths_found=len(paths),
            context_length=len(context_text)
        )
        
        return RetrievalResult(
            query=query,
            top_nodes=top_nodes,
            subgraph_entities=subgraph_entities,
            paths=paths,
            context_text=context_text
        )
    
    def _combine_scores(
        self,
        ppr_scores: Dict[str, float],
        embedding_similarities: Optional[Dict[str, float]]
    ) -> List[RetrievalNode]:
        alpha = settings.retrieval_alpha
        
        nodes = []
        max_ppr = max(ppr_scores.values()) if ppr_scores else 1.0
        max_emb = max(embedding_similarities.values()) if embedding_similarities else 1.0
        
        for entity_name, ppr_score in ppr_scores.items():
            normalized_ppr = ppr_score / max_ppr if max_ppr > 0 else 0.0
            
            if embedding_similarities and entity_name in embedding_similarities:
                normalized_emb = embedding_similarities[entity_name] / max_emb if max_emb > 0 else 0.0
                combined = alpha * normalized_ppr + (1 - alpha) * normalized_emb
            else:
                normalized_emb = None
                combined = normalized_ppr
            
            rel_indices = self.knowledge_graph.entity_to_relationships.get(entity_name, [])
            relationships = [
                self.knowledge_graph.relationships[idx].predicate 
                for idx in rel_indices
            ]
            
            nodes.append(RetrievalNode(
                entity_name=entity_name,
                ppr_score=ppr_score,
                embedding_similarity=normalized_emb,
                combined_score=combined,
                relationships=relationships
            ))
        
        return nodes
    
    def _extract_subgraph(self, top_nodes: List[RetrievalNode]) -> List[str]:
        seed_entities = {node.entity_name for node in top_nodes}
        subgraph_entities = set(seed_entities)
        
        for depth in range(1, self.subgraph_depth + 1):
            current_level = set()
            for entity in seed_entities if depth == 1 else subgraph_entities - seed_entities:
                if entity in self.graph:
                    neighbors = set(self.graph.successors(entity))
                    neighbors.update(self.graph.predecessors(entity))
                    current_level.update(neighbors)
            
            subgraph_entities.update(current_level)
            logger.debug("Subgraph extraction", depth=depth, entities_added=len(current_level))
        
        result = list(subgraph_entities)
        logger.debug("Subgraph extracted", total_entities=len(result), seed_entities=len(seed_entities))
        
        return result
    
    def _find_paths(self, top_nodes: List[RetrievalNode]) -> List[List[str]]:
        if len(top_nodes) < 2:
            return []
        
        paths = []
        top_entities = [node.entity_name for node in top_nodes[:5]]
        
        for i, entity1 in enumerate(top_entities):
            for entity2 in top_entities[i+1:]:
                if entity1 == entity2:
                    continue
                
                try:
                    path = nx.shortest_path(self.graph, entity1, entity2)
                    if len(path) > 1:
                        paths.append(path)
                        logger.debug("Path found", path=path, length=len(path))
                except nx.NetworkXNoPath:
                    pass
        
        logger.info("Path finding completed", total_paths=len(paths))
        
        return paths
    
    def _assemble_context(self, subgraph_entities: List[str], paths: List[List[str]]) -> str:
        context_parts = []
        
        for entity_name in subgraph_entities[:20]:
            entity = self.knowledge_graph.entities.get(entity_name)
            if entity:
                context_parts.append(f"{entity.name} ({entity.type})")
                
                rel_indices = self.knowledge_graph.entity_to_relationships.get(entity_name, [])
                for idx in rel_indices[:3]:
                    rel = self.knowledge_graph.relationships[idx]
                    context_parts.append(f"  - {rel.subject} {rel.predicate} {rel.object}")
        
        for path in paths[:5]:
            if len(path) >= 2:
                path_str = " -> ".join(path)
                context_parts.append(f"Path: {path_str}")
        
        context = "\n".join(context_parts)
        
        logger.debug("Context assembled", length=len(context), parts=len(context_parts))
        
        return context