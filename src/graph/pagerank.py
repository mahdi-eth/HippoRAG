import numpy as np
import networkx as nx
from scipy.sparse import csr_matrix
from typing import Dict, Set, Optional

from src.config import get_settings
from src.utils.logger import get_logger

settings = get_settings()
logger = get_logger(__name__, settings.log_level, settings.verbose_logging)


class PersonalizedPageRank:
    def __init__(
        self,
        graph: nx.DiGraph,
        damping: float = None,
        max_iterations: int = None,
        tolerance: float = None
    ):
        self.graph = graph
        self.damping = damping or settings.ppr_damping
        self.max_iterations = max_iterations or settings.ppr_max_iterations
        self.tolerance = tolerance or settings.ppr_tolerance
        
        self.nodes = list(graph.nodes())
        self.node_to_idx = {node: idx for idx, node in enumerate(self.nodes)}
        self.idx_to_node = {idx: node for node, idx in self.node_to_idx.items()}
        
        self.transition_matrix = self._build_transition_matrix()
        logger.debug("PPR initialized", nodes=len(self.nodes), edges=graph.number_of_edges())
    
    def _build_transition_matrix(self) -> csr_matrix:
        n = len(self.nodes)
        if n == 0:
            return csr_matrix((n, n))
        
        row_indices = []
        col_indices = []
        data = []
        
        for node in self.nodes:
            out_edges = list(self.graph.successors(node))
            out_degree = len(out_edges)
            
            if out_degree > 0:
                prob = 1.0 / out_degree
                node_idx = self.node_to_idx[node]
                
                for neighbor in out_edges:
                    neighbor_idx = self.node_to_idx[neighbor]
                    row_indices.append(node_idx)
                    col_indices.append(neighbor_idx)
                    data.append(prob)
            else:
                node_idx = self.node_to_idx[node]
                row_indices.append(node_idx)
                col_indices.append(node_idx)
                data.append(1.0)
        
        transition = csr_matrix((data, (row_indices, col_indices)), shape=(n, n))
        
        logger.debug("Transition matrix built", shape=transition.shape, nnz=transition.nnz)
        
        return transition
    
    def compute(
        self,
        personalization: Optional[Dict[str, float]] = None,
        seed_nodes: Optional[Set[str]] = None
    ) -> Dict[str, float]:
        n = len(self.nodes)
        if n == 0:
            return {}
        
        personalization_vector = self._build_personalization_vector(personalization, seed_nodes)
        
        p = np.array(personalization_vector).flatten()
        p = p / p.sum() if p.sum() > 0 else np.ones(n) / n
        
        r = np.ones(n) / n
        damping_factor = 1.0 - self.damping
        
        logger.debug(
            "Starting PPR computation",
            damping=self.damping,
            max_iterations=self.max_iterations,
            seed_nodes_count=len(seed_nodes) if seed_nodes else 0
        )
        
        for iteration in range(self.max_iterations):
            r_new = self.damping * (self.transition_matrix @ r) + damping_factor * p
            
            diff = np.linalg.norm(r_new - r, ord=1)
            
            if self.verbose_logging:
                logger.debug(
                    "PPR iteration",
                    iteration=iteration + 1,
                    diff=diff,
                    max_score=r_new.max()
                )
            
            if diff < self.tolerance:
                logger.info(
                    "PPR converged",
                    iterations=iteration + 1,
                    final_diff=diff
                )
                r = r_new
                break
            
            r = r_new
        
        if iteration == self.max_iterations - 1:
            logger.warning(
                "PPR did not converge",
                iterations=self.max_iterations,
                final_diff=diff
            )
        
        scores = {self.idx_to_node[i]: float(r[i]) for i in range(n)}
        
        logger.info(
            "PPR computation completed",
            iterations=iteration + 1,
            max_score=max(scores.values()) if scores else 0.0,
            min_score=min(scores.values()) if scores else 0.0
        )
        
        return scores
    
    def _build_personalization_vector(
        self,
        personalization: Optional[Dict[str, float]],
        seed_nodes: Optional[Set[str]]
    ) -> np.ndarray:
        n = len(self.nodes)
        p = np.zeros(n)
        
        if personalization:
            for node, weight in personalization.items():
                if node in self.node_to_idx:
                    idx = self.node_to_idx[node]
                    p[idx] = weight
        elif seed_nodes:
            valid_seeds = [node for node in seed_nodes if node in self.node_to_idx]
            if valid_seeds:
                weight = 1.0 / len(valid_seeds)
                for node in valid_seeds:
                    idx = self.node_to_idx[node]
                    p[idx] = weight
                logger.debug("Personalization from seed nodes", seed_count=len(valid_seeds))
            else:
                p = np.ones(n) / n
                logger.warning("No valid seed nodes, using uniform personalization")
        else:
            p = np.ones(n) / n
        
        return p
    
    @property
    def verbose_logging(self) -> bool:
        return settings.verbose_logging