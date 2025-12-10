import pytest
import networkx as nx
from src.graph.pagerank import PersonalizedPageRank


def test_empty_graph():
    graph = nx.DiGraph()
    ppr = PersonalizedPageRank(graph)
    
    scores = ppr.compute()
    
    assert len(scores) == 0


def test_single_node():
    graph = nx.DiGraph()
    graph.add_node("A")
    
    ppr = PersonalizedPageRank(graph)
    scores = ppr.compute()
    
    assert "A" in scores
    assert scores["A"] > 0


def test_simple_graph():
    graph = nx.DiGraph()
    graph.add_edge("A", "B")
    graph.add_edge("B", "C")
    graph.add_edge("C", "A")
    
    ppr = PersonalizedPageRank(graph, damping=0.85, max_iterations=50)
    scores = ppr.compute()
    
    assert len(scores) == 3
    assert all(score > 0 for score in scores.values())


def test_personalization():
    graph = nx.DiGraph()
    graph.add_edge("A", "B")
    graph.add_edge("B", "C")
    graph.add_edge("C", "A")
    graph.add_edge("A", "D")
    
    ppr = PersonalizedPageRank(graph)
    
    seed_nodes = {"A"}
    scores = ppr.compute(seed_nodes=seed_nodes)
    
    assert "A" in scores
    assert scores["A"] > scores.get("D", 0)


def test_convergence():
    graph = nx.DiGraph()
    for i in range(5):
        for j in range(i+1, 5):
            graph.add_edge(f"Node{i}", f"Node{j}")
    
    ppr = PersonalizedPageRank(graph, tolerance=1e-6, max_iterations=100)
    scores = ppr.compute()
    
    assert len(scores) == 5
    assert all(score > 0 for score in scores.values())


def test_custom_personalization():
    graph = nx.DiGraph()
    graph.add_edge("A", "B")
    graph.add_edge("B", "C")
    
    ppr = PersonalizedPageRank(graph)
    
    personalization = {"A": 1.0, "B": 0.5}
    scores = ppr.compute(personalization=personalization)
    
    assert "A" in scores
    assert "B" in scores
    assert "C" in scores
    assert scores["A"] > scores["C"]


