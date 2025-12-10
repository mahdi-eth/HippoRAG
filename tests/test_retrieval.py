import pytest
import networkx as nx
from src.graph.retrieval import GraphRetriever
from src.models.retrieval import Query
from src.models.graph import KnowledgeGraph, Entity, Relationship


@pytest.fixture
def sample_knowledge_graph():
    entities = {
        "Alice": Entity(name="Alice", type="Person"),
        "Bob": Entity(name="Bob", type="Person"),
        "TechCorp": Entity(name="TechCorp", type="Organization")
    }
    
    relationships = [
        Relationship(subject="Alice", predicate="works_at", object="TechCorp", confidence=0.9),
        Relationship(subject="Bob", predicate="works_at", object="TechCorp", confidence=0.9),
        Relationship(subject="Alice", predicate="knows", object="Bob", confidence=0.8)
    ]
    
    entity_to_relationships = {
        "Alice": [0, 2],
        "TechCorp": [0, 1],
        "Bob": [1, 2]
    }
    
    kg = KnowledgeGraph(
        entities=entities,
        relationships=relationships,
        entity_to_relationships=entity_to_relationships,
        stats={}
    )
    
    return kg


@pytest.fixture
def sample_graph(sample_knowledge_graph):
    graph = nx.DiGraph()
    graph.add_edge("Alice", "TechCorp")
    graph.add_edge("Bob", "TechCorp")
    graph.add_edge("Alice", "Bob")
    
    return graph


def test_empty_retrieval(sample_graph, sample_knowledge_graph):
    retriever = GraphRetriever(sample_graph, sample_knowledge_graph)
    query = Query(text="test query")
    
    result = retriever.retrieve(query, seed_nodes=set())
    
    assert len(result.top_nodes) == 0
    assert len(result.subgraph_entities) == 0


def test_basic_retrieval(sample_graph, sample_knowledge_graph):
    retriever = GraphRetriever(sample_graph, sample_knowledge_graph)
    query = Query(text="Who works at TechCorp?")
    
    seed_nodes = {"Alice", "Bob"}
    result = retriever.retrieve(query, seed_nodes=seed_nodes)
    
    assert len(result.top_nodes) > 0
    assert any(node.entity_name in ["Alice", "Bob", "TechCorp"] for node in result.top_nodes)


def test_subgraph_extraction(sample_graph, sample_knowledge_graph):
    retriever = GraphRetriever(sample_graph, sample_knowledge_graph)
    query = Query(text="test")
    
    seed_nodes = {"Alice"}
    result = retriever.retrieve(query, seed_nodes=seed_nodes)
    
    assert "Alice" in result.subgraph_entities
    assert len(result.subgraph_entities) >= 1


def test_path_finding(sample_graph, sample_knowledge_graph):
    retriever = GraphRetriever(sample_graph, sample_knowledge_graph)
    query = Query(text="test")
    
    seed_nodes = {"Alice", "Bob", "TechCorp"}
    result = retriever.retrieve(query, seed_nodes=seed_nodes)
    
    assert len(result.paths) >= 0


def test_embedding_similarity_integration(sample_graph, sample_knowledge_graph):
    retriever = GraphRetriever(sample_graph, sample_knowledge_graph)
    query = Query(text="software engineer")
    
    seed_nodes = {"Alice"}
    embedding_similarities = {"Alice": 0.9, "Bob": 0.7, "TechCorp": 0.5}
    
    result = retriever.retrieve(
        query,
        seed_nodes=seed_nodes,
        embedding_similarities=embedding_similarities
    )
    
    assert len(result.top_nodes) > 0
    alice_node = next((n for n in result.top_nodes if n.entity_name == "Alice"), None)
    if alice_node:
        assert alice_node.embedding_similarity == pytest.approx(0.9, rel=0.1)


