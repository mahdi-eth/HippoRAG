import pytest
from src.graph.builder import KnowledgeGraphBuilder
from src.models.graph import Entity, Relationship, ExtractedTriple


def test_empty_extraction():
    builder = KnowledgeGraphBuilder()
    triples = []
    
    kg = builder.build(triples)
    
    assert len(kg.entities) == 0
    assert len(kg.relationships) == 0
    assert kg.stats["avg_degree"] == 0.0


def test_simple_entity_extraction():
    builder = KnowledgeGraphBuilder()
    
    entity = Entity(name="Alice", type="Person")
    triple = ExtractedTriple(
        entities=[entity],
        relationships=[],
        source_text="Alice is a person."
    )
    
    kg = builder.build([triple])
    
    assert "Alice" in kg.entities
    assert kg.entities["Alice"].type == "Person"
    assert len(kg.relationships) == 0


def test_relationship_extraction():
    builder = KnowledgeGraphBuilder()
    
    entity1 = Entity(name="Alice", type="Person")
    entity2 = Entity(name="TechCorp", type="Organization")
    relationship = Relationship(
        subject="Alice",
        predicate="works_at",
        object="TechCorp",
        confidence=0.9
    )
    
    triple = ExtractedTriple(
        entities=[entity1, entity2],
        relationships=[relationship],
        source_text="Alice works at TechCorp."
    )
    
    kg = builder.build([triple])
    
    assert "Alice" in kg.entities
    assert "TechCorp" in kg.entities
    assert len(kg.relationships) == 1
    assert kg.relationships[0].predicate == "works_at"
    assert "Alice" in kg.entity_to_relationships
    assert "TechCorp" in kg.entity_to_relationships


def test_implicit_entities():
    builder = KnowledgeGraphBuilder()
    
    relationship = Relationship(
        subject="Alice",
        predicate="knows",
        object="Bob",
        confidence=0.8
    )
    
    triple = ExtractedTriple(
        entities=[],
        relationships=[relationship],
        source_text="Alice knows Bob."
    )
    
    kg = builder.build([triple])
    
    assert "Alice" in kg.entities
    assert "Bob" in kg.entities
    assert kg.entities["Alice"].type == "UNKNOWN"
    assert kg.entities["Bob"].type == "UNKNOWN"


def test_multiple_triples():
    builder = KnowledgeGraphBuilder()
    
    triple1 = ExtractedTriple(
        entities=[Entity(name="Alice", type="Person")],
        relationships=[
            Relationship(subject="Alice", predicate="works_at", object="TechCorp", confidence=0.9)
        ],
        source_text="Alice works at TechCorp."
    )
    
    triple2 = ExtractedTriple(
        entities=[Entity(name="Bob", type="Person")],
        relationships=[
            Relationship(subject="Bob", predicate="works_at", object="TechCorp", confidence=0.9)
        ],
        source_text="Bob works at TechCorp."
    )
    
    kg = builder.build([triple1, triple2])
    
    assert len(kg.entities) == 3
    assert len(kg.relationships) == 2
    assert "TechCorp" in kg.entities


def test_graph_statistics():
    builder = KnowledgeGraphBuilder()
    
    triples = [
        ExtractedTriple(
            entities=[Entity(name="A", type="Node")],
            relationships=[
                Relationship(subject="A", predicate="connects", object="B", confidence=1.0),
                Relationship(subject="A", predicate="connects", object="C", confidence=1.0)
            ],
            source_text="A connects to B and C."
        ),
        ExtractedTriple(
            entities=[],
            relationships=[
                Relationship(subject="B", predicate="connects", object="C", confidence=1.0)
            ],
            source_text="B connects to C."
        )
    ]
    
    kg = builder.build(triples)
    
    assert kg.stats["avg_degree"] > 0
    assert kg.stats["max_degree"] >= 2
    assert kg.stats["connected_components"] == 1


