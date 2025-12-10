import pytest
from src.rag.pipeline import HippoRAG
from src.models.retrieval import Query


def test_indexing(hipporag_instance, sample_documents):
    kg = hipporag_instance.index(sample_documents)
    
    assert len(kg.entities) > 0
    assert len(kg.relationships) > 0
    assert hipporag_instance.graph is not None
    assert hipporag_instance.retriever is not None


def test_retrieval(indexed_hipporag):
    query = Query(text="Who works at TechCorp?")
    
    result = indexed_hipporag.retrieve(query)
    
    assert "retrieval_result" in result
    assert len(result["retrieval_result"].top_nodes) > 0
    assert "seed_nodes" in result


def test_rag_qa(indexed_hipporag):
    query = Query(text="Who works at TechCorp?")
    
    response = indexed_hipporag.rag_qa(query)
    
    assert response.query.text == query.text
    assert len(response.answer) > 0
    assert response.retrieved_context is not None
    assert "TechCorp" in response.answer or "Alice" in response.answer or "Bob" in response.answer


def test_multi_hop_reasoning(hipporag_instance, multi_hop_documents):
    hipporag_instance.index(multi_hop_documents)
    
    query = Query(text="Who knows someone who knows Thomas Marwick?")
    
    response = hipporag_instance.rag_qa(query)
    
    assert len(response.answer) > 0
    assert response.retrieved_context.top_nodes is not None


def test_empty_indexing(hipporag_instance, empty_documents):
    kg = hipporag_instance.index(empty_documents)
    
    assert len(kg.entities) == 0
    assert len(kg.relationships) == 0


def test_stats(indexed_hipporag):
    stats = indexed_hipporag.get_stats()
    
    assert "entities" in stats
    assert "relationships" in stats
    assert stats["entities"] > 0


def test_no_index_error(hipporag_instance):
    query = Query(text="test query")
    
    with pytest.raises(ValueError, match="not indexed"):
        hipporag_instance.retrieve(query)
    
    with pytest.raises(ValueError, match="not indexed"):
        hipporag_instance.rag_qa(query)


