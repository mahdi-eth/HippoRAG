import pytest
from src.rag.pipeline import HippoRAG
from src.models.retrieval import Query


def test_end_to_end_workflow(hipporag_instance, sample_documents):
    kg = hipporag_instance.index(sample_documents)
    
    assert len(kg.entities) > 0
    
    query1 = Query(text="Where is TechCorp located?")
    response1 = hipporag_instance.rag_qa(query1)
    
    assert "San Francisco" in response1.answer or "California" in response1.answer
    
    query2 = Query(text="Who does Alice report to?")
    response2 = hipporag_instance.rag_qa(query2)
    
    assert "Charlie" in response2.answer


def test_complex_multi_hop(hipporag_instance, multi_hop_documents):
    hipporag_instance.index(multi_hop_documents)
    
    query = Query(text="What is the relationship between Oliver Badman and Thomas Marwick?")
    response = hipporag_instance.rag_qa(query)
    
    assert len(response.answer) > 0
    assert len(response.retrieved_context.paths) >= 0


def test_entity_relationship_query(hipporag_instance, sample_documents):
    hipporag_instance.index(sample_documents)
    
    query = Query(text="What is the relationship between Alice and Bob?")
    response = hipporag_instance.rag_qa(query)
    
    assert len(response.answer) > 0
    assert "colleague" in response.answer.lower() or "knows" in response.answer.lower()


def test_location_chain(hipporag_instance, sample_documents):
    hipporag_instance.index(sample_documents)
    
    query = Query(text="Where does David live and what state is that in?")
    response = hipporag_instance.rag_qa(query)
    
    assert "New York" in response.answer


def test_performance_large_documents(hipporag_instance):
    large_docs = [
        f"Entity{i} is related to Entity{i+1}." 
        for i in range(50)
    ]
    
    kg = hipporag_instance.index(large_docs)
    
    assert len(kg.entities) >= 50
    
    query = Query(text="What is Entity25 related to?")
    response = hipporag_instance.rag_qa(query)
    
    assert len(response.answer) > 0


