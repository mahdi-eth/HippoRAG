import pytest
import os
from typing import List

from src.rag.pipeline import HippoRAG
from src.models.retrieval import Query


@pytest.fixture
def sample_documents() -> List[str]:
    return [
        "Alice is a software engineer who works at TechCorp.",
        "Bob is a data scientist who works at TechCorp.",
        "Alice and Bob are colleagues.",
        "TechCorp is located in San Francisco.",
        "Charlie is a manager at TechCorp.",
        "Alice reports to Charlie.",
        "San Francisco is in California.",
        "David is a consultant who knows Alice.",
        "David lives in New York.",
        "New York is in New York State."
    ]


@pytest.fixture
def multi_hop_documents() -> List[str]:
    return [
        "Oliver Badman is a politician.",
        "George Rankin is a politician.",
        "Thomas Marwick is a politician.",
        "Oliver Badman knows George Rankin.",
        "George Rankin knows Thomas Marwick.",
        "Cinderella attended the royal ball.",
        "The prince used the lost glass slipper to search the kingdom.",
        "When the slipper fit perfectly, Cinderella was reunited with the prince.",
        "Erik Hort's birthplace is Montebello.",
        "Marina is born in Minsk.",
        "Montebello is a city in California.",
        "Minsk is the capital of Belarus."
    ]


@pytest.fixture
def empty_documents() -> List[str]:
    return []


@pytest.fixture
def hipporag_instance():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        pytest.skip("OPENAI_API_KEY not set")
    
    return HippoRAG(api_key=api_key)


@pytest.fixture
def indexed_hipporag(hipporag_instance, sample_documents):
    hipporag_instance.index(sample_documents)
    return hipporag_instance


