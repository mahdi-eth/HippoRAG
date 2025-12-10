import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.rag.pipeline import HippoRAG
from src.models.retrieval import Query


def main():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Error: OPENAI_API_KEY environment variable not set")
        print("Please set it in your .env file or environment")
        return
    
    print("=" * 80)
    print("HippoRAG Example Usage")
    print("=" * 80)
    print()
    
    hipporag = HippoRAG(api_key=api_key)
    
    documents = [
        "Alice is a software engineer who works at TechCorp.",
        "Bob is a data scientist who works at TechCorp.",
        "Alice and Bob are colleagues.",
        "TechCorp is located in San Francisco.",
        "Charlie is a manager at TechCorp.",
        "Alice reports to Charlie.",
        "San Francisco is in California.",
        "David is a consultant who knows Alice.",
        "David lives in New York.",
        "New York is in New York State.",
        "Eve is a designer who works at TechCorp.",
        "Eve knows Bob from college."
    ]
    
    print("Indexing documents...")
    print(f"Total documents: {len(documents)}")
    print()
    
    kg = hipporag.index(documents)
    
    print(f"Knowledge Graph Statistics:")
    print(f"  - Entities: {len(kg.entities)}")
    print(f"  - Relationships: {len(kg.relationships)}")
    print(f"  - Graph Nodes: {hipporag.graph.number_of_nodes()}")
    print(f"  - Graph Edges: {hipporag.graph.number_of_edges()}")
    print(f"  - Average Degree: {kg.stats.get('avg_degree', 0):.2f}")
    print(f"  - Connected Components: {kg.stats.get('connected_components', 0)}")
    print()
    print("=" * 80)
    print()
    
    queries = [
        "Who works at TechCorp?",
        "Where is TechCorp located?",
        "Who does Alice report to?",
        "What is the relationship between Alice and Bob?",
        "Where does David live?",
        "Who knows someone who works at TechCorp?"
    ]
    
    for i, query_text in enumerate(queries, 1):
        print(f"Query {i}: {query_text}")
        print("-" * 80)
        
        query = Query(text=query_text)
        
        print("Retrieving relevant information...")
        retrieval_data = hipporag.retrieve(query)
        retrieval_result = retrieval_data["retrieval_result"]
        
        print(f"Retrieved {len(retrieval_result.top_nodes)} top nodes:")
        for j, node in enumerate(retrieval_result.top_nodes[:5], 1):
            print(f"  {j}. {node.entity_name} (PPR: {node.ppr_score:.4f}, "
                  f"Combined: {node.combined_score:.4f})")
        
        print()
        print("Generating answer...")
        response = hipporag.rag_qa(query)
        
        print(f"Answer: {response.answer}")
        print()
        print(f"Context used ({len(response.retrieved_context.context_text)} chars):")
        print(response.retrieved_context.context_text[:200] + "..." if len(response.retrieved_context.context_text) > 200 else response.retrieved_context.context_text)
        print()
        print("=" * 80)
        print()


if __name__ == "__main__":
    main()


