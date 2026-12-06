# HippoRAG

An independent implementation of [HippoRAG by Jiménez Gutiérrez et al.](https://arxiv.org/abs/2405.14831). It extracts entities and relationships with an LLM, builds a knowledge graph, and retrieves context with embeddings and Personalized PageRank.

## Run the example

Use Python 3.10 or later and uv. Create a local `.env` file with `OPENAI_API_KEY=<your key>` or export the variable in your shell. The example uses the OpenAI API for indexing and answering questions over a small sample corpus.

```bash
uv sync
uv run python -m examples.example_usage
uv run pytest --collect-only
```

The [tests](tests) cover graph building, PageRank, retrieval, and the RAG pipeline. The [example](examples/example_usage.py) demonstrates the flow on sample documents. The paper reports benchmark results for the authors' implementation.
