# HippoRAG

Implementation of HippoRAG architecture for retrieval-augmented generation using knowledge graphs and Personalized PageRank based on the [paper](https://arxiv.org/abs/2405.14831).

## Features

- LLM-based Open Information Extraction (OpenIE) for knowledge graph construction
- Personalized PageRank for graph-based retrieval
- Hybrid retrieval combining graph traversal and semantic embeddings
- Comprehensive logging and error handling
- Production-ready with optimizations

## Installation

```bash
uv sync
```

## Configuration

Copy `.env.example` to `.env` and set your OpenAI API key:

```bash
cp .env.example .env
```

## Usage

See `examples/example_usage.py` for detailed usage examples.

## Testing

```bash
uv run pytest
```
