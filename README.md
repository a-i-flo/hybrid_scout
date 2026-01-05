# Hybrid Scout

Hybrid Scout is a small Python library + scripts for **hybrid document search**:

- Ingests PDF documents
- Chunks them into text segments
- Creates **semantic embeddings** via AWS Bedrock
- Indexes those chunks into **OpenSearch** with:
  - a `knn_vector` field for semantic search
  - a `text` field for keyword/BM25 search
- Exposes a **hybrid search engine** that lets you blend:
  - semantic similarity
  - keyword/BM25 relevance  
  using a `semantic_weight` 

The hybrid approach is controlled with a `semantic_weight` parameter:

- `1.0` - semantic-only
- `0.0` - keyword-only
- `0.5` - balanced hybrid

The goal is to keep the core hybrid search logic **backend-agnostic**, so you anyone can plug in other vector stores or embedding providers.

---

## Project layout

From the project root:

```text
hybrid_search/
├── hybrid_scout/
│   ├── __init__.py
│   ├── engine.py              # Core hybrid search engine + OpenSearch backends
│   ├── ingestion_pipeline.py  # PDF → chunks → embeddings → OpenSearch
│   ├── settings.py            # Configuration (reads from .env)
│   └── search_example.py      # Example script to run hybrid search
└── README.md
```

## Requirements

- Python: 3.10+ (ideally)

- Docker: to run OpenSearch (or other vector store) locally


Curently it setup for using Opensearch and Bedrock 

How to run locally:

First run the Makefile and activate environment

```
make
source ./hybrid_search_env/bin/activate
```

Then create an Opensearch instance
```docker compose up -d```


The add PDFs to `hybrid_scout/PDF` folder or use one of the 3 available for testing. To specify which PDF change the name in  

Run the ingestion pipeline

```
python ingestion_pipeline.py
```