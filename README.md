# RAG with LangChain + Claude

A minimal Retrieval-Augmented Generation (RAG) pipeline: load your own PDFs/text files,
chunk and embed them into a local vector store, then answer questions grounded in that
content using Claude via `langchain-anthropic`.

## How it works

```
Documents -> chunk -> embed -> Chroma vector store
                                      |
User question -> embed -> similarity/MMR search
                                      |
                       top-k chunks + question -> Claude -> cited answer
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your-key-here
```

Drop your `.pdf` / `.txt` files into a `docs/` folder, then:

```bash
python ingest.py   # builds ./chroma_db once (re-run when docs change)
python query.py     # interactive Q&A loop
```

## Notes

- Embeddings are computed locally (`sentence-transformers/all-MiniLM-L6-v2`) — no API
  cost for the retrieval side, only for the final generation call to Claude.
- Retrieval uses MMR (Maximal Marginal Relevance) instead of plain similarity search to
  reduce redundant near-duplicate chunks being retrieved together.
- Answers are instructed to cite source numbers and to say "I don't know" rather than
  answer from outside knowledge when the context doesn't contain the answer.
