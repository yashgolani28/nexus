# Nexus
**Knowledge retrieval | MVP v0.1**

Index documents in SQLite FTS5, retrieve ranked excerpts with citations and partition by workspace.

## Run locally

```bash
python -m venv .venv
# Activate the environment for your OS.
pip install -r requirements.txt
uvicorn app:app --reload
```

Open http://127.0.0.1:8000/docs for an interactive API. Use `POST /search` with the sample request in `example.json`.

```bash
python -m pytest -q
```

## Scope

Uses lexical retrieval, not embeddings or generation. Workspace is a demo partition, not authentication.

## Next milestones

- Add production-grade identity, observability and secure configuration where applicable.
- Add domain-specific integration and evaluation against representative data.
- Publish a reproducible end-to-end demo and measured results.

Built with Python and FastAPI. All examples use synthetic data.

First ingest a document using `POST /documents`:
```json
{"workspace":"demo","doc_id":"policy","title":"Leave policy","text":"Vacation allowance is twenty days."}
```
Then submit the example search. The returned document ID and excerpt provide traceable evidence.

### Retrieval regression evaluation

`POST /evaluate/retrieval` accepts `{"workspace":"demo","k":5,"cases":[{"query":"vacation","relevant_doc_ids":["policy"]}]}`. Returns per-query recall, hit and reciprocal rank plus macro averages. Results are measured at the top k **chunks**, with recall counting unique relevant documents; repeated chunks cannot inflate recall. Use a labeled dataset to compare retrieval variants before introducing embeddings.
