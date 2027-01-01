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

Uses lexical retrieval by default plus optional client-supplied embeddings and reciprocal rank fusion (RRF). No model downloads, embedding generation or answer generation. Workspace is a demo partition, not authentication.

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

### Hybrid retrieval
Pass `embedding_model` and `embeddings` with a document, one vector per existing 100-word chunk (80-word stride). Pass the same model identifier and a query `embedding` to `POST /search`. Vectors are normalized and matched by cosine similarity inside the workspace, then fused with BM25 using reciprocal rank fusion. Exact search is capped at 10,000 vector chunks; this is not an ANN index. Replacing a document removes its old vectors. Client code must generate consistent model embeddings; the API does not generate them. The existing evaluation endpoint still measures lexical search.

`POST /evaluate/compare` evaluates lexical and hybrid rankings over the same labeled queries. Supply the search workspace, k, embedding_model and an embedding for every case. The response contains paired per-query document IDs and changes in recall and reciprocal rank, plus aggregate results. This enables comparing retrieval configurations without asserting quality improvements on unlabeled data.

Delete an indexed document with `DELETE /documents/{workspace}/{doc_id}`. Both lexical chunks and attached vectors are removed atomically; other workspaces are unaffected. Blank replacement text is rejected before changing the index.

For an offline hybrid retrieval baseline, use `embedding_model: "local-hash-v1"` on document ingestion, search, and retrieval comparisons without supplying embedding arrays. Nexus generates deterministic 512-dimensional signed word and character features to help match spelling variants. This is not a learned semantic model; use supplied embeddings for semantic search. The comparison endpoint evaluates both lexical and local hybrid retrieval on the same cases.

Search and retrieval-evaluation cases accept optional `doc_ids` (1–100 IDs). The pre-ranking allowlist restricts both lexical and vector candidates within the specified workspace; it is a retrieval filter, not authentication.

Ingestion checks the vector dimension against existing documents using the same model in the same workspace, inside the replacement transaction. Invalid replacements leave the previous index intact; isolated workspaces may use different dimensions.

`GET /documents/{workspace}?limit=20&after=...` lists document IDs, titles, chunk counts, embedded counts and embedding model without returning document text. The stable ID cursor `next_after` supports inventory pagination inside a workspace; workspace identifiers are not authentication.
