from fastapi.testclient import TestClient
import app
def test_retrieval_and_partition(tmp_path,monkeypatch):
 monkeypatch.setattr(app,"DB",str(tmp_path/"test.db"))
 c=TestClient(app.app)
 doc={"workspace":"a","doc_id":"d","title":"Policy","text":"Vacation allowance is twenty days"}
 assert c.post("/documents",json=doc).json()["indexed_chunks"]==1
 r=c.post("/search",json={"workspace":"a","query":"vacation"}).json()
 assert r["evidence"][0]["doc_id"]=="d"
 assert not c.post("/search",json={"workspace":"b","query":"vacation"}).json()["evidence"]
 doc["text"]="Remote allowance"
 c.post("/documents",json=doc)
 assert not c.post("/search",json={"workspace":"a","query":"vacation"}).json()["evidence"]

def test_retrieval_evaluation(tmp_path,monkeypatch):
 monkeypatch.setattr(app,"DB",str(tmp_path/"eval.db"))
 c=TestClient(app.app)
 for workspace,doc_id in [("a","target"),("b","private")]:
  c.post("/documents",json={"workspace":workspace,"doc_id":doc_id,"title":"Policy","text":"Vacation allowance"})
 r=c.post("/evaluate/retrieval",json={"workspace":"a","k":3,"cases":[{"query":"vacation","relevant_doc_ids":["target","private"]},{"query":"unmatched","relevant_doc_ids":["target"]}]}).json()
 assert r["cases"][0]["retrieved_doc_ids"]==["target"]
 assert r["mean_recall"]==0.25 and r["hit_rate"]==0.5 and r["mrr"]==0.5

def test_hybrid_vectors_and_replacement(tmp_path,monkeypatch):
 monkeypatch.setattr(app,"DB",str(tmp_path/"hybrid.db"))
 c=TestClient(app.app)
 doc={"workspace":"a","doc_id":"a1","title":"Policy","text":"Annual leave","embedding_model":"demo","embeddings":[[1,0]]}
 assert c.post("/documents",json=doc).status_code==200
 assert c.post("/documents",json={**doc,"workspace":"b","doc_id":"secret"}).status_code==200
 q={"workspace":"a","query":"vacation","embedding_model":"demo","embedding":[1,0]}
 r=c.post("/search",json=q).json()
 assert r["method"]=="hybrid_rrf" and [x["doc_id"] for x in r["evidence"]]==["a1"]
 assert c.post("/search",json={**q,"embedding":[1,0,0]}).status_code==422
 assert c.post("/documents",json={**doc,"embeddings":[[0,0]]}).status_code==422
 assert c.post("/documents",json={k:v for k,v in doc.items() if k not in ("embedding_model","embeddings")}).status_code==200
 assert c.post("/search",json=q).json()["evidence"]==[]

def test_hybrid_comparison(tmp_path,monkeypatch):
 monkeypatch.setattr(app,"DB",str(tmp_path/"compare.db"))
 c=TestClient(app.app)
 doc={"workspace":"a","doc_id":"target","title":"Policy","text":"Annual leave","embedding_model":"demo","embeddings":[[1,0]]}
 assert c.post("/documents",json=doc).status_code==200
 data={"workspace":"a","embedding_model":"demo","k":1,"cases":[{"query":"vacation","relevant_doc_ids":["target"],"embedding":[1,0]}]}
 r=c.post("/evaluate/compare",json=data).json()
 assert r["lexical"]["mean_recall"]==0 and r["hybrid"]["mean_recall"]==1
 assert r["delta"]["mrr"]==1
 data["cases"][0].pop("embedding")
 assert c.post("/evaluate/compare",json=data).status_code==422

def test_delete_document_clears_vectors_only_in_workspace(tmp_path,monkeypatch):
 monkeypatch.setattr(app,"DB",str(tmp_path/"delete.db"))
 c=TestClient(app.app)
 doc={"workspace":"a","doc_id":"d","title":"Policy","text":"Annual leave","embedding_model":"demo","embeddings":[[1,0]]}
 for workspace in ("a","b"):
  assert c.post("/documents",json={**doc,"workspace":workspace}).status_code==200
 assert c.post("/documents",json={**doc,"text":"  "}).status_code==422
 assert c.delete("/documents/a/d").json()["deleted_chunks"]==1
 assert c.delete("/documents/a/d").status_code==404
 q={"query":"leave","embedding_model":"demo","embedding":[1,0]}
 assert not c.post("/search",json={**q,"workspace":"a"}).json()["evidence"]
 assert c.post("/search",json={**q,"workspace":"b"}).json()["evidence"]
 with app.closing(app.connect()) as db:
  assert db.execute("SELECT count(*) FROM vectors").fetchone()[0]==1

def test_local_hash_hybrid_search_and_comparison(tmp_path,monkeypatch):
 monkeypatch.setattr(app,"DB",str(tmp_path/"local.db"))
 c=TestClient(app.app)
 doc={"workspace":"a","doc_id":"target","title":"Policy","text":"Reimbursement","embedding_model":"local-hash-v1"}
 assert c.post("/documents",json=doc).status_code==200
 assert c.post("/documents",json={**doc,"embeddings":[[1,0]]}).status_code==422
 assert c.post("/documents",json={**doc,"workspace":"b","doc_id":"hidden"}).status_code==200
 q={"workspace":"a","query":"Reimbursment","embedding_model":"local-hash-v1"}
 r=c.post("/search",json=q).json()
 assert r["method"]=="hybrid_rrf" and [x["doc_id"] for x in r["evidence"]]==["target"]
 assert c.post("/search",json={**q,"embedding":[1,0]}).status_code==422
 result=c.post("/evaluate/compare",json={"workspace":"a","embedding_model":"local-hash-v1","cases":[{"query":"Reimbursment","relevant_doc_ids":["target"]}]}).json()
 assert result["lexical"]["mean_recall"]==0 and result["hybrid"]["mean_recall"]==1
 assert app.local_embedding("ABC")==app.local_embedding("abc")

def test_search_filter_applies_to_both_rankers_and_eval(tmp_path,monkeypatch):
 monkeypatch.setattr(app,"DB",str(tmp_path/"scope.db"))
 c=TestClient(app.app)
 for workspace,doc in (("a","target"),("a","other"),("b","target")):
  assert c.post("/documents",json={"workspace":workspace,"doc_id":doc,"title":doc,"text":"annual leave","embedding_model":"local-hash-v1"}).status_code==200
 q={"workspace":"a","query":"leave","doc_ids":["target"]}
 for model in ({},{"embedding_model":"local-hash-v1"}):
  r=c.post("/search",json={**q,**model}).json()
  assert [x["doc_id"] for x in r["evidence"]]==["target"]
 r=c.post("/evaluate/compare",json={"workspace":"a","embedding_model":"local-hash-v1","cases":[{"query":"leave","doc_ids":["other"],"relevant_doc_ids":["target"]}]}).json()
 assert r["hybrid"]["mean_recall"]==r["lexical"]["mean_recall"]==0

def test_dimension_guard_preserves_previous_document(tmp_path,monkeypatch):
 monkeypatch.setattr(app,"DB",str(tmp_path/"dims.db"))
 c=TestClient(app.app)
 base={"workspace":"a","doc_id":"first","title":"One","text":"alpha","embedding_model":"m","embeddings":[[1,0]]}
 assert c.post("/documents",json=base).status_code==200
 assert c.post("/documents",json={**base,"doc_id":"second","text":"beta","embeddings":[[1,0,0]]}).status_code==422
 assert c.post("/documents",json={**base,"workspace":"b","embeddings":[[1,0,0]]}).status_code==200
 assert c.post("/documents",json={**base,"doc_id":"second"}).status_code==200
 assert c.post("/documents",json={**base,"text":"changed","embeddings":[[1,0,0]]}).status_code==422
 r=c.post("/search",json={"workspace":"a","query":"alpha","embedding_model":"m","embedding":[1,0]}).json()
 assert {x["doc_id"] for x in r["evidence"]}=={"first","second"}

def test_document_inventory_keyset_and_workspace_scope(tmp_path,monkeypatch):
 monkeypatch.setattr(app,"DB",str(tmp_path/"inventory.db"))
 c=TestClient(app.app)
 for workspace,doc in (("a","b"),("a","a"),("b","secret"),("a","c")):
  assert c.post("/documents",json={"workspace":workspace,"doc_id":doc,"title":doc,"text":"test data","embedding_model":"local-hash-v1"}).status_code==200
 r=c.get("/documents/a",params={"limit":2}).json()
 assert [x["doc_id"] for x in r["documents"]]==["a","b"]
 assert r["documents"][0]["embedded_chunks"]==1 and r["next_after"]=="b"
 r=c.get("/documents/a",params={"limit":2,"after":"b"}).json()
 assert [x["doc_id"] for x in r["documents"]]==["c"] and r["next_after"] is None
 assert c.get("/documents/a",params={"limit":0}).status_code==422

def test_search_reads_one_snapshot(monkeypatch,tmp_path):
    import app as module
    monkeypatch.setattr(module,"DB",str(tmp_path/"snapshot.db"))
    module.ingest(module.Document(workspace="w",doc_id="a",title="a",text="alpha",embedding_model=module.LOCAL_MODEL))
    original=module.connect
    statements=[]
    def traced():
        db=original()
        db.set_trace_callback(statements.append)
        return db
    monkeypatch.setattr(module,"connect",traced)
    result=module.search(module.Search(workspace="w",query="alpha",embedding_model=module.LOCAL_MODEL))
    assert result["evidence"][0]["doc_id"]=="a"
    assert statements[0]=="BEGIN"
    assert any("bm25" in x for x in statements) and any("JOIN vectors" in x for x in statements)

