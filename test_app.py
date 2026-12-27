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
