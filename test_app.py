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
