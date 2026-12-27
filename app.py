import sqlite3, re, os
from contextlib import closing
from fastapi import FastAPI
from pydantic import BaseModel, Field
app=FastAPI(title="Nexus",version="0.1.0")
DB=os.getenv("NEXUS_DB","nexus.db")
def connect():
    db=sqlite3.connect(DB)
    db.row_factory=sqlite3.Row
    db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS chunks USING fts5(workspace UNINDEXED, doc_id UNINDEXED, title UNINDEXED, excerpt)")
    return db
class Document(BaseModel):
    workspace: str=Field(min_length=1,max_length=100)
    doc_id: str=Field(min_length=1,max_length=100)
    title: str=Field(min_length=1,max_length=300)
    text: str=Field(min_length=1,max_length=100_000)
class Search(BaseModel):
    workspace: str=Field(min_length=1,max_length=100)
    query: str=Field(min_length=1,max_length=1000)
    limit: int=Field(default=5,ge=1,le=20)
@app.post("/documents")
def ingest(d:Document):
    words=d.text.split()
    chunks=[" ".join(words[i:i+100]) for i in range(0,len(words),80)]
    with closing(connect()) as db, db:
        db.execute("DELETE FROM chunks WHERE workspace=? AND doc_id=?",(d.workspace,d.doc_id))
        db.executemany("INSERT INTO chunks VALUES(?,?,?,?)",[(d.workspace,d.doc_id,d.title,x) for x in chunks])
    return {"indexed_chunks":len(chunks),"doc_id":d.doc_id}
@app.post("/search")
def search(s:Search):
    tokens=re.findall(r"\w+",s.query)
    if not tokens: return {"evidence":[],"answer":None}
    expression=" OR ".join('"'+t+'"' for t in tokens[:30])
    with closing(connect()) as db:
        rows=db.execute("SELECT rowid,doc_id,title,excerpt,bm25(chunks) AS rank FROM chunks WHERE chunks MATCH ? AND workspace=? ORDER BY rank LIMIT ?",(expression,s.workspace,s.limit)).fetchall()
    evidence=[dict(r) for r in rows]
    return {"evidence":evidence,"answer":evidence[0]["excerpt"] if evidence else None,"method":"extractive"}

class RetrievalCase(BaseModel):
    query: str=Field(min_length=1,max_length=1000)
    relevant_doc_ids: list[str]=Field(min_length=1,max_length=100)

class RetrievalEvaluation(BaseModel):
    workspace: str=Field(min_length=1,max_length=100)
    cases: list[RetrievalCase]=Field(min_length=1,max_length=100)
    k: int=Field(default=5,ge=1,le=20)

@app.post("/evaluate/retrieval")
def evaluate_retrieval(request: RetrievalEvaluation):
    rows=[]
    for case in request.cases:
        evidence=search(Search(workspace=request.workspace,query=case.query,limit=request.k))["evidence"]
        ranked=[item["doc_id"] for item in evidence]
        relevant=set(case.relevant_doc_ids)
        hits=relevant.intersection(ranked)
        first=next((i for i,doc in enumerate(ranked,1) if doc in relevant),None)
        rows.append({"query":case.query,"retrieved_doc_ids":ranked,
                     "recall":len(hits)/len(relevant),"hit":int(bool(hits)),
                     "reciprocal_rank":1/first if first else 0.0})
    return {"k":request.k,"cases":rows,
            "mean_recall":sum(r["recall"] for r in rows)/len(rows),
            "hit_rate":sum(r["hit"] for r in rows)/len(rows),
            "mrr":sum(r["reciprocal_rank"] for r in rows)/len(rows)}
