import sqlite3, re, os, json, math, hashlib
from contextlib import closing
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
app=FastAPI(title="Nexus",version="0.1.0")
DB=os.getenv("NEXUS_DB","nexus.db")
def connect():
    db=sqlite3.connect(DB)
    db.row_factory=sqlite3.Row
    db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS chunks USING fts5(workspace UNINDEXED, doc_id UNINDEXED, title UNINDEXED, excerpt)")
    db.execute("CREATE TABLE IF NOT EXISTS vectors (chunk_id INTEGER PRIMARY KEY, model TEXT NOT NULL, vector TEXT NOT NULL)")
    return db
class Document(BaseModel):
    workspace: str=Field(min_length=1,max_length=100)
    doc_id: str=Field(min_length=1,max_length=100)
    title: str=Field(min_length=1,max_length=300)
    text: str=Field(min_length=1,max_length=100_000)
    embedding_model: str | None=Field(default=None,max_length=100)
    embeddings: list[list[float]] | None=Field(default=None,max_length=1250)

class Search(BaseModel):
    workspace: str=Field(min_length=1,max_length=100)
    query: str=Field(min_length=1,max_length=1000)
    limit: int=Field(default=5,ge=1,le=20)
    doc_ids: list[str] | None=Field(default=None,min_length=1,max_length=100)
    embedding_model: str | None=Field(default=None,max_length=100)
    embedding: list[float] | None=Field(default=None,max_length=2048)

def unit_vector(values):
    if not 1 <= len(values) <= 2048 or not all(math.isfinite(x) for x in values):
        raise HTTPException(422,"Invalid embedding")
    norm=math.hypot(*values)
    if not norm or not math.isfinite(norm):
        raise HTTPException(422,"Invalid embedding norm")
    return [x/norm for x in values]

LOCAL_MODEL = "local-hash-v1"

def local_embedding(text):
    """Deterministic word/character features, not a learned semantic model."""
    values=[0.0]*512
    for token in re.findall(r"\w+",text.casefold()):
        padded="^"+token+"$"
        features=[("w:"+token,2.0)]+[("c:"+padded[i:i+3],1.0) for i in range(len(padded)-2)]
        for feature,weight in features:
            key=int.from_bytes(hashlib.blake2b(feature.encode(),digest_size=8).digest(),"big")
            values[key%len(values)]+=weight if key & 512 else -weight
    return unit_vector(values)

@app.post("/documents")
def ingest(d:Document):
    words=d.text.split()
    if not words:
        raise HTTPException(422,"Document has no indexable text")
    chunks=[" ".join(words[i:i+100]) for i in range(0,len(words),80)]
    if d.embedding_model == LOCAL_MODEL:
        if d.embeddings is not None:
            raise HTTPException(422,"Local model generates its own embeddings")
        vectors=[local_embedding(chunk) for chunk in chunks]
    elif (d.embeddings is None) != (d.embedding_model is None):
        raise HTTPException(422,"Supply embeddings and model together")
    else:
        vectors=None
    if d.embeddings is not None:
        if not d.embedding_model.strip() or len(d.embeddings)!=len(chunks):
            raise HTTPException(422,"One embedding per chunk is required")
        vectors=[unit_vector(v) for v in d.embeddings]
        if len({len(v) for v in vectors})!=1:
            raise HTTPException(422,"Embedding dimension mismatch")
    with closing(connect()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        if vectors:
            dimensions=db.execute("SELECT DISTINCT json_array_length(v.vector) FROM vectors v JOIN chunks c ON c.rowid=v.chunk_id WHERE c.workspace=? AND c.doc_id!=? AND v.model=?",(d.workspace,d.doc_id,d.embedding_model)).fetchall()
            if any(row[0]!=len(vectors[0]) for row in dimensions):
                raise HTTPException(422,"Embedding dimension conflicts with existing workspace model")
        db.execute("DELETE FROM vectors WHERE chunk_id IN (SELECT rowid FROM chunks WHERE workspace=? AND doc_id=?)",(d.workspace,d.doc_id))
        db.execute("DELETE FROM chunks WHERE workspace=? AND doc_id=?",(d.workspace,d.doc_id))
        for i,chunk in enumerate(chunks):
            cursor=db.execute("INSERT INTO chunks VALUES(?,?,?,?)",(d.workspace,d.doc_id,d.title,chunk))
            if vectors is not None:
                db.execute("INSERT INTO vectors VALUES(?,?,?)",(cursor.lastrowid,d.embedding_model,json.dumps(vectors[i])))
    return {"indexed_chunks":len(chunks),"doc_id":d.doc_id}
@app.delete("/documents/{workspace}/{doc_id}")
def delete_document(workspace: str, doc_id: str):
    with closing(connect()) as db, db:
        db.execute("DELETE FROM vectors WHERE chunk_id IN (SELECT rowid FROM chunks WHERE workspace=? AND doc_id=?)",(workspace,doc_id))
        deleted=db.execute("DELETE FROM chunks WHERE workspace=? AND doc_id=?",(workspace,doc_id)).rowcount
        if not deleted:
            raise HTTPException(404,"Document not found")
    return {"deleted_chunks":deleted,"doc_id":doc_id}

@app.post("/search")
def search(s:Search):
    if s.embedding_model == LOCAL_MODEL:
        if s.embedding is not None:
            raise HTTPException(422,"Local model generates its own embeddings")
        q=local_embedding(s.query)
    else:
        if (s.embedding is None) != (s.embedding_model is None):
            raise HTTPException(422,"Supply query embedding and model together")
        q=unit_vector(s.embedding) if s.embedding is not None else None
    if q is not None and not s.embedding_model.strip():
        raise HTTPException(422,"Embedding model is empty")
    tokens=re.findall(r"\w+",s.query)
    expression=" OR ".join('"'+t+'"' for t in tokens[:30])
    filters=""
    params=[]
    if s.doc_ids is not None:
        filters=" AND doc_id IN ("+",".join("?" for _ in s.doc_ids)+")"
        params=s.doc_ids
    with closing(connect()) as db:
        # Both retrieval channels must observe the same committed snapshot.
        db.execute("BEGIN")
        lexical=[dict(r) for r in db.execute("SELECT rowid,doc_id,title,excerpt,bm25(chunks) AS rank FROM chunks WHERE chunks MATCH ? AND workspace=?"+filters+" ORDER BY rank,rowid LIMIT ?",(expression,s.workspace,*params,max(s.limit,50) if q is not None else s.limit)).fetchall()] if tokens else []
        if q is None:
            return {"evidence":lexical,"answer":lexical[0]["excerpt"] if lexical else None,"method":"extractive"}
        candidates=db.execute("SELECT c.rowid,c.doc_id,c.title,c.excerpt,v.vector FROM chunks c JOIN vectors v ON c.rowid=v.chunk_id WHERE c.workspace=? AND v.model=?"+filters+" LIMIT 10001",(s.workspace,s.embedding_model,*params)).fetchall()
        if len(candidates)>10000:
            raise HTTPException(422,"Exact vector scan exceeds 10000 chunks")
        vector_rank=[]
        for row in candidates:
            item=dict(row);v=json.loads(item.pop("vector"))
            if len(v)!=len(q):
                raise HTTPException(422,"Embedding dimension mismatch for model")
            score=sum(a*b for a,b in zip(q,v))
            if score>0:
                item["cosine"]=score;vector_rank.append(item)
        vector_rank.sort(key=lambda x:(-x["cosine"],x["rowid"]))
        fused={};scores={}
        for ranked in (lexical,vector_rank[:50]):
            for rank,item in enumerate(ranked,1):
                key=item["rowid"]
                fused.setdefault(key,{}).update(item)
                scores[key]=scores.get(key,0)+1/(60+rank)
        evidence=[{**fused[k],"rrf_score":scores[k]} for k in sorted(scores,key=lambda k:(-scores[k],k))[:s.limit]]
        return {"evidence":evidence,"answer":evidence[0]["excerpt"] if evidence else None,"method":"hybrid_rrf"}

class RetrievalCase(BaseModel):
    query: str=Field(min_length=1,max_length=1000)
    relevant_doc_ids: list[str]=Field(min_length=1,max_length=100)
    doc_ids: list[str] | None=Field(default=None,min_length=1,max_length=100)
    embedding: list[float] | None=Field(default=None,max_length=2048)

class RetrievalEvaluation(BaseModel):
    workspace: str=Field(min_length=1,max_length=100)
    cases: list[RetrievalCase]=Field(min_length=1,max_length=100)
    k: int=Field(default=5,ge=1,le=20)

@app.post("/evaluate/retrieval")
def evaluate_retrieval(request: RetrievalEvaluation):
    rows=[]
    for case in request.cases:
        evidence=search(Search(workspace=request.workspace,query=case.query,limit=request.k,doc_ids=case.doc_ids))["evidence"]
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

class RetrievalComparison(RetrievalEvaluation):
    embedding_model: str=Field(min_length=1,max_length=100)

@app.post("/evaluate/compare")
def compare_retrieval(request: RetrievalComparison):
    if request.embedding_model != LOCAL_MODEL and any(case.embedding is None for case in request.cases):
        raise HTTPException(422,"All comparison cases require an embedding")
    baseline=evaluate_retrieval(request)
    rows=[]
    for case,original in zip(request.cases,baseline["cases"]):
        evidence=search(Search(workspace=request.workspace,query=case.query,limit=request.k,doc_ids=case.doc_ids,
                               embedding_model=request.embedding_model,embedding=case.embedding))["evidence"]
        ranked=[item["doc_id"] for item in evidence]
        relevant=set(case.relevant_doc_ids)
        hits=relevant.intersection(ranked)
        first=next((i for i,doc in enumerate(ranked,1) if doc in relevant),None)
        recall=len(hits)/len(relevant)
        rr=1/first if first else 0.0
        rows.append({"query":case.query,"lexical":original["retrieved_doc_ids"],"hybrid":ranked,
                     "hybrid_recall":recall,"hybrid_hit":int(bool(hits)),"hybrid_rr":rr,
                     "delta_recall":recall-original["recall"],"delta_rr":rr-original["reciprocal_rank"]})
    avg=lambda key:sum(r[key] for r in rows)/len(rows)
    return {"k":request.k,"cases":rows,
            "lexical":{"mean_recall":baseline["mean_recall"],"hit_rate":baseline["hit_rate"],"mrr":baseline["mrr"]},
            "hybrid":{"mean_recall":avg("hybrid_recall"),"hit_rate":avg("hybrid_hit"),"mrr":avg("hybrid_rr")},
            "delta":{"mean_recall":avg("delta_recall"),"mrr":avg("delta_rr")}}

@app.get("/documents/{workspace}")
def list_documents(workspace:str,limit:int=Query(20,ge=1,le=100),after:str|None=Query(None,max_length=100)):
    with closing(connect()) as db:
        rows=db.execute("""SELECT c.doc_id, min(c.title) AS title, count(*) AS chunk_count,
            count(v.chunk_id) AS embedded_chunks, min(v.model) AS embedding_model
            FROM chunks c LEFT JOIN vectors v ON c.rowid=v.chunk_id
            WHERE c.workspace=? AND (? IS NULL OR c.doc_id>?)
            GROUP BY c.doc_id ORDER BY c.doc_id LIMIT ?""",(workspace,after,after,limit+1)).fetchall()
    documents=[dict(r) for r in rows[:limit]]
    return {"documents":documents,"next_after":documents[-1]["doc_id"] if len(rows)>limit else None}

