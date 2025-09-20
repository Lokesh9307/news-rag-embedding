from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import os, json

from typing import List

app = FastAPI()

MODEL_NAME = os.environ.get("EMBED_MODEL", "all-MiniLM-L6-v2")
model = SentenceTransformer(MODEL_NAME)

# ---- Paths for persistence ----
INDEX_FILE = "faiss_index.bin"
DOC_STORE_FILE = "doc_store.json"
ID_MAP_FILE = "id_map.json"

DIM = model.get_sentence_embedding_dimension()
index = faiss.IndexFlatIP(DIM)  # cosine similarity (normalize vectors)
doc_store = {}
id_map = []


def normalize(vecs: np.ndarray):
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


def save_state():
    """Save FAISS index, doc_store, and id_map."""
    faiss.write_index(index, INDEX_FILE)
    with open(DOC_STORE_FILE, "w", encoding="utf-8") as f:
        json.dump(doc_store, f)
    with open(ID_MAP_FILE, "w", encoding="utf-8") as f:
        json.dump(id_map, f)


def load_state():
    """Load FAISS index, doc_store, and id_map if available."""
    global index, doc_store, id_map
    if os.path.exists(INDEX_FILE):
        index = faiss.read_index(INDEX_FILE)
    if os.path.exists(DOC_STORE_FILE):
        with open(DOC_STORE_FILE, "r", encoding="utf-8") as f:
            doc_store = json.load(f)
    if os.path.exists(ID_MAP_FILE):
        with open(ID_MAP_FILE, "r", encoding="utf-8") as f:
            id_map = json.load(f)


# Try loading existing state on startup
load_state()


# ----------- API Models -----------
class EmbeddingRequest(BaseModel):
    texts: List[str]


@app.post("/embeddings")
def get_embeddings(payload: EmbeddingRequest):
    texts = payload.texts
    embs = model.encode(texts, show_progress_bar=False)
    embs = normalize(np.array(embs))
    return {"embeddings": embs.tolist()}


class Doc(BaseModel):
    id: str
    title: str = ""
    text: str
    source: str = ""


@app.post("/upsert")
def upsert_docs(docs: List[Doc]):
    global index, id_map, doc_store

    vecs = []
    for d in docs:
        vec = model.encode(d.text)
        vec = normalize(np.array([vec]))[0]
        vecs.append(vec)

        doc_store[d.id] = {"title": d.title, "text": d.text, "source": d.source}
        id_map.append(d.id)

    index.add(np.array(vecs, dtype="float32"))
    save_state()  # persist after each upsert
    return {"ok": True, "count": len(docs)}


class SearchRequest(BaseModel):
    vector: List[float]
    top_k: int = 3


@app.post("/search")
def search_docs(req: SearchRequest):
    vec = normalize(np.array([req.vector], dtype="float32"))
    D, I = index.search(vec, req.top_k)

    results = []
    for score, idx in zip(D[0], I[0]):
        if idx == -1 or idx >= len(id_map):
            continue
        doc_id = id_map[idx]
        payload = doc_store.get(doc_id, {})
        results.append({"id": doc_id, "score": float(score), "payload": payload})
    return {"hits": results}


@app.get("/health")
def health_check():
    return {"status": "ok"}
