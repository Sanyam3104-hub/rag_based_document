# rag_api.py
import os
import pickle
import numpy as np
import faiss
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from groq import Groq

load_dotenv()
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise RuntimeError("GROQ_API_KEY not set in environment")

client = Groq(api_key=GROQ_API_KEY)

EMBED_MODEL = "all-MiniLM-L6-v2"
ANSWER_MODEL =  "llama-3.1-8b-instant" # update this to a supported model

embedder = SentenceTransformer(EMBED_MODEL)

INDEX_PATH = "vector.index"
META_PATH = "meta.pkl"

if not os.path.exists(INDEX_PATH) or not os.path.exists(META_PATH):
    raise RuntimeError("Index or meta file not found. Run build_index.py first.")

index = faiss.read_index(INDEX_PATH)
with open(META_PATH, "rb") as f:
    payload = pickle.load(f)
DOCS = payload["docs"]
METAS = payload["meta"]

app = FastAPI()

class Query(BaseModel):
    question: str

def embed_query(text: str):
    # local embedding
    vec = embedder.encode([text], convert_to_numpy=True)
    vec = vec / (np.linalg.norm(vec, axis=1, keepdims=True) + 1e-9)
    return vec

def ask_groq(prompt: str) -> str:
    try:
        resp = client.chat.completions.create(
            model=ANSWER_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.4
        )
        return resp.choices[0].message.content
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Groq API error: {e}")

def is_relevant_score(score, threshold=1.2):
    return score <= threshold      # lower score = more relevant

@app.post("/rag_hybrid")
def rag_hybrid(q: Query):
    question = q.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    q_vec = embed_query(question)  # shape (1, dim)
    distances, indices = index.search(q_vec.astype("float32"), 3)
    best_score = float(distances[0][0])
    chunk_idxs = indices[0].tolist()
    retrieved_chunks = [DOCS[i] for i in chunk_idxs]

    # Decide mode
    if not is_relevant_score(best_score):
        # fallback to general AI
        prompt = f"""
You are a helpful AI assistant.
Answer in 3-5 clear sentences.

Question: {question}

Answer:
"""
        answer = ask_groq(prompt)
        return {"mode": "AI", "answer": answer}

    # PDF mode
    context = "\n\n".join(retrieved_chunks[:3])
    prompt = f"""
You must answer ONLY using the context below.

Context:
{context}

Rules:
- If answer is not present in the context, say exactly: "Not found in document."
- Answer in 2–4 short sentences.

Question:
{question}

Answer:
"""
    answer = ask_groq(prompt)

    return {"mode": "PDF", "answer": answer}
