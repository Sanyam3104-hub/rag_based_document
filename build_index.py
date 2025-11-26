import os
import pickle
import faiss
from sentence_transformers import SentenceTransformer
from utils import extract_text_from_pdf, chunk_text

DATA_DIR = "data"
INDEX_PATH = "vector.index"
META_PATH = "meta.pkl"

model = SentenceTransformer("all-MiniLM-L6-v2")

docs = []
meta = []

for file in os.listdir(DATA_DIR):
    if not file.endswith(".pdf"):
        continue

    print("Reading:", file)
    text = extract_text_from_pdf(os.path.join(DATA_DIR, file))

    if not text.strip():
        print("Skipping empty file")
        continue

    chunks = chunk_text(text)
    chunks = chunks[:80]

    for i, chunk in enumerate(chunks):
        docs.append(chunk)
        meta.append({"file": file, "chunk_id": i})

print("Total chunks:", len(docs))

embeddings = model.encode(docs)
index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings)

faiss.write_index(index, INDEX_PATH)

with open(META_PATH, "wb") as f:
    pickle.dump({"docs": docs, "meta": meta}, f)

print("✅ Index built successfully!")
