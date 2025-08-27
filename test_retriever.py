from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings

PERSIST_DIR = "./chroma_db"
client = chromadb.PersistentClient(path=PERSIST_DIR)
collection = client.get_collection("atomic_habits")

embed_model = SentenceTransformer("all-MiniLM-L6-v2")

q = input("Ask a test question: ").strip()
q_emb = embed_model.encode([q])[0]
results = collection.query(query_embeddings=[q_emb], n_results=3, include=["documents","metadatas","distances"])
for i, doc in enumerate(results['documents'][0]):
    print(f"\n--- RESULT {i+1} (score {results['distances'][0][i]:.4f}) ---\n{doc[:1000]}\n")
