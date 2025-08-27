# index_to_chroma.py
import os
import chromadb
from chromadb.utils import embedding_functions
from langchain.text_splitter import RecursiveCharacterTextSplitter
from PyPDF2 import PdfReader
from tqdm import tqdm

# Paths
PDF_PATH = "./data/atomic_habits.pdf"
PERSIST_DIR = "./chroma_db"

# Ensure folder exists
os.makedirs(PERSIST_DIR, exist_ok=True)

# Setup embedding function (MiniLM)
embedding_func = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

# Start Chroma client
client = chromadb.PersistentClient(path=PERSIST_DIR)

# Create (or overwrite) collection
if "habits" in [c.name for c in client.list_collections()]:
    client.delete_collection("habits")

collection = client.create_collection("habits", embedding_function=embedding_func)

# Read PDF
reader = PdfReader(PDF_PATH)
text = ""
for page in reader.pages:
    text += page.extract_text() or ""

# Split text into chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_text(text)

print(f"Total chunks: {len(chunks)}")

# Insert chunks
for i in tqdm(range(0, len(chunks), 50), desc="Indexing"):
    batch = chunks[i:i+50]
    collection.add(
        documents=batch,
        ids=[f"doc_{i+j}" for j in range(len(batch))]
    )

print(f"✅ Indexed {collection.count()} chunks into ChromaDB at {PERSIST_DIR}")

