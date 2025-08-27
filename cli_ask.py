import chromadb
from chromadb.utils import embedding_functions
import ollama

# Paths
PERSIST_DIR = "./chroma_db"

# Embedding function (same as used during indexing)
embedding_func = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")

# Connect to Chroma with embedding function
client = chromadb.PersistentClient(path=PERSIST_DIR)
collection = client.get_or_create_collection(
    name="habits",
    embedding_function=embedding_func
)

def ask_question(question):
    # 1. Retrieve context silently
    results = collection.query(
        query_texts=[question],
        n_results=3
    )
    docs = results["documents"][0]
    context = "\n".join(docs)

    # Show "thinking" instead of messy context
    print("\n🤔 Thinking...\n")

    # 2. Send to TinyLlama (Ollama)
    prompt = f"""Answer the following question using the context below.

Context:
{context}

Question: {question}

Answer in clear, concise bullet points.
"""

    response = ollama.chat(
        model="tinyllama",
        messages=[{"role": "user", "content": prompt}]
    )

    # 3. Print nicely formatted answer
    print("🤖 AI Answer:\n")
    print(response['message']['content'])
    print("\n" + "-"*60)


if __name__ == "__main__":
    while True:
        question = input("\nYour question (or 'exit'): ")
        if question.lower() == "exit":
            break
        ask_question(question)

