import json, uuid
from tiktoken import encoding_for_model

ENC = encoding_for_model("gpt2")  # tokeniser for chunk sizing
MAX_TOKENS = 400   # tokens per chunk (tune 300-500)
OVERLAP = 50       # token overlap

with open("data/atomic_habits_raw.txt", "r", encoding="utf-8") as f:
    text = f.read().strip()

# simple sliding window by tokens
tokens = ENC.encode(text)
chunks = []
i = 0
while i < len(tokens):
    chunk_tokens = tokens[i:i+MAX_TOKENS]
    chunk_text = ENC.decode(chunk_tokens)
    chunks.append({"id": str(uuid.uuid4()), "text": chunk_text})
    i += MAX_TOKENS - OVERLAP

out_path = "data/atomic_habits_chunks.jsonl"
with open(out_path, "w", encoding="utf-8") as out:
    for c in chunks:
        out.write(json.dumps(c, ensure_ascii=False) + "\n")

print("Wrote", len(chunks), "chunks to", out_path)
