from pypdf import PdfReader
import os

src = "data/atomic_habits.pdf"
out = "data/atomic_habits_raw.txt"

reader = PdfReader(src)
pages = []
for p in reader.pages:
    t = p.extract_text()
    if t:
        pages.append(t)

os.makedirs("data", exist_ok=True)
with open(out, "w", encoding="utf-8") as f:
    f.write("\n\n".join(pages))

print("Wrote:", out, "with", len(pages), "pages' text")
