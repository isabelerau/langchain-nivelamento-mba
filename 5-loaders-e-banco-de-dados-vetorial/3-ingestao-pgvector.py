import os
from pathlib import Path
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from langchain_postgres import PGVector

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

for k in ["GOOGLE_API_KEY", "PGVECTOR_URL", "PGVECTOR_COLLECTION"]:
    if not os.getenv(k):
        raise RuntimeError(f"Environment variable {k} is not set")

current_dir = Path(__file__).parent
pdf_path = current_dir / "gemini-2-5.pdf"

docs = PyPDFLoader(str(pdf_path)).load()

splits = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150,
    add_start_index=False
).split_documents(docs)
if not splits:
    raise SystemExit(0)

# enriched_docs = []
# for doc in splits:
#     enriched_docs.append(
#         Document(
#             page_content=doc.page_content,
#             metadata={
#                 "source": doc.metadata.get("source", ""),
#                 "page": doc.metadata.get("page", 0),
#                 "chunk_index": doc.metadata.get("chunk_index", 0),
#             }
#         )
#     )

enriched = [
    Document(
        page_content=d.page_content,
        metadata={k: v for k, v in d.metadata.items() if v not in ("", None)}
    )
    for d in splits
]

ids = [f"doc_{i}" for i in range(len(enriched))]

embeddings = GoogleGenerativeAIEmbeddings(
    model=os.getenv("EMBEDDING_MODEL", "models/text-embedding-004")
)

store = PGVector(
    embeddings=embeddings,
    collection_name=os.getenv("PGVECTOR_COLLECTION"),
    connection=os.getenv("PGVECTOR_URL"),
    use_jsonb=True,
)

import time

BATCH_SIZE = 20
SLEEP_BETWEEN_BATCHES = 70
MAX_RETRIES = 5

total = len(enriched)
print(f"Total docs to ingest: {total}")

i = 0
batch_num = 0
while i < total:
    batch_docs = enriched[i:i + BATCH_SIZE]
    batch_ids = ids[i:i + BATCH_SIZE]
    batch_num += 1
    attempt = 0
    while True:
        try:
            print(f"Batch {batch_num} ({i + 1}-{i + len(batch_docs)} of {total})...")
            store.add_documents(batch_docs, ids=batch_ids)
            break
        except Exception as e:
            attempt += 1
            if attempt >= MAX_RETRIES:
                raise
            wait = 60 * attempt
            print(f"  Failed (attempt {attempt}): {type(e).__name__}. Sleeping {wait}s and retrying...")
            time.sleep(wait)
    i += BATCH_SIZE
    if i < total:
        time.sleep(SLEEP_BETWEEN_BATCHES)

print("Done.")

