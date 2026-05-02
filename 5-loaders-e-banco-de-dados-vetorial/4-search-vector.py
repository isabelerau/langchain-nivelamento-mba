import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_postgres import PGVector

load_dotenv()

for k in ["PGVECTOR_URL", "PGVECTOR_COLLECTION", "EMBEDDING_MODEL"]:
   if not os.getenv(k):
       raise RuntimeError(f"Environment variable {k} is not set")

query = "Tell me more about gemini 2.5 thinking evaluation and performance"

embeddings = GoogleGenerativeAIEmbeddings(
    model=os.getenv("EMBEDDING_MODEL", "models/text-embedding-004")
)

store = PGVector(
    embeddings=embeddings,
    collection_name=os.getenv("PGVECTOR_COLLECTION"),
    connection=os.getenv("PGVECTOR_URL"),
    use_jsonb=True,
)

results = store.similarity_search_with_score(query, k=3)

for i, (doc, score) in enumerate(results, start=1):
    print(f"\nResult {i}:")
    print(f"Content: {doc.page_content.strip()}")
    print(f"Score: {score}")
    print("Metadata:")
    for k, v in doc.metadata.items():
        print(f"  {k}: {v}")