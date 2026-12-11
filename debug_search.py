from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

db = Chroma(
    persist_directory="chroma_db",
    embedding_function=OllamaEmbeddings(model="nomic-embed-text"),
)

# 1. Find chunks that contain the actual punishment words
print("=== Chunks containing 'Rustication' ===")
result = db.get(where_document={"$contains": "Rustication"})
for doc, meta in zip(result["documents"], result["metadatas"]):
    print(f"\n[{meta['source']} | page {meta['page'] + 1}]")
    print(doc[:600])

# 2. See what the search actually returns, with scores
print("\n\n=== Top 6 search results for the question ===")
question = "What are the punishments for ragging?"
for doc, score in db.similarity_search_with_score(question, k=6):
    print(f"\n[{doc.metadata['source']} | page {doc.metadata['page'] + 1}] distance={score:.3f}")
    print(doc.page_content[:200])