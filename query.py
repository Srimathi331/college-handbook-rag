import re
import time

from rank_bm25 import BM25Okapi
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma

DB_DIR = "chroma_db"
TOP_K = 5
CHAT_MODEL = "llama3.2:latest"

db = Chroma(
    persist_directory=DB_DIR,
    embedding_function=OllamaEmbeddings(model="nomic-embed-text"),
)
llm = ChatOllama(
    model=CHAT_MODEL,
    temperature=0,
    num_ctx=4096,
    num_predict=300,
    repeat_penalty=1.2,
)

# --- Build the BM25 keyword index from all chunks in ChromaDB ---
_all = db.get()
ALL_TEXTS = _all["documents"]
ALL_METAS = _all["metadatas"]


STOPWORDS = {
    "what", "are", "is", "the", "a", "an", "of", "for", "to", "in", "on", "and",
    "or", "how", "many", "much", "does", "do", "can", "be", "by", "with", "from",
    "which", "who", "when", "where", "why", "this", "that", "these", "those",
}


def tokenize(text):
    return [w for w in re.findall(r"\w+", text.lower()) if w not in STOPWORDS]


bm25 = BM25Okapi([tokenize(t) for t in ALL_TEXTS])

PROMPT = """You are a college handbook assistant for engineering students.
Answer the question using ONLY the context below.
If the answer is not in the context, reply exactly: "I don't know based on the documents."
If the context contains a list, include all items of the list.
Keep the answer clear.

Context:
{context}

Question: {question}
Answer:"""


def hybrid_search(question, k=TOP_K):
    """Vector search + BM25 keyword search, merged with Reciprocal Rank Fusion."""
    fused = {}  # chunk text -> [score, metadata]

    # 1. Vector search (meaning)
    for rank, doc in enumerate(db.similarity_search(question, k=k * 4)):
        entry = fused.setdefault(doc.page_content, [0.0, doc.metadata])
        entry[0] += 1 / (60 + rank)

    # 2. BM25 search (exact words)
    scores = bm25.get_scores(tokenize(question))
    top_ids = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[: k * 4]
    for rank, i in enumerate(top_ids):
        entry = fused.setdefault(ALL_TEXTS[i], [0.0, ALL_METAS[i]])
        entry[0] += 1 / (60 + rank)

    # 3. Best k by combined score
    ranked = sorted(fused.items(), key=lambda x: x[1][0], reverse=True)[:k]
    return [(text, meta) for text, (score, meta) in ranked]


def ask(question):
    t0 = time.time()
    hits = hybrid_search(question)
    t1 = time.time()

    context = "\n\n".join(
        f"[{meta['source']} | page {meta['page'] + 1}]\n{text}" for text, meta in hits
    )
    answer = llm.invoke(PROMPT.format(context=context, question=question)).content
    answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.DOTALL)
    answer = answer.split("</think>")[-1].strip()
    t2 = time.time()

    print("\nANSWER:\n" + answer)
    print("\nSOURCES:")
    seen = set()
    for _, meta in hits:
        key = (meta["source"], meta["page"] + 1)
        if key not in seen:
            seen.add(key)
            print(f"  - {key[0]} (page {key[1]})")
    print(f"\n(search: {t1 - t0:.1f}s | answer: {t2 - t1:.1f}s)")


if __name__ == "__main__":
    print(f"College Handbook Assistant | {len(ALL_TEXTS)} chunks loaded (type 'exit' to quit)")
    while True:
        q = input("\nQuestion: ").strip()
        if q.lower() in ("exit", "quit"):
            break
        if q:
            ask(q)