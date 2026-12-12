# query.py - Step 2 of the project: answer a question using the saved chunks.
# Flow: rewrite question -> vector search + keyword search -> merge -> rerank -> ask the LLM.
# Run it with:  python query.py

import re  # regular expressions: used to split words and clean text
import time  # used to measure how long search and answer take

from nltk.stem import PorterStemmer  # cuts words to their root (punishments -> punish)
from rank_bm25 import BM25Okapi  # keyword search algorithm (BM25)
from sentence_transformers import CrossEncoder  # reranker model that scores question + passage pairs
from langchain_ollama import ChatOllama, OllamaEmbeddings  # talk to local Ollama models
from langchain_chroma import Chroma  # the database we filled in ingest.py

DB_DIR = "chroma_db"  # folder where the database is saved
TOP_K = 5  # how many chunks we finally give to the LLM
CHAT_MODEL = "llama3.2:latest"  # the local model that writes the answer

db = Chroma(  # open the saved database
    persist_directory=DB_DIR,  # where it is stored
    embedding_function=OllamaEmbeddings(model="nomic-embed-text"),  # same embedding model used in ingest.py
)
llm = ChatOllama(  # the answer-writing model
    model=CHAT_MODEL,  # which model to use
    temperature=0,  # 0 = no randomness, same question gives same answer
    num_ctx=4096,  # how much text the model can read at once
    num_predict=300,  # maximum length of the answer (in tokens)
    repeat_penalty=1.2,  # stops the model repeating the same words
)

# --- Query rewriting ---
USE_REWRITE = True  # turn query rewriting on/off
rewriter = ChatOllama(model="qwen2.5:1.5b", temperature=0, num_predict=60)  # small fast model that rewrites questions

REWRITE_PROMPT = """Rewrite the user's question as a short search query using the formal
wording that college regulations and policy documents use
(for example: "means", "shall", "minimum", "maximum", "not less than", "not exceeding").
Return ONLY the search query on one line.

Example:
Question: Who is a warden?
Search query: warden means person appointed duties hostel

Question: {question}
Search query:"""  # instructions given to the rewriter model; {question} is filled in later


def rewrite_query(question):
    out = rewriter.invoke(REWRITE_PROMPT.format(question=question)).content  # ask the rewriter model
    return out.strip().split("\n")[0].strip('" ')  # keep only the first line, remove spaces and quotes


# --- Build the BM25 keyword index from all chunks in ChromaDB ---
_all = db.get()  # read every chunk from the database
ALL_TEXTS = _all["documents"]  # list of all chunk texts
ALL_METAS = _all["metadatas"]  # list of all chunk details (file name, page)

STOPWORDS = {  # very common words we ignore in keyword search
    "what", "are", "is", "the", "a", "an", "of", "for", "to", "in", "on", "and",
    "or", "how", "many", "much", "does", "do", "can", "be", "by", "with", "from",
    "which", "who", "when", "where", "why", "this", "that", "these", "those",
}

stemmer = PorterStemmer()  # tool that cuts words to their root


def tokenize(text):
    return [  # build a list of cleaned words
        stemmer.stem(w)  # cut each word to its root
        for w in re.findall(r"\w+", text.lower())  # split text into lowercase words
        if w not in STOPWORDS  # skip the common words
    ]


bm25 = BM25Okapi([tokenize(t) for t in ALL_TEXTS])  # build the keyword index over all chunks

PROMPT = """You are a college handbook assistant for engineering students.
Answer the question using ONLY the context below.
If the answer is not in the context, reply exactly: "I don't know based on the documents."
If the context contains a list, include all items of the list.
Do not mention page numbers or file names in the answer; sources are shown separately.
Keep the answer clear.

Context:
{context}

Question: {question}
Answer:"""  # the final instructions for the answer model; {context} and {question} are filled in later

# --- Reranker ---
USE_RERANK = True  # turn reranking on/off
RERANK_CANDIDATES = 15  # how many merged chunks the reranker reads
MIN_TOP_SCORE = -2.0  # if even the best chunk scores below this, we say "no relevant passage"
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")  # load the reranker model


def hybrid_search(question, k=TOP_K):
    """Vector + BM25 for the original (and rewritten) query, merged with RRF,
    then reranked with a cross-encoder."""
    queries = [question]  # always search with the original question
    if USE_REWRITE:  # if rewriting is on
        rewritten = rewrite_query(question)  # get the rewritten version
        if rewritten and rewritten.lower() != question.lower():  # only if it is new
            queries.append(rewritten)  # also search with the rewritten version

    fused = {}  # chunk text -> [score, metadata]
    for q in queries:  # do the search for each query
        for rank, doc in enumerate(db.similarity_search(q, k=k * 4)):  # vector (meaning) search
            entry = fused.setdefault(doc.page_content, [0.0, doc.metadata])  # create entry if new
            entry[0] += 1 / (60 + rank)  # better rank = bigger score (this is RRF)

        scores = bm25.get_scores(tokenize(q))  # keyword score of every chunk
        top_ids = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[: k * 4]  # best chunk ids
        for rank, i in enumerate(top_ids):  # go through the best keyword matches
            entry = fused.setdefault(ALL_TEXTS[i], [0.0, ALL_METAS[i]])  # create entry if new
            entry[0] += 1 / (60 + rank)  # add the RRF score

    ranked = sorted(fused.items(), key=lambda x: x[1][0], reverse=True)  # sort once, best first

    if not USE_RERANK:  # if reranking is off
        return [(text, meta) for text, (score, meta) in ranked[:k]]  # return the top k as they are

    # Rerank the top candidates with a cross-encoder (scored against the ORIGINAL question)
    candidates = ranked[:RERANK_CANDIDATES]  # take the best 15 merged chunks
    rerank_scores = reranker.predict([(question, text) for text, _ in candidates])  # score each chunk
    reranked = sorted(zip(candidates, rerank_scores), key=lambda x: x[1], reverse=True)  # best first

    # If even the best passage is irrelevant, return nothing so the model can't invent an answer
    if reranked[0][1] < MIN_TOP_SCORE:  # best score too low
        return []  # return no chunks
    return [(text, meta) for (text, (_, meta)), s in reranked[:k]]  # return the top k chunks


def ask(question):
    t0 = time.time()  # start the timer
    hits = hybrid_search(question)  # find the best chunks
    t1 = time.time()  # search finished

    context = "\n\n".join(  # join all chunks into one text block
        f"[{meta['source']} | page {meta['page'] + 1}]\n{text}" for text, meta in hits  # label each chunk with file and page
    ) or "(no relevant passages found)"  # if there are no chunks, use this message
    answer = llm.invoke(PROMPT.format(context=context, question=question)).content  # ask the LLM
    answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.DOTALL)  # remove any hidden "thinking" text
    answer = answer.split("</think>")[-1].strip()  # clean leftover think tags and spaces
    t2 = time.time()  # answer finished

    print("\nANSWER:\n" + answer)  # show the answer
    print("\nSOURCES:")  # show where it came from
    seen = set()  # remember which sources we already printed
    for _, meta in hits:  # go through the chunks used
        key = (meta["source"], meta["page"] + 1)  # file name + page number
        if key not in seen:  # print each source only once
            seen.add(key)  # remember it
            print(f"  - {key[0]} (page {key[1]})")  # print the source
    print(f"\n(search: {t1 - t0:.1f}s | answer: {t2 - t1:.1f}s)")  # show time taken


if __name__ == "__main__":  # run only when we start this file directly
    print(f"College Handbook Assistant | {len(ALL_TEXTS)} chunks loaded (type 'exit' to quit)")  # welcome message
    while True:  # keep asking questions again and again
        q = input("\nQuestion: ").strip()  # read a question from the keyboard
        if q.lower() in ("exit", "quit"):  # if the user wants to stop
            break  # leave the loop
        if q:  # ignore empty input
            ask(q)  # answer the question
