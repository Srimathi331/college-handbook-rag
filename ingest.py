import bisect
import os
import shutil
import time
from pathlib import Path

from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

DOCS_DIR = "docs"
DB_DIR = "chroma_db"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
BATCH_SIZE = 32


def load_pdfs(folder):
    """Join all pages of each PDF into one text, remembering where each page starts."""
    docs = []
    for pdf_path in sorted(Path(folder).glob("*.pdf")):
        reader = PdfReader(pdf_path)
        full_text = ""
        page_offsets = []  # character position where each page starts
        page_numbers = []
        with_text = 0
        for i, page in enumerate(reader.pages):
            text = (page.extract_text() or "").strip()
            if not text:
                continue
            with_text += 1
            page_offsets.append(len(full_text))
            page_numbers.append(i)
            full_text += text + "\n\n"
        print(f"  {pdf_path.name:45} {with_text:4}/{len(reader.pages):<4} pages with text")
        if full_text.strip():
            docs.append((pdf_path.name, full_text, page_offsets, page_numbers))
    return docs


def split_docs(docs):
    """Split across page boundaries; each chunk gets the page where it starts."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,
    )
    chunks = []
    for name, full_text, page_offsets, page_numbers in docs:
        for chunk in splitter.create_documents([full_text], metadatas=[{"source": name}]):
            start = chunk.metadata.pop("start_index")
            idx = bisect.bisect_right(page_offsets, start) - 1
            chunk.metadata["page"] = page_numbers[max(idx, 0)]
            chunks.append(chunk)
    return chunks


def embed_in_batches(db, chunks):
    total = len(chunks)
    for start in range(0, total, BATCH_SIZE):
        batch = chunks[start:start + BATCH_SIZE]
        for attempt in range(3):
            try:
                db.add_documents(batch)
                break
            except Exception as e:
                print(f"  Batch failed ({e.__class__.__name__}), retrying in 5s...")
                time.sleep(5)
        else:
            raise RuntimeError(f"Batch at chunk {start} failed 3 times. Restart Ollama.")
        print(f"  Embedded {min(start + BATCH_SIZE, total)}/{total}")


def main():
    if os.path.exists(DB_DIR):
        shutil.rmtree(DB_DIR)
        print("Old database removed")

    print("Loading PDFs...")
    docs = load_pdfs(DOCS_DIR)

    chunks = split_docs(docs)
    print(f"Created {len(chunks)} chunks")

    db = Chroma(
        persist_directory=DB_DIR,
        embedding_function=OllamaEmbeddings(model="nomic-embed-text"),
    )
    print("Creating embeddings...")
    embed_in_batches(db, chunks)
    print(f"Done. {len(chunks)} chunks saved to {DB_DIR}/")


if __name__ == "__main__":
    main()