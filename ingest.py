# ingest.py - Step 1 of the project: read the PDFs, cut them into chunks, save them in ChromaDB.
# Run this once (and again whenever the PDFs in docs/ change):  python ingest.py

import bisect  # helps us find "which page does this chunk start on" quickly
import os  # lets us check if a folder exists
import shutil  # lets us delete a whole folder
import time  # lets us wait a few seconds before retrying
from pathlib import Path  # easy way to list files in a folder

from pypdf import PdfReader  # reads text out of PDF files
from langchain_text_splitters import RecursiveCharacterTextSplitter  # cuts long text into chunks
from langchain_ollama import OllamaEmbeddings  # turns text into numbers (embeddings) using Ollama
from langchain_chroma import Chroma  # the database that stores chunks + embeddings

DOCS_DIR = "docs"  # folder where the PDFs are kept
DB_DIR = "chroma_db"  # folder where the database will be saved
CHUNK_SIZE = 800  # each chunk is about 800 characters long
CHUNK_OVERLAP = 150  # neighbouring chunks share 150 characters so sentences are not cut badly
BATCH_SIZE = 32  # we embed 32 chunks at a time so Ollama does not crash


def load_pdfs(folder):
    """Join all pages of each PDF into one text, remembering where each page starts."""
    docs = []  # list that will hold one entry per PDF
    for pdf_path in sorted(Path(folder).glob("*.pdf")):  # go through every PDF in the folder, in order
        reader = PdfReader(pdf_path)  # open the PDF
        full_text = ""  # the whole PDF text will be built here
        page_offsets = []  # character position where each page starts
        page_numbers = []  # the real page number for each of those positions
        with_text = 0  # counts pages that actually contain text
        for i, page in enumerate(reader.pages):  # go through each page (i = page number starting at 0)
            text = (page.extract_text() or "").strip()  # get the page text (empty if scanned image)
            if not text:  # if the page has no text (scanned page)
                continue  # skip it
            with_text += 1  # count this page as a page with text
            page_offsets.append(len(full_text))  # remember where this page starts in the full text
            page_numbers.append(i)  # remember this page's number
            full_text += text + "\n\n"  # add the page text, then a blank line
        print(f"  {pdf_path.name:45} {with_text:4}/{len(reader.pages):<4} pages with text")  # show how many pages had text
        if full_text.strip():  # only keep PDFs that have some text
            docs.append((pdf_path.name, full_text, page_offsets, page_numbers))  # save this PDF's data
    return docs  # give the list back


def split_docs(docs):
    """Split across page boundaries; each chunk gets the page where it starts."""
    splitter = RecursiveCharacterTextSplitter(  # create the tool that cuts text
        chunk_size=CHUNK_SIZE,  # size of each chunk
        chunk_overlap=CHUNK_OVERLAP,  # overlap between chunks
        add_start_index=True,  # also record where each chunk starts in the text
    )
    chunks = []  # list of all chunks from all PDFs
    for name, full_text, page_offsets, page_numbers in docs:  # go through each PDF
        for chunk in splitter.create_documents([full_text], metadatas=[{"source": name}]):  # cut it into chunks, tagging the file name
            start = chunk.metadata.pop("start_index")  # take out the start position of this chunk
            idx = bisect.bisect_right(page_offsets, start) - 1  # find which page that position belongs to
            chunk.metadata["page"] = page_numbers[max(idx, 0)]  # store the page number in the chunk
            chunks.append(chunk)  # add the chunk to our list
    return chunks  # give all chunks back


def embed_in_batches(db, chunks):
    total = len(chunks)  # how many chunks in total
    for start in range(0, total, BATCH_SIZE):  # jump forward 32 chunks at a time
        batch = chunks[start:start + BATCH_SIZE]  # take the next 32 chunks
        for attempt in range(3):  # try up to 3 times
            try:
                db.add_documents(batch)  # embed the batch and save it in the database
                break  # it worked, stop retrying
            except Exception as e:  # if Ollama had a problem
                print(f"  Batch failed ({e.__class__.__name__}), retrying in 5s...")  # tell the user
                time.sleep(5)  # wait 5 seconds, then try again
        else:  # runs only if all 3 attempts failed
            raise RuntimeError(f"Batch at chunk {start} failed 3 times. Restart Ollama.")  # stop with a clear message
        print(f"  Embedded {min(start + BATCH_SIZE, total)}/{total}")  # show progress


def main():
    if os.path.exists(DB_DIR):  # if an old database exists
        shutil.rmtree(DB_DIR)  # delete it so we start fresh
        print("Old database removed")  # tell the user

    print("Loading PDFs...")  # progress message
    docs = load_pdfs(DOCS_DIR)  # read all PDFs

    chunks = split_docs(docs)  # cut them into chunks
    print(f"Created {len(chunks)} chunks")  # show how many chunks we made

    db = Chroma(  # create the (empty) database
        persist_directory=DB_DIR,  # save it in this folder
        embedding_function=OllamaEmbeddings(model="nomic-embed-text"),  # use this model to make embeddings
    )
    print("Creating embeddings...")  # progress message
    embed_in_batches(db, chunks)  # embed and store everything
    print(f"Done. {len(chunks)} chunks saved to {DB_DIR}/")  # final message


if __name__ == "__main__":  # run main() only when we run this file directly
    main()  # start the program
