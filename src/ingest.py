"""
Ingest the Natyashastra PDF into a FAISS vector store.

Run once (or whenever the PDF changes):
    python src/ingest.py
"""

import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS

# ── Paths ────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PDF_PATH = os.path.join(BASE_DIR, "data", "Natyashatra Unit1.pdf")
VECTORSTORE_DIR = os.path.join(BASE_DIR, "vectorstore")

# ── 1. Load PDF ──────────────────────────────────────────────────────
print(f" Loading PDF: {PDF_PATH}")
loader = PyPDFLoader(PDF_PATH)
pages = loader.load()
print(f"   Loaded {len(pages)} page(s).")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1200,
    chunk_overlap=300,
    separators=["\n\n", "\n", ". ", " ", ""],
)
chunks = splitter.split_documents(pages)
print(f"   Split into {len(chunks)} chunks.")

# ── 3. Embed & store ─────────────────────────────────────────────────
print(" Generating embeddings with nomic-embed-text (this may take a minute) …")
embeddings = OllamaEmbeddings(model="nomic-embed-text")
vectorstore = FAISS.from_documents(chunks, embeddings)

os.makedirs(VECTORSTORE_DIR, exist_ok=True)
vectorstore.save_local(VECTORSTORE_DIR)
print(f"✅ Vector store saved to {VECTORSTORE_DIR}")
