"""
Ingestion CLI — chunks documents and upserts embeddings to Pinecone.

Usage:
  python ingestion/ingest.py --path docs/handbook.pdf
  python ingestion/ingest.py --path ./docs --recursive
"""

import argparse, os, glob
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader, UnstructuredWordDocumentLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from pinecone import Pinecone
import uuid


CHUNK_SIZE    = int(os.getenv("CHUNK_SIZE", "512"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "64"))
SUPPORTED_EXT = {".pdf", ".docx", ".md", ".txt"}


def load_document(path: str):
    ext = Path(path).suffix.lower()
    if ext == ".pdf":
        return PyPDFLoader(path).load()
    elif ext == ".docx":
        return UnstructuredWordDocumentLoader(path).load()
    elif ext in {".md", ".txt"}:
        return TextLoader(path).load()
    else:
        raise ValueError(f"Unsupported file type: {ext}")


def ingest(file_path: str, index):
    print(f"  Loading: {file_path}")
    docs = load_document(file_path)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(docs)
    print(f"  → {len(chunks)} chunks")

    embedder = OpenAIEmbeddings(model="text-embedding-3-small")
    texts    = [c.page_content for c in chunks]
    vectors  = embedder.embed_documents(texts)

    records = [
        {
            "id": str(uuid.uuid4()),
            "values": vec,
            "metadata": {
                "source": file_path,
                "text": text[:500],
                **chunks[i].metadata,
            },
        }
        for i, (text, vec) in enumerate(zip(texts, vectors))
    ]

    # Upsert in batches of 100
    for i in range(0, len(records), 100):
        index.upsert(vectors=records[i:i+100])

    print(f"  ✓ Upserted {len(records)} vectors")


def main():
    parser = argparse.ArgumentParser(description="Ingest documents into Pinecone")
    parser.add_argument("--path", required=True, help="File or directory to ingest")
    parser.add_argument("--recursive", action="store_true")
    args = parser.parse_args()

    pc    = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    index = pc.Index(os.getenv("PINECONE_INDEX"))

    path = Path(args.path)
    if path.is_file():
        files = [str(path)]
    elif path.is_dir():
        pattern = "**/*" if args.recursive else "*"
        files   = [
            str(f) for f in path.glob(pattern)
            if f.is_file() and f.suffix.lower() in SUPPORTED_EXT
        ]
    else:
        raise FileNotFoundError(f"Path not found: {path}")

    print(f"Found {len(files)} file(s) to ingest\n")
    for f in files:
        ingest(f, index)

    print("\nDone ✓")


if __name__ == "__main__":
    main()
