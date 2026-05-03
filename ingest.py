import os
from tqdm import tqdm

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

DATA_PATH = "data/pdfs"
DB_PATH = "vector_store"


def load_pdfs():
    docs = []

    files = [f for f in os.listdir(DATA_PATH) if f.endswith(".pdf")]

    for file in tqdm(files, desc="📄 Loading PDFs"):
        loader = PyPDFLoader(os.path.join(DATA_PATH, file))
        docs.extend(loader.load())

    return docs


def split_docs(documents):
    print("✂️ Splitting documents into chunks...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )
    chunks = splitter.split_documents(documents)
    print(f"✅ Created {len(chunks)} chunks")
    return chunks


def embed_chunks(chunks):
    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    print("🧠 Embedding chunks (this is the slow part)...")

    db = Chroma(
        persist_directory=DB_PATH,
        embedding_function=embeddings
    )

    # manual progress bar for embeddings
    for chunk in tqdm(chunks, desc="🔢 Embedding"):
        db.add_documents([chunk])

    print("✅ Stored in vector DB")


def main():
    docs = load_pdfs()
    chunks = split_docs(docs)
    embed_chunks(chunks)


if __name__ == "__main__":
    main()