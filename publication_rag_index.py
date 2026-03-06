import os
import pathlib
import requests

from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

# ===== CONFIG =====
PUBLICATION_URL = "https://www.veriteresearch.org/wp-content/uploads/2024/12/20240507_VeriteLegal_FadingBeliefs.pdf"

DATA_DIR = pathlib.Path("data")
PDF_PATH = DATA_DIR / "publication.pdf"
FAISS_DIR = DATA_DIR / "faiss_publication"

# Gemini embeddings (same key as chat; no HuggingFace needed)
EMBED_MODEL = "gemini-embedding-001"


def download_publication() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    if PDF_PATH.exists():
        print(f"PDF already exists at {PDF_PATH}")
        return

    print(f"Downloading publication from {PUBLICATION_URL} ...")
    resp = requests.get(PUBLICATION_URL, timeout=60)
    resp.raise_for_status()
    PDF_PATH.write_bytes(resp.content)
    print(f"Saved PDF to {PDF_PATH}")


def build_vector_db() -> None:
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"PDF not found: {PDF_PATH}. Run download_publication() first.")

    print(f"Loading PDF from {PDF_PATH}")
    loader = PyPDFLoader(str(PDF_PATH))
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    print(f"Split into {len(chunks)} chunks")

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise SystemExit("Set GEMINI_API_KEY or GOOGLE_API_KEY in .env for embeddings.")
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBED_MODEL, google_api_key=api_key)

    print(f"Building FAISS index in {FAISS_DIR}")
    FAISS_DIR.mkdir(parents=True, exist_ok=True)
    vectordb = FAISS.from_documents(documents=chunks, embedding=embeddings)
    vectordb.save_local(str(FAISS_DIR))
    print("Done. FAISS Vector DB built and saved.")


if __name__ == "__main__":
    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        raise SystemExit("Set GEMINI_API_KEY or GOOGLE_API_KEY in .env")
    download_publication()
    build_vector_db()

