import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFDirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

DATA_DIR = "data"
CHROMA_DIR = "chroma_db"

def load_docs():
    docs = []
    pdf_loader = PyPDFDirectoryLoader(DATA_DIR)
    docs.extend(pdf_loader.load())

    for root, _, files in os.walk(DATA_DIR):
        for f in files:
            if f.endswith(".txt"):
                docs.extend(TextLoader(os.path.join(root, f), encoding="utf-8").load())
    return docs

def split_docs(docs):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    return splitter.split_documents(docs)

def build_db(chunks):
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vectordb = Chroma.from_documents(chunks, embeddings, persist_directory=CHROMA_DIR)
    vectordb.persist()
    print("Vector DB Saved.")

def main():
    docs = load_docs()
    chunks = split_docs(docs)
    build_db(chunks)

if __name__ == "__main__":
    main()
