import glob

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


def load_all_docs(source_dir: str = "./docs"):
    docs = []
    for path in glob.glob(f"{source_dir}/*.pdf"):
        docs.extend(PyPDFLoader(path).load())
    for path in glob.glob(f"{source_dir}/*.txt"):
        docs.extend(TextLoader(path).load())
    return docs


def main():
    docs = load_all_docs()
    print(f"Loaded {len(docs)} source documents")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    print(f"Split into {len(chunks)} chunks")

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./chroma_db",
    )
    print("Vector store built and persisted to ./chroma_db")


if __name__ == "__main__":
    main()
