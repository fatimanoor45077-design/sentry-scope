"""
Vector Store Module

Creates a Chroma vector database from document chunks.
"""

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

DB_PATH = "data/embeddings"


def create_vector_store(chunks):
    """
    Create and save a Chroma vector database.

    Args:
        chunks: List of document chunks

    Returns:
        Chroma vector store
    """

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=DB_PATH
    )

    print("Vector database created successfully.")

    return vector_store