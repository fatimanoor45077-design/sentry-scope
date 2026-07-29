"""
Retriever Module

Loads the Chroma database and creates a retriever.
"""

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings



DB_PATH = "data/embeddings"


def get_retriever():

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_store = Chroma(
        persist_directory=DB_PATH,
        embedding_function=embedding_model
    )
    retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 6,
        "fetch_k": 15
    }
)
  

    return retriever