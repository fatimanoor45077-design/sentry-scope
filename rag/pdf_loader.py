"""
PDF Loader Module

Loads all PDF files from the data/pdfs folder.
"""

import os
from langchain_community.document_loaders import PyPDFLoader


PDF_FOLDER = "data/pdfs"


def load_pdfs():
    """
    Load all PDFs from the data/pdfs folder.

    Returns:
        list : LangChain Document objects
    """

    documents = []

    if not os.path.exists(PDF_FOLDER):
        print("PDF folder not found.")
        return documents

    pdf_files = [
        file
        for file in os.listdir(PDF_FOLDER)
        if file.endswith(".pdf")
    ]

    print(f"Found {len(pdf_files)} PDF(s).")

    for pdf in pdf_files:

        pdf_path = os.path.join(
            PDF_FOLDER,
            pdf
        )

        print(f"Loading: {pdf}")

        loader = PyPDFLoader(pdf_path)

        pages = loader.load()

        documents.extend(pages)

    print(f"Total pages loaded: {len(documents)}")

    return documents