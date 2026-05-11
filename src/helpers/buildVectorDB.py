from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

import os
import re

# -----------------------------
# CLEANING FUNCTION
# -----------------------------
def clean_text(text):

    # remove arxiv ids
    text = re.sub(r'arXiv:\S+', '', text)

    # remove page numbers
    text = re.sub(r'Page\s+\d+', '', text)

    # remove standalone page numbers
    text = re.sub(r'^\s*\d+\s*$', '', text, flags=re.MULTILINE)

    # remove excessive whitespace
    text = re.sub(r'\s+', ' ', text)

    # remove figure/table labels
    text = re.sub(r'Figure\s+\d+', '', text)
    text = re.sub(r'Table\s+\d+', '', text)

    return text.strip()


# -----------------------------
# LOAD + FILTER DOCUMENTS
# -----------------------------
all_cleaned_documents = []

pdf_folder = "src/assets/pdfs"

for file in os.listdir(pdf_folder):

    if not file.endswith(".pdf"):
        continue

    pdf_path = os.path.join(pdf_folder, file)

    loader = PyPDFLoader(pdf_path)

    documents = loader.load()

    started = False
    stopped = False

    for doc in documents:

        if stopped:
            break

        text = doc.page_content

        # -----------------------------
        # START from Introduction
        # -----------------------------
        if not started:
            match = re.search(r'(?i)\bIntroduction\b', text)
            if match:
                text = text[match.start():]
                started = True
            else:
                continue

        # -----------------------------
        # STOP at References
        # -----------------------------
        match2 = re.search(r'(?i)\bReferences\b', text)
        if match2:
            text = text[:match2.start()]
            stopped = True
            break

        # -----------------------------
        # CLEAN TEXT
        # -----------------------------
        cleaned_text = clean_text(text)

        # skip tiny pages
        if len(cleaned_text) < 100:
            continue

        # preserve metadata
        doc.page_content = cleaned_text

        # optional: add filename metadata
        doc.metadata["source_file"] = file

        all_cleaned_documents.append(doc)


# -----------------------------
# CHUNKING
# -----------------------------
splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100
)

chunks = splitter.split_documents(all_cleaned_documents)


# -----------------------------
# EMBEDDINGS
# -----------------------------
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# -----------------------------
# VECTOR DB
# -----------------------------
db = FAISS.from_documents(chunks, embedding_model)

db.save_local("src/stores/vectordb/faiss_index")


# -----------------------------
# DEBUG
# -----------------------------
print(chunks[0].page_content[:1000])

print("\nMetadata:")
print(chunks[0].metadata)

print("\nVector DB created successfully")