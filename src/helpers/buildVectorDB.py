from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import os

documents = []

pdf_folder = "src/assets/pdfs"

for file in os.listdir(pdf_folder):
    if file.endswith(".pdf"):
        loader = PyPDFLoader(os.path.join(pdf_folder, file))
        documents.extend(loader.load())

splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100
)
import re

def clean_text(text):

    # remove arxiv ids
    text = re.sub(r'arXiv:\S+', '', text)

    # remove page numbers like "Page 3"
    text = re.sub(r'Page\s+\d+', '', text)

    # remove standalone page numbers
    text = re.sub(r'^\s*\d+\s*$', '', text, flags=re.MULTILINE)

    # remove excessive whitespace/newlines
    text = re.sub(r'\s+', ' ', text)

    # remove references section
    
    #text = re.split(r'(?i)References', text)[0]
    #text = re.split(r'(?i)\b(references|bibliography)\b', text)[0]

    # optional: remove figure labels
    text = re.sub(r'Figure\s+\d+', '', text)

    # optional: remove table labels
    text = re.sub(r'Table\s+\d+', '', text)

    return text.strip()

cleaned_documents = []
stop = False
for doc in documents:

    if stop:
        break
    if re.search(r'(?i)\bReferences\b', doc.page_content):
        stop = True
        break
    
    cleaned_text = clean_text(doc.page_content)

    # skip empty or tiny pages
    if len(cleaned_text) < 100:
        continue

    # replace old content with cleaned content
    doc.page_content = cleaned_text

    cleaned_documents.append(doc)

chunks = splitter.split_documents(cleaned_documents)

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = FAISS.from_documents(chunks, embedding_model)

db.save_local("src/stores/vectordb/faiss_index")

print(cleaned_text[:1000])
print("Vector DB created successfully")