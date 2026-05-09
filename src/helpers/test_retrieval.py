from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = FAISS.load_local(
    "src/stores/vectordb/faiss_index",
    embedding_model,
    allow_dangerous_deserialization=True
)

query = "What is the difference between stateless and contextual agents in agentic systems?"

results = db.similarity_search_with_score(query, k=3)

for r in results:
    print(r[0].page_content)
    print(f"Score: {r[1]}")
    print("=" * 50)