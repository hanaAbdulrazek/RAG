from langchain_community.llms import Ollama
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

llm = Ollama(model="qwen2.5:3b")

query = "Why is human-in-the-loop review important in agentic systems?"

results = db.similarity_search(query, k=5)

context = "\n\n".join([r.page_content for r in results])

prompt = f"""
You are a helpful AI assistant.

Answer ONLY using the provided context.

If the answer is not found in the context, say:
"I could not find the answer in the provided documents."

Context:
{context}

Question:
{query}

Answer:
"""
print(context[:2000])
response = llm.invoke(prompt)

print(response)