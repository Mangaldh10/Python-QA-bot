from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
import os

# -----------------------------
# Load Vector Database (Memory)
# -----------------------------

VECTOR_DB_PATH = "vectorstore/db_faiss"

def load_vector_db():
    if not os.path.exists(VECTOR_DB_PATH):
        raise FileNotFoundError(f"Vector DB not found at {VECTOR_DB_PATH}")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_db = FAISS.load_local(
        VECTOR_DB_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

    return vector_db


# -----------------------------
# Load LLM (Groq)
# -----------------------------

def load_llm():
    groq_api_key = os.getenv("GROQ_API_KEY")

    if not groq_api_key:
        raise EnvironmentError("GROQ_API_KEY not found in environment variables")

    llm = ChatGroq(
        model_name="meta-llama/llama-4-maverick-17b-128e-instruct",
        temperature=0.0,
        groq_api_key=groq_api_key
    )

    return llm


# -----------------------------
# RAG Answer Function (CORE)
# -----------------------------

def answer_question(vector_db, llm, question):
    """
    Manual RAG:
    1. Retrieve relevant documents
    2. Inject into prompt
    3. Ask LLM
    """

    docs = vector_db.similarity_search(question, k=3)

    context = "\n\n".join([doc.page_content for doc in docs])

    prompt_template = prompt_template = """
You are a precise and reliable Python reference assistant.

Rules you MUST follow:
- Answer ONLY using the information provided in the context.
- If the answer is not present in the context, say: "I don't know based on the provided documents."
- Do NOT add external knowledge.
- Do NOT guess or hallucinate.

Answering style:
- Be clear and concise.
- Use simple language.
- If appropriate, structure the answer using bullet points or short paragraphs.
- Explain concepts as if to a developer who wants clarity, not marketing.

Context:
{context}

Question:
{question}

Final Answer:
"""


    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"]
    )

    formatted_prompt = prompt.format(
        context=context,
        question=question
    )

    response = llm.invoke(formatted_prompt)

    return response.content

