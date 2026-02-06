from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import os


# Path of PDFs
DATA_PATH="data/"

def load_pdf_files(data_path):
    loader=DirectoryLoader(data_path,glob="*.pdf",loader_cls=PyPDFLoader)
    documents=loader.load()
    return documents

#Run Test
documents=load_pdf_files(DATA_PATH)
print("Total pages of pdf: ",len(documents))


#Chunking
def create_text_chunks(documents):
    text_splitter=RecursiveCharacterTextSplitter(
        chunk_size=500,    # 500 chars per chunk
        chunk_overlap=20,    # overlapping chars
    )
    chunks=text_splitter.split_documents(documents)
    return chunks

# Test run
text_chunks= create_text_chunks(documents)

print("Total chunks: ", len(text_chunks))
print("Sample chunks:\n",text_chunks[0].page_content[:300])

# Embeddings
def get_embedding_model():
    embeddings=HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        #model_kwargs={'device':'cpu'}
    )
    return embeddings

embedding_model=get_embedding_model()
print("Embedding Model Loaded successfully")

#Store into VST folder for test using FAISS
# Storing embeddings into Vector DB

DB_FAISS_PATH="vectorstore/db_faiss"
os.makedirs(DB_FAISS_PATH, exist_ok=True)

db=FAISS.from_documents(text_chunks, embedding_model)
db.save_local(DB_FAISS_PATH)

print("Vector Store DB Created Successfully")