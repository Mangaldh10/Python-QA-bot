from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace
from langchain_core.messages import HumanMessage, SystemMessage
from app.embeddings import get_embedding_model
from app.supabase_client import get_supabase_client
#from app.config import HF_TOKEN

def main():
    # Initialize the embedding model + Supabase
    embeddings= get_embedding_model()
    supabase= get_supabase_client()
    
    # USER QUEST
    user_question = "What is Python decoraters?"
    
    #Convert the user question into a vector
    query_vector=embeddings.embed_query(user_question)
    
    # Perform a similarity search to find relevant documents
    response = supabase.rpc("match_python_docs", {
        "query_embedding": query_vector, 
        #"match_threshold": 0.5, 
        "match_count": 3
        }
    ).execute().data
    
    # Combine the content of the retrieved documents into a single string
    context = "\n\n".join([row["content"] for row in response])
    
    # Initialize the LLM
    base_llm=HuggingFaceEndpoint(
        repo_id = "mistralai/Mistral-7B-Instruct-v0.2",
        temperature=0.1,
        max_new_tokens=300
    )   
    chat_llm=ChatHuggingFace(llm=base_llm)
    
    # Syt + Human Msgs
    system_instruction = (
        "You are a Smart intelligent Python question-answering assistant.\n"
        "Rules:\n"
        "1. Use ONLY the provided context.\n"
        "2. Do NOT use prior knowledge.\n"
        "3. If the answer is not present in the context, say 'I don't know',please refer other sources."
    )

    messages = [
    SystemMessage(
        content=(system_instruction + "\n\nContext:\n"+ context)
    ),
    HumanMessage(content=user_question),
]
    # Call the LLM
    response=chat_llm.invoke(messages)
    print('LLM Answer:\n')
    print(response.content) 

if __name__ == "__main__":
    main()
