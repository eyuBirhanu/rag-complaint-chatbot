import os
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate
from langchain.chains import RetrievalQA

# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------
HF_TOKEN = os.getenv("HF_TOKEN")
os.environ["HUGGINGFACEHUB_API_TOKEN"] = HF_TOKEN

VECTOR_STORE_PATH = "./vector_store"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_REPO_ID = "mistralai/Mistral-7B-Instruct-v0.3" 

def load_rag_pipeline():
    print("--- Loading RAG Pipeline ---")
    
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    
    # 2. Load Vector Store
    if not os.path.exists(VECTOR_STORE_PATH):
        raise FileNotFoundError(f"Vector store not found at {VECTOR_STORE_PATH}. Run Task 2 first.")
        
    vector_db = Chroma(
        persist_directory=VECTOR_STORE_PATH, 
        embedding_function=embeddings
    )
    
    # 3. Create Retriever
    retriever = vector_db.as_retriever(search_kwargs={"k": 3})
    
    # 4. Initialize LLM (Serverless Inference - Runs on Cloud)
    llm = HuggingFaceEndpoint(
        repo_id=LLM_REPO_ID,
        temperature=0.3, # Low temperature for factual answers
        max_new_tokens=512,
        huggingfacehub_api_token=HF_TOKEN
    )
    
    # 5. Define Prompt Template
    template = """You are a financial analyst assistant for CrediTrust. 
    Use the following pieces of retrieved customer complaints to answer the user's question. 
    If the context doesn't contain the answer, state that you don't have enough information.
    Keep the answer concise and professional.

    Context: {context}

    Question: {question}

    Answer:"""
    
    prompt = PromptTemplate(template=template, input_variables=["context", "question"])
    
    # 6. Create the Chain
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt}
    )
    
    print("--- Pipeline Loaded Successfully ---")
    return qa_chain

def query_rag(qa_chain, question):
    """Processes a question and returns answer + sources."""
    result = qa_chain.invoke({"query": question})
    
    answer = result['result']
    sources = result['source_documents']
    
    # Format sources for display
    source_text = ""
    for i, doc in enumerate(sources):
        source_text += f"**Source {i+1} (Product: {doc.metadata.get('product', 'N/A')}):**\n{doc.page_content}\n\n"
        
    return answer, source_text

# Simple test if run directly
if __name__ == "__main__":
    try:
        chain = load_rag_pipeline()
        ans, srcs = query_rag(chain, "Why are people complaining about credit cards?")
        print(f"\nAI Answer:\n{ans}")
    except Exception as e:
        print(f"Error: {e}")