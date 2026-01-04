import pandas as pd
import os
import shutil
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

def run_indexing():
    print("--- Starting Task 2: Chunking & Indexing ---")
    
    data_path = 'data/processed/filtered_complaints.csv'
    if not os.path.exists(data_path):
        print("Error: Run Task 1 first.")
        return
        
    df = pd.read_csv(data_path)
    
    # Take a smaller sample for the interim submission to ensure speed
    target_sample_size = 5000 
    
    if len(df) > target_sample_size:
        print(f"Sampling {target_sample_size} records...")
        df_sample = df.sample(n=target_sample_size, random_state=42)
    else:
        df_sample = df
        
    print(f"Processing {len(df_sample)} records...")

    print("Converting to Documents...")
    documents = []
    for _, row in df_sample.iterrows():
        meta = {
            "complaint_id": str(row['Complaint ID']),
            "product": str(row['Product_Clean'])
        }
        documents.append(Document(page_content=str(row['cleaned_narrative']), metadata=meta))

    print("Splitting text...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = text_splitter.split_documents(documents)
    print(f"Created {len(split_docs)} chunks.")

    print("Loading Embedding Model...")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    vector_store_path = "./vector_store"
    if os.path.exists(vector_store_path):
        shutil.rmtree(vector_store_path)
        
    print("Creating Vector Store (ChromaDB)...")
    vector_db = Chroma.from_documents(
        documents=split_docs,
        embedding=embeddings,
        persist_directory=vector_store_path
    )
    print("SUCCESS: Vector store created.")

if __name__ == "__main__":
    run_indexing()