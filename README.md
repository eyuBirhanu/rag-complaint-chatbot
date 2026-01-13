# 🤖 Intelligent Complaint Analysis Chatbot (RAG)

**Author:** Eyu Birhanu  
**Date:** January 13, 2026

## 📋 Project Overview

CrediTrust Financial receives thousands of customer complaints daily. This project aims to build an AI-powered RAG (Retrieval-Augmented Generation) tool that allows Product Managers to ask questions about these complaints in natural language and receive evidence-backed answers.

## 📂 Project Structure

- `data/`: Directory for raw and processed datasets (ignored by Git).
- `notebooks/`: Contains EDA visualization plots.
- `src/`: Source code modules:
  - `task1_preprocessing.py`: Data cleaning and filtering.
  - `task2_vector_store.py`: Chunking and embedding generation.
  - `rag_pipeline.py`: Logic for retrieval and LLM generation.
- `vector_store/`: The persisted ChromaDB index (ignored by Git).
- `app.py`: The Gradio User Interface entry point.

## 🛠️ Setup and Installation

1. **Clone the repository.**
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Download Data:**
   - Download the CFPB dataset.
   - Place `complaints.csv` in `data/raw/`.

## 🚀 Implementation Status

| Task | Status | Details |
|------|--------|---------|
| **Task 1: EDA & Data Preprocessing** | ✅ Completed | Loaded stratified sample, filtered for 5 key financial products, removed empty narratives, and normalized text. Generated distribution plots. |
| **Task 2: Vector Store Creation** | ✅ Completed | Implemented `RecursiveCharacterTextSplitter` (500/50 chars). Generated embeddings using `sentence-transformers/all-MiniLM-L6-v2` and persisted them in ChromaDB. |
| **Task 3: RAG Core Logic** | ⚠️ Implemented | Logic created to connect Vector Store to Mistral-7B-Instruct via Hugging Face API. Implemented retrieval chain and prompt engineering.<br>_Note: Local execution faced `ModuleNotFoundError` for `langchain.chains` due to env conflict._ |
| **Task 4: User Interface** | ⚠️ Implemented | Built a Gradio web interface to retrieve source text chunks and display AI answers. |

## ⚠️ Known Issues
**Environment Conflict:** The RAG pipeline (`app.py`) may fail to launch locally due to a persistent version mismatch with `langchain.chains` in the current environment. The codebase is designed to function correctly in a clean Python environment with the specified requirements.

## 🏃‍♂️ How to Run

```bash
# 1. Preprocess data
python src/task1_preprocessing.py

# 2. Create Embeddings
python src/task2_vector_store.py

# 3. Launch App
python app.py
```