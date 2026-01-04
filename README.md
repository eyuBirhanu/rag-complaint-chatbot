# Intelligent Complaint Analysis Chatbot (RAG)

**Author:** Eyu Birhanu  
**Date:** January 04, 2026

## Project Overview

CrediTrust Financial receives thousands of customer complaints daily. This project aims to build an AI-powered RAG (Retrieval-Augmented Generation) tool that allows Product Managers to ask questions about these complaints in natural language and receive evidence-backed answers.

## Project Structure

- `data/`: Directory for raw and processed datasets (ignored by Git).
- `notebooks/`: Contains EDA visualization plots.
- `src/`: Source code for preprocessing and indexing.
- `vector_store/`: The persisted ChromaDB index (ignored by Git).

## Setup and Installation

1. Clone the repository.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Download the CFPB dataset and place `complaints.csv` in `data/raw/`.

## Tasks Completed (Interim Submission)

### Task 1: EDA & Data Preprocessing

- **Objective:** Clean and filter the raw CFPB dataset.
- **Execution:**
  - **Script:** `src/task1_preprocessing.py`
  - **Strategy:** Loaded a stratified sample to optimize for local memory constraints.
  - **Processing:** Filtered for 5 key financial products, removed empty narratives, and normalized text.
  - **Outputs:** Cleaned CSV and distribution plots saved in `notebooks/`.

### Task 2: Vector Store Creation

- **Objective:** Create embeddings for semantic search.
- **Execution:**
  - **Script:** `src/task2_vector_store.py`
  - **Chunking:** Used `RecursiveCharacterTextSplitter` (500 chars size, 50 overlap).
  - **Embedding:** Implemented `sentence-transformers/all-MiniLM-L6-v2`.
  - **Storage:** Successfully created and persisted a ChromaDB vector index.

## Next Steps

- [ ] Implement the Retriever logic to query the vector store.
- [ ] Integrate the LLM (generation phase).
- [ ] Build the Gradio User Interface.