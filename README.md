# Complaint Analysis Chatbot (RAG)

A retrieval-augmented assistant for product teams. Ask a question about customer complaints and it answers from the complaints themselves, showing the passages it used.

Built during the 10 Academy AI & Data Engineering fellowship, on the public CFPB complaints dataset.

## How it works

1. **Prepare:** sample the dataset, keep five financial products, and clean the text.
2. **Index:** split into 500-character chunks with 50 overlap, embed with `all-MiniLM-L6-v2`, and store in ChromaDB.
3. **Answer:** retrieve the top 3 chunks and pass them to Mistral-7B-Instruct, which is told to say when the answer isn't there.
4. **Interface:** a Gradio chat with the sources beside each answer.

## Run it

You need a Hugging Face token in `HF_TOKEN`, and the CFPB complaints file at `data/raw/complaints.csv`.

```bash
pip install -r requirements.txt gradio "langchain<1"
python src/task1_preprocessing.py
python src/task2_vector_store.py
python app.py
```

**Status:** a prototype. Preprocessing and indexing are complete. The chat step uses `langchain.chains`, which newer LangChain versions removed, so it needs an older version.

## Next

- Move the chat step to the current LangChain API
- Measure retrieval and answer quality on a fixed set of questions
