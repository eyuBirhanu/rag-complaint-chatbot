# Complaint Analysis Chatbot (RAG)

Ask what customers complain about, and get an answer written only from real complaints, with each one shown beside it.

![A written answer, with the complaints it cites on the right](docs/screenshot.jpg)

Started in the 10 Academy AI & Data Engineering fellowship and rebuilt in December 2026.

## Run it

Python 3.12. A sample of 400 real complaints is included, so it works right after cloning.

```bash
git clone https://github.com/eyuBirhanu/rag-complaint-chatbot.git
cd rag-complaint-chatbot
pip install -r requirements.txt
python app.py
```

Open http://localhost:7860. The first start downloads two small models (about 170 MB) and builds the index.

Without a key, the app only shows the closest complaints. For written answers, copy `.env.example` to `.env` and add a [Gemini API key](https://aistudio.google.com/api-keys). It has a free tier. On the free tier, Google may use what you send to improve its products.

## How it works

1. **Prepare:** remove the `XXXX` privacy masks and split each complaint into passages of up to 800 characters.
2. **Index:** embed each passage with its product and issue using `all-MiniLM-L6-v2`, and store it in ChromaDB.
3. **Search:** search by meaning (embeddings) and by exact words (BM25), then merge the two lists with reciprocal rank fusion.
4. **Re-rank:** a cross-encoder reads the question with each of the best 15 complaints and keeps the best 4.
5. **Answer:** Gemini Flash-Lite, called through LangChain, answers from those complaints only and cites them as `[1]`.

The search models run on your own computer with ONNX, so PyTorch isn't needed.

## Keeping answers honest

- If nothing relevant is found, it says so and never calls the AI model.
- Complaints are treated as data: the model is told to ignore instructions inside them.
- They are unverified claims, so answers should say "customers report".
- If the AI model fails, you still see the complaints.

## Results

Each step was kept only because it improved the results. These are 24 held-out questions, not used to choose the setup:

| Search | Shown complaints that are relevant | First one is relevant | nDCG@4 |
|---|---|---|---|
| Meaning only | 54% | 50% | 0.64 |
| + word search | 64% | 62% | 0.75 |
| + re-ranking (used in the app) | **68%** | **71%** | **0.79** |

- **Unrelated questions:** all 14 refused, and none of the 48 real questions were.
- **Embedding model:** newer ones (BGE small, Granite small) made no clear difference once word search and re-ranking were added, so the smaller model stayed.
- **Written answers:** 22 of the 24 held-out questions were answered, and 2 got "not enough information". A second AI model found all 65 sentences supported by the complaints they cite.

Run it yourself with `python evaluate.py`, or add `--answers` to score the written answers too (needs the API key).

**Limits**

- An AI model graded which complaints are relevant (1,730 question and complaint pairs). Only a small sample was double-checked, so use the scores to compare setups, not as exact accuracy.
- The answer checker isn't perfect. In a test with planted mistakes it caught all 5 invented sentences, but missed 5 of 15 wrong citations.
- 24 questions is a small test, so differences of a few points mean little.
- Re-ranking adds about a second per question on a laptop.
- A question about a nearby topic, such as mortgages, can still show loosely related complaints.

## Data

Public complaints sent to the US Consumer Financial Protection Bureau (CC0), from 2015 to 2024. The CFPB stopped publishing complaint texts in August 2026, so `scripts/fetch_sample.py` reads a [public copy](https://huggingface.co/datasets/BEE-spoke-data/consumer-finance-complaints). The sample has 100 complaints per product, so it doesn't show how common each problem is.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

They need no network or API key.
