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

Open http://localhost:7860. The first start downloads a small search model (about 80 MB) and builds the index.

Without a key, the app only shows the closest complaints. For written answers, copy `.env.example` to `.env` and add a [Gemini API key](https://aistudio.google.com/api-keys). It has a free tier. On the free tier, Google may use what you send to improve its products.

## How it works

1. **Prepare:** remove the `XXXX` privacy masks and split each complaint into passages of up to 800 characters.
2. **Index:** embed each passage with its product and issue using `all-MiniLM-L6-v2` (ONNX, so no PyTorch), and store it in ChromaDB.
3. **Search:** find the closest passages, drop weak matches, and keep up to 4 different complaints.
4. **Answer:** Gemini Flash-Lite, called through LangChain, answers from those complaints only and cites them as `[1]`.

## Keeping answers honest

- If nothing relevant is found, it says so and never calls the AI model.
- Complaints are treated as data: the model is told to ignore instructions inside them.
- They are unverified claims, so answers should say "customers report".
- If the AI model fails, you still see the complaints.

## Search quality

`python evaluate.py` asks 20 product questions and 6 unrelated ones:

| Check | Result |
|---|---|
| Top complaint is about the right product | 18 of 20 |
| All shown complaints are about the right product | 71 of 80 (89%) |
| Unrelated questions refused | 6 of 6 |

Adding the product and issue to each passage raised the second number from 80% to 89%.

**Limits:** These questions were written while building it, and "right product" is only a simple check of relevance. 8 written answers were compared with their complaints: the facts matched, except one sentence that mixed two complaints together, and it declined the 3 questions the complaints could not answer. That is a spot check, not a score. A question about a nearby topic, such as mortgages, can still return loosely related complaints.

## Data

Public complaints sent to the US Consumer Financial Protection Bureau (CC0), from 2015 to 2024. The CFPB stopped publishing complaint texts in August 2026, so `scripts/fetch_sample.py` reads a [public copy](https://huggingface.co/datasets/BEE-spoke-data/consumer-finance-complaints). The sample has 100 complaints per product, so it doesn't show how common each problem is.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

They need no network or API key.
