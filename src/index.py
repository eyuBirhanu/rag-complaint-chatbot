"""Load the complaints, split them into passages and index them for search."""

import csv
import hashlib
import re
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.search import MODELS, Reranker, Search

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "sample" / "complaints.csv"
STORE = ROOT / "vector_store"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
BATCH = 200
FIELDS = ("complaint_id", "date", "product", "issue")
MAX_TEXT = 2500


class FastEmbed(Embeddings):
    """Runs the embedding model on ONNX, so PyTorch isn't needed."""

    def __init__(self, model: str = EMBED_MODEL) -> None:
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model, cache_dir=str(MODELS))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model.embed(texts, batch_size=32)]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def clean(text: str) -> str:
    """Remove the CFPB's XXXX privacy masks and extra spaces."""
    text = re.sub(r"\bX{2,}(?:[/\-.\s]+(?:X{2,}|\d{2,4}))*\b", " ", text)
    text = re.sub(r"\s+([.,;:!?])", r"\1", text)
    return " ".join(text.split())


def load_passages(path: Path = SAMPLE) -> list[Document]:
    with path.open(encoding="utf-8", newline="") as f:
        complaints = [
            Document(
                page_content=text,
                # `text` keeps the whole complaint: search uses passages, people read all of it.
                metadata={k: row[k] for k in FIELDS} | {"text": text[:MAX_TEXT]},
            )
            for row in csv.DictReader(f)
            if (text := clean(row["text"]))
        ]
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    passages = splitter.split_documents(complaints)
    for doc in passages:
        # Search on the product and issue too: a passage rarely repeats which product it is about.
        doc.page_content = f"{doc.metadata['product']}. {doc.metadata['issue']}. {doc.page_content}"
    return passages


def open_search(
    path: Path = STORE,
    embeddings: Embeddings | None = None,
    data: Path = SAMPLE,
    reranker: Reranker | None = None,
) -> Search:
    """Open the index, building it the first time."""
    passages = load_passages(data)
    # The name depends on the model and passages, so a change never reuses an old index.
    content = "\n".join([EMBED_MODEL, *(p.page_content for p in passages)])
    version = hashlib.sha256(content.encode()).hexdigest()
    store = Chroma(
        collection_name=f"complaints-{version[:12]}",
        embedding_function=embeddings or FastEmbed(),
        persist_directory=str(path),
        collection_metadata={"hnsw:space": "cosine"},
    )
    if len(store.get(include=[])["ids"]) != len(passages):  # new, or a build that was interrupted
        store.reset_collection()
        for start in range(0, len(passages), BATCH):
            store.add_documents(passages[start : start + BATCH])
    return Search(store, passages, reranker)
