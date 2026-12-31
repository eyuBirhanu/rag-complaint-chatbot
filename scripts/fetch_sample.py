"""Rebuild data/sample/complaints.csv: a small, balanced sample of real complaints.

The CFPB stopped publishing complaint texts in August 2026, so this reads a public
copy on Hugging Face (CC0). The sample is committed: you don't need to run this.
"""

import csv
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

API = "https://datasets-server.huggingface.co/rows"
DATASET = "BEE-spoke-data/consumer-finance-complaints"
TOTAL_ROWS = 1_689_573
PAGES = 160  # evenly spaced pages of 100 rows
PER_PRODUCT = 100
MIN_WORDS, MAX_WORDS = 40, 300
OUT = Path(__file__).resolve().parents[1] / "data" / "sample" / "complaints.csv"

# CFPB product name -> name used in this project. The CFPB renamed some over the years.
PRODUCTS = {
    "Credit card": "Credit card",
    "Credit card or prepaid card": "Credit card",
    "Payday loan, title loan, or personal loan": "Personal loan",
    "Payday loan, title loan, personal loan, or advance loan": "Personal loan",
    "Checking or savings account": "Savings account",
    "Money transfer, virtual currency, or money service": "Money transfer",
}


def fetch(offset: int) -> list[dict]:
    query = urllib.parse.urlencode(
        {
            "dataset": DATASET,
            "config": "has-text",
            "split": "train",
            "offset": offset,
            "length": 100,
        }
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(f"{API}?{query}", timeout=60) as response:
                return [item["row"] for item in json.load(response)["rows"]]
        except (urllib.error.URLError, TimeoutError):
            time.sleep(5 * (attempt + 1))
    print(f"Skipped page at {offset}")
    return []


def main() -> None:
    offsets = [i * (TOTAL_ROWS // PAGES) for i in range(PAGES)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        pages = list(pool.map(fetch, offsets))

    kept: dict[str, list] = {name: [] for name in PRODUCTS.values()}
    seen = set()
    for row in (row for page in pages for row in page):
        name = PRODUCTS.get(row["Product"])
        text = " ".join((row["Consumer complaint narrative"] or "").split())
        key = text[:80].lower()  # many complaints reuse the same template letter
        if name and MIN_WORDS <= len(text.split()) <= MAX_WORDS and key not in seen:
            seen.add(key)
            kept[name].append(
                [row["Complaint ID"], row["Date received"][:10], name, row["Issue"], text]
            )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["complaint_id", "date", "product", "issue", "text"])
        for name, rows in kept.items():
            step = max(1, len(rows) // PER_PRODUCT)  # keep the spread over the years
            chosen = rows[::step][:PER_PRODUCT]
            print(f"{name}: {len(chosen)} of {len(rows)} usable")
            writer.writerows(chosen)


if __name__ == "__main__":
    main()
