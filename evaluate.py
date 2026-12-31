"""Measure the chatbot on fixed questions.

python evaluate.py            search quality (no API key needed)
python evaluate.py --answers  written answers too (needs GEMINI_API_KEY, takes a few minutes)

data/eval/questions.json  one half was used to choose the setup, the other half was held out
data/eval/relevance.json  2 = about the question, 1 = partly, 0 = not (graded by an AI model)
"""

import argparse
import json
import math
import os
import re
import time

from src.index import ROOT, open_search
from src.rag import ask, get_llm
from src.search import TOP_K, Search

EVAL = ROOT / "data" / "eval"
JUDGE = "gemini-3.1-flash-lite"  # not the model that writes the answers
PAUSE = 5  # seconds between calls, to stay inside the free tier

SETUPS = {
    "Meaning only": {"hybrid": False, "rerank": False},
    "+ word search": {"hybrid": True, "rerank": False},
    "+ re-ranking": {"hybrid": True, "rerank": True},
}

JUDGE_PROMPT = """Check an answer against the numbered complaints it was written from.

Question: {question}

Complaints:
{complaints}

Answer:
{answer}

Take each sentence of the answer. It is "supported" only if the complaints it cites say
everything in it. A small mistake, or a detail taken from another complaint, makes it unsupported.
Return JSON: {{"declined": true if the answer only says there is not enough information,
"sentences": [{{"supported": true or false, "why": "a few words"}}]}}"""


def gain(grades: list[int]) -> float:
    return sum((2**grade - 1) / math.log2(place + 1) for place, grade in enumerate(grades, 1))


def measure(search: Search, questions: list[str], relevance: dict, **setup) -> dict[str, float]:
    relevant = first = ndcg = ungraded = 0
    for question in questions:
        known = relevance[question]
        found = [doc.metadata["complaint_id"] for doc in search(question, **setup)]
        ungraded += sum(key not in known for key in found)
        grades = [known.get(key, 0) for key in found] + [0] * (TOP_K - len(found))
        relevant += grades.count(2) / TOP_K
        first += grades[0] == 2
        ndcg += gain(grades) / (gain(sorted(known.values(), reverse=True)[:TOP_K]) or 1)
    n = len(questions)
    return {"relevant": relevant / n, "first": first / n, "ndcg": ndcg / n, "ungraded": ungraded}


def evaluate_search(search: Search, questions: dict, relevance: dict) -> None:
    for name, key in {"Used to choose the setup": "choose", "Held out": "held_out"}.items():
        print(f"\n{name} ({len(questions[key])} questions)")
        print(f"{'':16}{'shown relevant':>16}{'top 1 relevant':>16}{'nDCG@4':>9}{'ungraded':>10}")
        for label, setup in SETUPS.items():
            r = measure(search, questions[key], relevance, **setup)
            print(
                f"{label:16}{r['relevant']:>16.0%}{r['first']:>16.0%}"
                f"{r['ndcg']:>9.2f}{r['ungraded']:>10}"
            )
        off = questions[f"off_topic_{key}"]
        print(f"Unrelated questions refused: {sum(not search(q) for q in off)}/{len(off)}")
        print(f"Real questions refused:      {sum(not search(q) for q in questions[key])}")


def judge(client, question: str, answer) -> dict:
    complaints = "\n\n".join(
        f"[{i}] ({doc.metadata['product']}) {doc.metadata['text']}"
        for i, doc in enumerate(answer.sources, 1)
    )
    prompt = JUDGE_PROMPT.format(question=question, complaints=complaints, answer=answer.text)
    config = {"temperature": 0, "response_mime_type": "application/json"}
    return json.loads(
        client.models.generate_content(model=JUDGE, contents=prompt, config=config).text
    )


def evaluate_answers(search: Search, questions: list[str]) -> None:
    from google import genai

    llm = get_llm()
    if llm is None:
        raise SystemExit("Set GEMINI_API_KEY in .env to score the written answers.")
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    total = supported = declined = answered = cited = 0
    print(f"\nWritten answers ({len(questions)} held-out questions, checked by {JUDGE})")
    for question in questions:
        answer = ask(search, llm, question)
        verdict = judge(client, question, answer)
        if verdict["declined"]:
            declined += 1
        else:
            answered += 1
            numbers = {
                int(n)
                for n in re.findall(r"\d+", " ".join(re.findall(r"\[[\d, ]+\]", answer.text)))
            }
            cited += bool(numbers) and numbers <= set(range(1, len(answer.sources) + 1))
            total += len(verdict["sentences"])
            for sentence in verdict["sentences"]:
                supported += sentence["supported"]
                if not sentence["supported"]:
                    print(f"  unsupported: {question} ({sentence['why']})")
        time.sleep(PAUSE)
    print(f"Answered {answered}, said there was not enough information {declined}")
    print(f"Sentences supported by the complaints they cite: {supported}/{total}")
    print(f"Answers that cite only complaints that exist:    {cited}/{answered}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--answers", action="store_true", help="also score the written answers")
    answers = parser.parse_args().answers
    questions = json.loads((EVAL / "questions.json").read_text(encoding="utf-8"))
    relevance = json.loads((EVAL / "relevance.json").read_text(encoding="utf-8"))
    search = open_search()
    evaluate_search(search, questions, relevance)
    if answers:
        from dotenv import load_dotenv

        load_dotenv()
        evaluate_answers(search, questions["held_out"])


if __name__ == "__main__":
    main()
