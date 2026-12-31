"""Measure the search step on fixed questions. No API key needed: `python evaluate.py`

A result counts as correct when the complaint is about the product the question is about.
That is a simple check of relevance, not a human judgement of every complaint.
"""

from src.index import open_store
from src.rag import MAX_DISTANCE, TOP_K, retrieve

ON_TOPIC = {
    "Credit card": [
        "Why are customers unhappy with credit card annual fees?",
        "Problems with credit card rewards and sign-up bonuses",
        "Why was my credit card application denied?",
        "Disputing a charge on a credit card statement",
        "Credit card late fees and interest charges",
    ],
    "Personal loan": [
        "What do borrowers say about payday loan interest?",
        "Personal loan payments that were not applied correctly",
        "Lender took more money from my bank than the loan agreement said",
        "Loan company contacting me about a loan I never took",
        "Problems getting approved for a personal loan",
    ],
    "Savings account": [
        "Why were checking accounts closed without notice?",
        "Bank overdraft fees",
        "Bank is holding my deposit",
        "New account bonus was not paid by the bank",
        "Problems opening a checking account",
    ],
    "Money transfer": [
        "Money sent to a scammer through a payment app",
        "Transfer never arrived to the recipient",
        "Cryptocurrency wallet was hacked",
        "Payment app locked my account with money inside",
        "Refund for an unauthorized mobile wallet transaction",
    ],
}
OFF_TOPIC = [
    "What is the best pizza recipe?",
    "Who won the World Cup in 2022?",
    "How do I train a puppy?",
    "What is the weather in Addis Ababa?",
    "Write a poem about the sea",
    "How does photosynthesis work?",
]


def main() -> None:
    store = open_store()
    first = right = shown = 0
    for product, questions in ON_TOPIC.items():
        product_right = product_shown = 0
        for question in questions:
            found = [doc.metadata["product"] for doc in retrieve(store, question)]
            first += found[:1] == [product]
            product_right += found.count(product)
            product_shown += len(found)
        print(f"{product:16} {product_right}/{product_shown} complaints from the right product")
        right, shown = right + product_right, shown + product_shown
    total = sum(map(len, ON_TOPIC.values()))
    refused = sum(not retrieve(store, question) for question in OFF_TOPIC)
    print(f"\nTop result is the right product: {first}/{total}")
    print(f"All shown complaints:              {right}/{shown} ({right / shown:.0%})")
    print(f"Unrelated questions refused:     {refused}/{len(OFF_TOPIC)}")
    print(f"(up to {TOP_K} complaints, distance limit {MAX_DISTANCE})")


if __name__ == "__main__":
    main()
