"""Chat screen. Run `python app.py`, then open http://localhost:7860."""

import gradio as gr
from dotenv import load_dotenv

from src.index import open_search
from src.rag import ask, get_llm

ALL = "All products"
PRODUCTS = [ALL, "Credit card", "Personal loan", "Savings account", "Money transfer"]
EXAMPLES = [
    "Why are customers unhappy with credit card fees?",
    "What goes wrong when people send money?",
    "Why were savings accounts closed or frozen?",
    "What do borrowers say about loan interest?",
]

THEME = gr.themes.Default(primary_hue="emerald", font=["system-ui", "sans-serif"])


def show_sources(sources) -> str:
    if not sources:
        return "No matching complaints."
    return "\n\n---\n\n".join(
        f"**[{i}] {doc.metadata['product']}** · {doc.metadata['issue']}  \n"
        f"Complaint {doc.metadata['complaint_id']}, {doc.metadata['date']}\n\n"
        # Complaint text is user-written: show it as text, never as markup.
        + "> "
        + doc.metadata["text"].translate(ESCAPE)
        for i, doc in enumerate(sources, 1)
    )


ESCAPE = str.maketrans({c: "\\" + c for c in "\\`*_{}[]()#+!|$~"} | {"<": "&lt;", ">": "&gt;"})


def build(search, llm) -> gr.Blocks:
    def respond(question, history, product):
        question = question.strip()
        if not question:
            return "", history, gr.skip()
        answer = ask(search, llm, question, None if product == ALL else product)
        history = history + [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer.text},
        ]
        return "", history, show_sources(answer.sources)

    with gr.Blocks(title="Complaint Analysis Chatbot") as demo:
        gr.Markdown(
            "# Complaint Analysis Chatbot\n"
            "Ask what customers complain about. Every answer comes from real complaints, "
            "shown beside it."
        )
        with gr.Row():
            with gr.Column(scale=3):
                chat = gr.Chatbot(label="Answers", height=340)
                question = gr.Textbox(
                    label="Your question", placeholder=EXAMPLES[0], max_length=500
                )
                with gr.Row():
                    product = gr.Dropdown(PRODUCTS, value=ALL, label="Product")
                    send = gr.Button("Ask", variant="primary")
                gr.Examples(EXAMPLES, question)
            with gr.Column(scale=2):
                gr.Markdown("### Closest complaints")
                sources = gr.Markdown("Ask a question to see them here.", height=640)
        gr.Markdown(
            "Complaints are public CFPB records. They are unverified and are not a "
            "statistical sample."
        )
        inputs, outputs = [question, chat, product], [question, chat, sources]
        question.submit(respond, inputs, outputs)
        send.click(respond, inputs, outputs)
    return demo


if __name__ == "__main__":
    load_dotenv()
    build(open_search(), get_llm()).launch(theme=THEME)
