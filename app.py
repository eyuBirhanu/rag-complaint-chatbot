import gradio as gr
from src.rag_pipeline import load_rag_pipeline, query_rag

# Load the pipeline once when app starts
try:
    pipeline = load_rag_pipeline()
except Exception as e:
    pipeline = None
    print(f"CRITICAL ERROR: {e}")

def chat_function(message, history):
    if pipeline is None:
        return "System Error: Vector Store not found or API Token missing.", ""
    
    # Get response from RAG
    answer, sources = query_rag(pipeline, message)
    return answer, sources

# Define the Gradio Interface
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🏦 CrediTrust Financial: Intelligent Complaint Analyzer")
    gr.Markdown("Ask questions about customer complaints (e.g., 'What are the main issues with Money Transfers?')")
    
    with gr.Row():
        with gr.Column(scale=2):
            chatbot = gr.Chatbot(label="CrediTrust AI Analyst")
            msg = gr.Textbox(label="Your Question", placeholder="Type your query here...")
            clear = gr.ClearButton([msg, chatbot])
        
        with gr.Column(scale=1):
            source_display = gr.Textbox(label="Retrieved Evidence (Sources)", interactive=False, lines=20)

    # When user submits, update chatbot AND source display
    def respond(message, chat_history):
        bot_message, sources = chat_function(message, chat_history)
        chat_history.append((message, bot_message))
        return "", chat_history, sources

    msg.submit(respond, [msg, chatbot], [msg, chatbot, source_display])

if __name__ == "__main__":
    demo.launch()