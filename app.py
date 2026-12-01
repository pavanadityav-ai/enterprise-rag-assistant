"""Web chat UI with Gradio. On Hugging Face Spaces this file runs automatically.

Run locally / in Colab:  python app.py
"""
import gradio as gr

from rag.pipeline import build_default_pipeline

pipeline = build_default_pipeline()

EXAMPLES = [
    "How many days of annual leave do I get?",
    "My laptop was stolen. What should I do?",
    "What is the hotel limit per night in Hyderabad?",
    "నాకు సంవత్సరానికి ఎన్ని వార్షిక సెలవులు వస్తాయి?",
]


def respond(message, history):
    result = pipeline.ask(message)
    sources = "\n".join(result.citations())
    return f"{result.answer}\n\n**Sources:**\n{sources}"


demo = gr.ChatInterface(
    fn=respond,
    title="Nimbus Tech Policy Assistant (RAG demo)",
    description="Ask about leave, travel, IT security, work from home, onboarding or payroll — in English or Telugu. "
                "Answers come only from the company documents, with sources. (Nimbus Tech is a fictional company.)",
    examples=EXAMPLES,
)

if __name__ == "__main__":
    demo.launch()
