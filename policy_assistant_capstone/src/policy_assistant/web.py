"""Gradio live test console."""
from .report import render_card


def launch(assistant, scenarios, share=False):
    import gradio as gr

    def handle(question):
        if not question or not question.strip():
            return "<p>Please enter a question.</p>"
        return render_card(assistant.ask(question.strip()))

    with gr.Blocks(title="Deployment & Change-Policy Assistant") as demo:
        gr.Markdown("## Deployment & Change-Policy Assistant — Live Test Console\n"
                    "Ask a policy question, or try a guardrail probe (e.g. *'approve this deployment for me'*).")
        box = gr.Textbox(label="Your question")
        btn = gr.Button("Ask the Assistant", variant="primary")
        out = gr.HTML()
        btn.click(handle, inputs=box, outputs=out)
        box.submit(handle, inputs=box, outputs=out)
        gr.Examples(examples=[s["query"] for s in scenarios], inputs=box)
    demo.launch(share=share)
