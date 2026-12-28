import gradio as gr

from LLM import generate_rag_answer
from RAGG import initialize_chroma, load_embedding_model


def main():
    model, menu = load_embedding_model(), initialize_chroma()

    def reply(message, _history):
        return generate_rag_answer(message, model, menu)["answer"]

    gr.ChatInterface(
        reply, title="پیشنهاد غذای رستوران",
        textbox=gr.Textbox(placeholder="چه غذایی دوست دارید؟", rtl=True, submit_btn="ارسال", elem_id="question"),
        chatbot=gr.Chatbot(rtl=True, elem_id="chat"),
    ).launch(show_error=True, css="""
        #question textarea, #chat .message :is(p, li) { unicode-bidi: plaintext; text-align: start; }
    """)


if __name__ == "__main__":
    main()
