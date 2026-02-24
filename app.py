import gradio as gr
import traceback
import os
import sys
import socket
from dotenv import load_dotenv

# ======================================================
# Environment setup
# ======================================================
load_dotenv()

if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

print("=" * 60)
print("STARTING COLLEGE CHATBOT")
print("=" * 60)

api_key_env = os.getenv("OPENAI_API_KEY")
if api_key_env:
    print("[OK] OPENAI_API_KEY found in environment")
else:
    print("[WARNING] OPENAI_API_KEY not set")

current_api_key = api_key_env
chat_chain = None

# ======================================================
# Chain loader
# ======================================================
def get_chain(api_key=None):
    global chat_chain, current_api_key

    if api_key and api_key != current_api_key:
        current_api_key = api_key
        chat_chain = None

    if not current_api_key:
        return None

    if chat_chain:
        return chat_chain

    print("[INIT] Loading chain...")
    try:
        from chains import load_chain
        chat_chain = load_chain(current_api_key)
        print("[OK] Chain loaded successfully")
        return chat_chain
    except Exception as e:
        print("[ERROR] Failed to load chain:", e)
        traceback.print_exc()
        return None

# ======================================================
# API key setter
# ======================================================
def set_api_key(api_key):
    global current_api_key, chat_chain

    if not api_key or not api_key.strip():
        return "**Please enter a valid API key**"

    api_key = api_key.strip()
    if not api_key.startswith("sk-"):
        return "**Invalid API key format**"

    current_api_key = api_key
    chat_chain = None

    test_chain = get_chain(api_key)
    if test_chain:
        return "**API key saved successfully**"
    return "**Failed to initialize with this API key**"

# ======================================================
# Chat response
# ======================================================
def respond(message, history):
    if not message or not message.strip():
        return history, ""

    if not current_api_key:
        history.append({"role": "user", "content": message})
        history.append({
            "role": "assistant",
            "content": "Please configure your OpenAI API key first."
        })
        return history, ""

    chain = get_chain()
    if not chain:
        history.append({"role": "user", "content": message})
        history.append({
            "role": "assistant",
            "content": "Unable to load chatbot. Please check your API key."
        })
        return history, ""

    try:
        result = chain.invoke({"question": message})
        answer = result if isinstance(result, str) else str(result)
    except Exception as e:
        answer = f"Error: {str(e)}"
        traceback.print_exc()

    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": answer})
    return history, ""

def clear_chat():
    return [], ""

# ======================================================
# UI
# ======================================================
with gr.Blocks(
    title="College Information Chatbot",
    theme=gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="gray",
        neutral_hue="slate"
    ),
    css="""
        .container { max-width: 1100px; margin: auto; }
        footer { display: none !important; }
    """
) as demo:

    # Header
    gr.Markdown(
        """
        <div class="container" style="text-align:center;">
            <h1>City Tech Academic Advisor</h1>
            <p>Get accurate information about admissions, programs, and campus life</p>
        </div>
        """
    )

    gr.Markdown("---")

    # API Key
    gr.Markdown("### API Configuration")

    with gr.Row():
        api_key_input = gr.Textbox(
            label="OpenAI API Key",
            type="password",
            placeholder="sk-********************************",
            value=current_api_key if current_api_key else "",
            scale=5
        )
        api_key_btn = gr.Button(
            "Save API Key",
            variant="primary",
            min_width=160
        )

    api_status = gr.Markdown(
        "**API key not set**" if not current_api_key else "**API key is configured**"
    )

    api_key_btn.click(
        set_api_key,
        inputs=[api_key_input],
        outputs=[api_status]
    )

    gr.Markdown("---")

    # Quick prompts
    with gr.Accordion("Quick Questions", open=False):
        with gr.Row():
            q1 = gr.Button("Available Programs")
            q2 = gr.Button("Admission Process")
            q3 = gr.Button("Eligibility Requirements")
        with gr.Row():
            q4 = gr.Button("Tuition Fees")
            q5 = gr.Button("Application Deadlines")
            q6 = gr.Button("Scholarships")

    # Chat
    gr.Markdown("### Chat")

    chatbot = gr.Chatbot(height=520, show_label=False)

    with gr.Row():
        msg = gr.Textbox(
            placeholder="Type your question here...",
            lines=2,
            scale=6
        )
        send_btn = gr.Button("Send", variant="primary", min_width=120)

    clear_btn = gr.Button("Clear Conversation", variant="secondary")

    # About
    with gr.Accordion("About This Chatbot", open=False):
        gr.Markdown(
            """
            This chatbot provides official college-related information including:

            - Programs and courses  
            - Admissions and eligibility  
            - Fees and scholarships  
            - Academic schedules  
            - Campus facilities  

            Responses are generated using the college knowledge base.
            """
        )

    # Events
    q1.click(lambda h: respond("What programs are offered?", h), chatbot, [chatbot, msg])
    q2.click(lambda h: respond("How can I apply for admission?", h), chatbot, [chatbot, msg])
    q3.click(lambda h: respond("What are the eligibility requirements?", h), chatbot, [chatbot, msg])
    q4.click(lambda h: respond("What are the tuition fees?", h), chatbot, [chatbot, msg])
    q5.click(lambda h: respond("What are the application deadlines?", h), chatbot, [chatbot, msg])
    q6.click(lambda h: respond("Are scholarships available?", h), chatbot, [chatbot, msg])

    send_btn.click(respond, [msg, chatbot], [chatbot, msg], queue=False)
    msg.submit(respond, [msg, chatbot], [chatbot, msg], queue=False)
    clear_btn.click(clear_chat, None, [chatbot, msg], queue=False)

# ======================================================
# Launch
# ======================================================
def find_port(start=7860, end=7900):
    for p in range(start, end):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", p)) != 0:
                return p
    return 0

if __name__ == "__main__":
    port = find_port()
    print("=" * 60)
    print("Launching College Chatbot")
    print("=" * 60)

    demo.launch(
        server_name="127.0.0.1",
        server_port=port if port else None,
        inbrowser=True,
        show_error=True,
        quiet=False
    )
