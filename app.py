from dotenv import load_dotenv
import os
import google.generativeai as genai
import gradio as gr


# Load environment variables

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("❌ Error: GEMINI_API_KEY not found in .env file")

# Configure Gemini API
genai.configure(api_key=api_key)


# Load context for RAG

script_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(script_dir, "ai_ml_course_prospectus.txt")

try:
    with open(file_path, "r", encoding="utf-8") as file:
        text_lines = file.readlines()
        text_context = "\n".join(line.strip() for line in text_lines if line.strip())
    print("✅ Context loaded successfully")
except Exception as e:
    print(f"⚠️ Error reading the text file: {e}")
    text_context = "Error extracting text from text file"


# Gemini Response Function

def get_response(message: str, history: list, use_rag: bool = False) -> str:
    """
    Chatbot that supports both memory + optional RAG.
    - message: current user input
    - history: list of {"role": "...", "content": "..."} messages
    - use_rag: if True, include RAG context in system prompt
    """
    print(f"\n➡️ Processing: {message} | RAG={use_rag}")

    if use_rag:
        system_prompt = (
            f"You are Jarvis AI, an assistant built by Prince Theodore.\n"
            f"Use the following context to answer user queries:\n\n{text_context}"
        )
    else:
        system_prompt = (
            "You are an AI Motivational Speaker built by Prince Theodore. "
            "Engage the user with inspiring, encouraging, and thoughtful responses."
        )

    try:
        model = genai.GenerativeModel(
            model_name="gemini-1.5-flash",   
            system_instruction=system_prompt
        )

        # Convert history for Gemini
        gemini_history = []
        for msg in history:
            role = "user" if msg["role"] == "user" else "model"
            gemini_history.append({"role": role, "parts": [msg["content"]]})

        chat = model.start_chat(history=gemini_history)
        response = chat.send_message(message)

        ai_response = getattr(response, "text", str(response))
        print(f"✅ AI response: {ai_response[:100]}...")
        return ai_response

    except Exception as e:
        print(f"❌ Error in get_response: {e}")
        return f"❌ Error: {str(e)}"



# Gradio Response Wrapper

def respond(message, history, use_rag):
    """
    Gradio passes history as list of tuples: [(user, bot), (user, bot), ...]
    We convert that into [{"role": "...", "content": "..."}] for Gemini.
    """
    gemini_history = []
    for user_msg, bot_msg in history:
        if user_msg:
            gemini_history.append({"role": "user", "content": user_msg})
        if bot_msg:
            gemini_history.append({"role": "assistant", "content": bot_msg})

    response = get_response(message, gemini_history, use_rag)

    history.append((message, response))
    return history, history



# Build Gradio UI

with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("<h2 align='center'>🤖 Jarvis AI - Motivational + RAG Chatbot</h2>")

    with gr.Row():
        use_rag = gr.Checkbox(label="Enable RAG Mode (Use AI/ML Course Context)", value=False)

    chatbot = gr.Chatbot(height=400)
    msg = gr.Textbox(placeholder="Type your message here...")
    clear = gr.Button("Clear Chat")

    def user_submit(user_message, chat_history, use_rag):
        return respond(user_message, chat_history, use_rag)

    msg.submit(user_submit, [msg, chatbot, use_rag], [chatbot, chatbot])
    clear.click(lambda: [], None, chatbot)


# Launch App

if __name__ == "__main__":
    demo.launch(debug=True)
