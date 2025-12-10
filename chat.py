import traceback
from dotenv import load_dotenv
import gradio as gr

from langchain_community.vectorstores import Chroma
from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI,
)

# Load environment variables (.env -> GOOGLE_API_KEY)
load_dotenv()

CHROMA_DIR = "chroma_db"


def get_retriever():
    """Load Chroma vector DB and get a retriever."""
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001"
    )

    vectordb = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
    )

    retriever = vectordb.as_retriever(search_kwargs={"k": 4})
    return retriever


retriever = get_retriever()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",  
    temperature=0.2,
)



def build_prompt(question: str, context: str) -> str:
    """Create a prompt that tells the model how to use the context."""
    return f"""
You are a helpful AI assistant. Use ONLY the information in the context below
to answer the user's question. If the answer is not in the context, say you
don't know based on the provided documents.

CONTEXT:
{context}

QUESTION:
{question}

Answer clearly and concisely.
"""


def normalize_content(raw_content):
    """
    Gemini sometimes returns content as a string, sometimes as a list of parts.
    This converts it into a plain string safely.
    """
    if isinstance(raw_content, str):
        return raw_content

    # If it's a list of parts (newer SDK style)
    try:
        parts = []
        for part in raw_content:
            # part might be a dict or an object with .text
            if hasattr(part, "text"):
                parts.append(part.text)
            elif isinstance(part, dict) and "text" in part:
                parts.append(part["text"])
            else:
                parts.append(str(part))
        return "\n".join(parts)
    except Exception:
        return str(raw_content)


def chat_fn(message, history):
    """Gradio callback for each user message."""
    try:
        # 1. Retrieve relevant docs
        docs = retriever.invoke(message)

        if not docs:
            return "I couldn't find any relevant content in your documents for that question."

        # 2. Build context string
        context = "\n\n".join(getattr(doc, "page_content", "") for doc in docs)

        if not context.strip():
            return "Your documents seem to be empty or unreadable. Please check the files in the data/ folder."

        # 3. Build final prompt
        prompt = build_prompt(message, context)

        # 4. Ask Gemini
        response = llm.invoke(prompt)
        answer = normalize_content(response.content)

        # 5. Show sources (file names) at bottom
        sources = {str(doc.metadata.get("source", "Unknown")) for doc in docs}
        if sources:
            answer += "\n\nSources:\n" + "\n".join(f"- {s}" for s in sources)

        return answer

    except Exception as e:
        # This prints the full traceback in your terminal so we can debug
        print("\n===== EXCEPTION IN chat_fn =====")
        traceback.print_exc()
        print("================================\n")
        return f"Something went wrong on the server: {e}"


def main():
    with gr.Blocks() as demo:
        gr.Markdown("# 📚 RAG Chatbot (Gemini + Chroma)")
        gr.Markdown("Ask questions based on the documents in the `data/` folder.")

        gr.ChatInterface(
            fn=chat_fn,
            title="RAG Chatbot",
            textbox=gr.Textbox(placeholder="Ask me something from your docs..."),
        )

    demo.launch()


if __name__ == "__main__":
    main()
