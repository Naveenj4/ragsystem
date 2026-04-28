import streamlit as st
import os
from rag_engine import RAGEngine
import tempfile
from dotenv import load_dotenv

# Load .env file if it exists
load_dotenv()
# --- Page Config ---
st.set_page_config(
    page_title="Advanced RAG System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom Styling ---
st.markdown("""
<style>
    .main {
        background-color: #0f1116;
    }
    .stApp {
        background: linear-gradient(135deg, #0f1116 0%, #1a1d24 100%);
        color: #e0e0e0;
    }
    .stSidebar {
        background-color: #16191f !important;
    }
    .stButton>button {
        width: 100%;
        border-radius: 8px;
        background: linear-gradient(90deg, #6366f1 0%, #8b5cf6 100%);
        color: white;
        border: none;
        padding: 0.5rem 1rem;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(99, 102, 241, 0.4);
    }
    .css-1d391kg {
        background-color: #16191f;
    }
    .stTextInput>div>div>input {
        background-color: #1a1d24;
        color: white;
        border: 1px solid #30363d;
    }
    .chat-bubble {
        padding: 1rem;
        border-radius: 12px;
        margin-bottom: 1rem;
        max-width: 80%;
    }
    .user-bubble {
        background-color: #2d333b;
        margin-left: auto;
        border-bottom-right-radius: 2px;
    }
    .assistant-bubble {
        background-color: #161b22;
        border-bottom-left-radius: 2px;
        border: 1px solid #30363d;
    }
    .source-tag {
        font-size: 0.8rem;
        color: #8b949e;
        margin-top: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# --- Initialization ---
if "engine" not in st.session_state:
    st.session_state.engine = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "processed" not in st.session_state:
    st.session_state.processed = False

# --- Sidebar ---
with st.sidebar:
    st.title("⚡ RAG Control")
    st.markdown("---")
    
    # API key is now handled internally via .env or environment variables
    api_key = os.getenv("GROQ_API_KEY", "")
    
    st.markdown("### 📁 Document Upload")
    uploaded_files = st.file_uploader("Upload Text Files (.txt)", type=["txt"], accept_multiple_files=True)
    
    if st.button("🚀 Build Vector Index"):
        if not api_key:
            st.error("Error: `GROQ_API_KEY` not found in environment or .env file.")
        elif not uploaded_files:
            st.warning("Please upload at least one .txt file")
        else:
            with st.spinner("Analyzing and Indexing Documents..."):
                engine = RAGEngine(api_key=api_key)
                
                docs = []
                for uploaded_file in uploaded_files:
                    content = uploaded_file.read().decode("utf-8")
                    docs.append({"text": content, "source": uploaded_file.name})
                
                num_chunks = engine.process_documents(docs)
                st.session_state.engine = engine
                st.session_state.processed = True
                st.success(f"Indexed {len(uploaded_files)} files into {num_chunks} chunks!")

    if st.session_state.processed:
        st.info("System Ready")
    
    st.markdown("---")
    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# --- Main UI ---
st.title("🧠 Advanced Vector RAG System")
st.markdown("Knowledge retrieval and contextual reasoning across your documents.")

# Welcome screen if no docs processed
if not st.session_state.processed:
    st.info("👈 Upload and index documents in the sidebar to begin.")
    
    # Showcase features
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("### 🔒 Secure")
        st.write("Automatic PII redaction (phones, emails) before processing.")
    with col2:
        st.markdown("### ⚡ Fast")
        st.write("FAISS-powered vector search for near-instant retrieval.")
    with col3:
        st.markdown("### 🧠 Intelligent")
        st.write("Powered by Llama 3 via Groq for high-accuracy answers.")

# Chat Display
for message in st.session_state.messages:
    if message["role"] == "user":
        st.markdown(f'<div class="chat-bubble user-bubble">{message["content"]}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="chat-bubble assistant-bubble">{message["content"]}</div>', unsafe_allow_html=True)

# Chat Input
if st.session_state.processed:
    if prompt := st.chat_input("Ask a question about the documents..."):
        # Add user message to history
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Display user message immediately
        st.markdown(f'<div class="chat-bubble user-bubble">{prompt}</div>', unsafe_allow_html=True)
        
        with st.spinner("Retrieving and generating..."):
            try:
                # 1. Retrieval Pipeline
                query_result = st.session_state.engine.query_pipeline(prompt)
                
                # 2. LLM Call
                answer_data = st.session_state.engine.ask_llm(query_result)
                
                # Format Response
                response_content = f"""
                **Answer:** {answer_data.answer}
                
                <div class="source-tag">
                📍 **Source:** {answer_data.source} | **Confidence:** {int(answer_data.confidence * 100)}%
                </div>
                """
                
                # Add assistant message to history
                st.session_state.messages.append({"role": "assistant", "content": response_content})
                
                # Display assistant message
                st.markdown(f'<div class="chat-bubble assistant-bubble">{response_content}</div>', unsafe_allow_html=True)
                
                # Optional: Show retrieved context in expander
                with st.expander("🔍 View Retrieved Context"):
                    for i, chunk in enumerate(query_result.retrieved_chunks):
                        st.markdown(f"**Chunk {i+1} (Score: {chunk['score']:.4f})**")
                        st.text(chunk['text'])
                        st.markdown("---")
                        
            except Exception as e:
                error_msg = f"⚠️ Error: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})

else:
    st.chat_input("Upload documents first...", disabled=True)
