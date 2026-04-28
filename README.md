# Policy AI Assistant (RAG System)

A professional Retrieval-Augmented Generation (RAG) system built with Streamlit, FAISS, and Groq (Llama 3).

## 🚀 Features
- **Smart Chunking**: Automatically splits documents into manageable pieces.
- **PII Protection**: Redacts phone numbers and emails before processing.
- **Vector Search**: Uses FAISS for high-speed document retrieval.
- **LLM Reasoning**: Uses Llama 3 via Groq for precise, context-aware answers.
- **Premium UI**: Modern dark-themed interface.

## 🛠️ Installation

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the Application**:
   ```bash
   streamlit run app.py
   ```

## 📂 Project Structure
- `app.py`: The Streamlit frontend and UI logic.
- `rag_engine.py`: The core RAG pipeline (Indexing, Retrieval, LLM).
- `requirements.txt`: List of Python packages required.

## 🔑 Configuration
- You will need a **Groq API Key**. You can get one for free at [console.groq.com](https://console.groq.com/).
- Enter the key in the sidebar of the application.
