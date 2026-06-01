# LangGraph RAG PDF Chatbot

A professional-grade multi-utility PDF chatbot built with **LangGraph**, **Ollama**, **Streamlit**, and **LangChain**. 
Features document ingestion, semantic search, conversation history management, and tool integration (calculator, stock prices, web search).

## 🎯 Features

- **📄 PDF RAG (Retrieval-Augmented Generation)**
  - Upload and index PDFs with FAISS vector store
  - Semantic similarity search on document chunks
  - Conversational Q&A with document context

- **🔧 Multi-Tool Integration**
  - `rag_tool`: Query indexed PDFs with context
  - `calculator`: Perform arithmetic operations
  - `get_stock_price`: Fetch real-time stock quotes (requires API key)
  - Web search via DuckDuckGo

- **💾 Persistent Conversation History**
  - SQLite checkpoint storage
  - Thread-based multi-conversation support
  - Easy session switching

- **🎨 Professional UI**
  - Clean, responsive Streamlit interface
  - Real-time streaming responses
  - Tool execution status indicators
  - Document metadata display

## 📋 Prerequisites

- **Python 3.10+**
- **Ollama** running locally (for LLM inference)
  - Download: https://ollama.ai
  - Ensure `ollama serve` is running before starting the app

## 🚀 Setup

### 1. Clone or navigate to the project
```bash
cd Langgraph_chatbot_with_ui
```

### 2. Create and activate virtual environment
```bash
python -m venv myvenv
# On Windows:
.\myvenv\Scripts\Activate.ps1
# On macOS/Linux:
source myvenv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure environment variables
Copy `.env.example` to `.env` and fill in required values:

```bash
cp .env.example .env
```

Edit `.env`:
```env
# LLM Models (must be available via 'ollama pull')
OLLAMA_CHAT_MODEL=llama3
OLLAMA_EMBED_MODEL=nomic-embed-text

# Optional: Alpha Vantage API key for stock price lookup
ALPHA_VANTAGE_API_KEY=your_key_here
```

### 5. Verify Ollama setup
```bash
# Start Ollama (if not already running)
ollama serve

# In another terminal, pull required models:
ollama pull llama3
ollama pull nomic-embed-text
```

**Note:** If you see error "nomic-embed-text not found", run the pull command above.

## ▶️ Running the App

```bash
python -m streamlit run streamlit_rag_frontend.py
```

The app will start at: **http://localhost:8501**

### Custom port (if 8501 is in use):
```bash
python -m streamlit run streamlit_rag_frontend.py --server.port 8510
```

## 📖 Usage Guide

### Getting Started
1. Open the app in your browser
2. **Upload a PDF** using the "Upload PDF" section in the sidebar
3. Once indexed, start asking questions about your document

### Ask Questions
- Type any question in the chat input
- The chatbot will:
  - Search relevant document sections
  - Generate contextual answers
  - Show tool usage in real-time

### Use Tools
- **Calculator**: `"What's 125 * 8 + 42?"`
- **Stock Price**: `"What's the price of AAPL?"`
- **Web Search**: `"Latest news on artificial intelligence"`
- **RAG Query**: `"What does the document say about...?"`

### Manage Conversations
- Click **"New Chat"** to start a fresh session
- Switch between past conversations in the sidebar
- Each thread maintains separate PDFs and history

## 🏗️ Architecture

```
streamlit_rag_frontend.py       # UI Layer (Streamlit)
          ↓
langgraph_rag_backend.py        # Logic Layer (LangGraph + Tools)
          ↓
Ollama (llama3, nomic-embed)    # Inference + Embeddings
          ↓
FAISS Vector Store               # Document Indexing
SQLite Database                  # Checkpoint Storage
```

## 📦 Project Structure

```
.
├── streamlit_rag_frontend.py       # Main UI application
├── langgraph_rag_backend.py        # Backend logic & RAG pipeline
├── requirements.txt                # Python dependencies
├── .env.example                    # Environment template
├── .env                           # Your configuration (git-ignored)
├── chatbot.db                     # SQLite checkpoint storage
├── myvenv/                        # Virtual environment
└── README.md                      # This file
```

## 🔧 Troubleshooting

### Port already in use
```bash
# Use a different port
python -m streamlit run streamlit_rag_frontend.py --server.port 8510
```

### Ollama connection error
- Ensure `ollama serve` is running
- Check `http://localhost:11434` is accessible
- Verify models are installed: `ollama list`

### PDF indexing fails
- Ensure the PDF is readable and not corrupted
- Try a smaller PDF first to test
- Check available disk space

### LLM responses are slow
- Upgrade Ollama models: `ollama pull llama3` (pulls latest)
- Use a smaller model: `OLLAMA_CHAT_MODEL=tinyllama`

## 📚 Environment Variables Reference

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_CHAT_MODEL` | `llama3` | Chat LLM model name |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | Embedding model name |
| `ALPHA_VANTAGE_API_KEY` | *(optional)* | Stock price API key |

## 🎓 What's Under the Hood

- **LangGraph**: State machine for multi-turn conversations and tool calling
- **LangChain**: LLM integration, text splitting, vector stores
- **FAISS**: Efficient vector similarity search
- **Ollama**: Local LLM inference (no API keys needed)
- **Streamlit**: Rapid UI prototyping

## 💡 Next Steps

- Customize tool functions in `langgraph_rag_backend.py`
- Add new tools following the `@tool` decorator pattern
- Extend the frontend with custom styling in `streamlit_rag_frontend.py`
- Integrate with external APIs (Anthropic Claude, OpenAI, etc.)

## 📝 License

This project is provided as-is for educational and demonstration purposes.

---

**Built with ❤️ using LangGraph, Streamlit, and Ollama**
