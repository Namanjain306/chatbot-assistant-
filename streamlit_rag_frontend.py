"""
LangGraph RAG PDF Chatbot Frontend
A professional Streamlit interface for multi-utility PDF chat with tools integration.
Features: PDF upload, RAG queries, calculator, stock prices, web search, and conversation history.
"""

import uuid
import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from langgraph_rag_backend import (
    chatbot,
    ingest_pdf,
    retrieve_all_threads,
    thread_document_metadata,
    get_displayable_messages,
)


# ============================================================================
# PAGE CONFIGURATION
# ============================================================================
st.set_page_config(
    page_title="LangGraph RAG Chatbot",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for better styling
st.markdown(
    """
    <style>
    .main-header { font-size: 2.5rem; font-weight: 700; margin-bottom: 1rem; }
    .subheader { font-size: 1.2rem; color: #555; margin-bottom: 0.5rem; }
    .doc-meta { font-size: 0.85rem; color: #888; font-style: italic; }
    .tool-badge { display: inline-block; background-color: #e3f2fd; 
                  padding: 0.3rem 0.6rem; border-radius: 0.25rem; 
                  font-size: 0.85rem; margin-top: 0.5rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================
def generate_thread_id() -> str:
    """Generate a unique conversation thread ID."""
    return str(uuid.uuid4())


def add_thread(thread_id: str) -> None:
    """Register a thread in the session state."""
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


def reset_chat() -> None:
    """Create a new chat session."""
    thread_id = generate_thread_id()
    st.session_state["thread_id"] = thread_id
    add_thread(thread_id)
    st.session_state["message_history"] = []


def load_conversation(thread_id: str) -> list:
    """Load user and assistant messages for a given thread (tool messages filtered)."""
    messages = get_displayable_messages(thread_id)
    return messages


# ============================================================================
# SESSION STATE INITIALIZATION
# ============================================================================
if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = retrieve_all_threads()

if "ingested_docs" not in st.session_state:
    st.session_state["ingested_docs"] = {}

add_thread(st.session_state["thread_id"])

# Local session variables
thread_key = str(st.session_state["thread_id"])
thread_docs = st.session_state["ingested_docs"].setdefault(thread_key, {})
threads = st.session_state["chat_threads"][::-1]  # Reverse for recent first
selected_thread = None


# ============================================================================
# SIDEBAR: NAVIGATION & DOCUMENT MANAGEMENT
# ============================================================================
with st.sidebar:
    st.markdown("# 📚 LangGraph RAG Chatbot")
    st.divider()

    # Current Session Info
    col1, col2 = st.columns([3, 1])
    with col1:
        st.caption("**Current Session**")
        st.code(thread_key[:8] + "...", language="text")
    with col2:
        if st.button("🔄", help="Refresh threads", use_container_width=True):
            st.rerun()

    # New Chat Button
    if st.button("➕ New Chat", use_container_width=True, type="primary"):
        reset_chat()
        st.rerun()

    st.divider()

    # Document Management Section
    st.subheader("📄 Document Management")

    if thread_docs:
        latest_doc = list(thread_docs.values())[-1]
        with st.status("✅ Document Loaded", state="complete"):
            st.write(f"**File:** {latest_doc.get('filename')}")
            col1, col2 = st.columns(2)
            col1.metric("Pages", latest_doc.get('documents'))
            col2.metric("Chunks", latest_doc.get('chunks'))
    else:
        st.info("📭 No document indexed yet. Upload a PDF to get started.")

    # PDF Upload
    st.subheader("📤 Upload PDF")
    uploaded_pdf = st.file_uploader(
        "Select a PDF file",
        type=["pdf"],
        help="Upload a PDF to enable document-based Q&A",
    )

    if uploaded_pdf:
        if uploaded_pdf.name in thread_docs:
            st.warning(f"✓ **{uploaded_pdf.name}** is already processed.")
        else:
            with st.status("🔄 Indexing PDF...", expanded=True) as status_box:
                try:
                    summary = ingest_pdf(
                        uploaded_pdf.getvalue(),
                        thread_id=thread_key,
                        filename=uploaded_pdf.name,
                    )
                    thread_docs[uploaded_pdf.name] = summary
                    status_box.update(
                        label="✅ PDF Indexed Successfully",
                        state="complete",
                        expanded=False,
                    )
                    st.success(
                        f"📄 **{uploaded_pdf.name}** indexed with "
                        f"{summary['chunks']} chunks from {summary['documents']} pages"
                    )
                except ValueError as e:
                    status_box.update(
                        label="❌ PDF Indexing Failed",
                        state="error",
                        expanded=True,
                    )
                    st.error(str(e))
                except Exception as e:
                    status_box.update(
                        label="❌ Unexpected Error",
                        state="error",
                        expanded=True,
                    )
                    st.error(f"❌ Unexpected error: {str(e)[:150]}")

    st.divider()

    # Conversation History Section
    st.subheader("💬 Conversation History")
    if not threads:
        st.info("No past conversations yet. Start a new chat!")
    else:
        # Show thread count
        st.caption(f"**{len(threads)} conversation(s) available**")
        
        for idx, thread_id in enumerate(threads[:10]):  # Show last 10
            thread_preview = str(thread_id)[:12] + "..."
            if st.button(
                f"📌 {thread_preview}",
                key=f"side-thread-{thread_id}",
                use_container_width=True,
            ):
                selected_thread = thread_id


# ============================================================================
# MAIN CHAT AREA
# ============================================================================
st.markdown("## 💬 Chat")

# Display chat history
message_container = st.container()
with message_container:
    for message in st.session_state["message_history"]:
        with st.chat_message(message["role"]):
            st.write(message["content"])

# User input and response
user_input = st.chat_input("e.g., 'What does the document say about...?'")

if user_input:
    # Append user message to history
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    
    # Display user message
    with st.chat_message("user"):
        st.write(user_input)

    # Prepare chat config
    config = {
        "configurable": {"thread_id": thread_key},
        "metadata": {"thread_id": thread_key},
        "run_name": "chat_turn",
    }

    # Stream assistant response
    with st.chat_message("assistant"):
        status_holder = {"box": None}

        def stream_response():
            """Stream AI responses and tool calls."""
            for message_chunk, _ in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=config,
                stream_mode="messages",
            ):
                # Handle tool messages
                if isinstance(message_chunk, ToolMessage):
                    tool_name = getattr(message_chunk, "name", "tool")
                    if status_holder["box"] is None:
                        status_holder["box"] = st.status(
                            f"🔧 Calling {tool_name}...", expanded=True
                        )
                    else:
                        status_holder["box"].update(
                            label=f"🔧 Calling {tool_name}...",
                            state="running",
                            expanded=True,
                        )

                # Yield AI content
                if isinstance(message_chunk, AIMessage):
                    yield message_chunk.content

        # Display streamed response
        ai_message = st.write_stream(stream_response())

        # Close tool status
        if status_holder["box"] is not None:
            status_holder["box"].update(
                label="✅ Tool completed",
                state="complete",
                expanded=False,
            )

    # Append assistant message to history
    st.session_state["message_history"].append(
        {"role": "assistant", "content": ai_message}
    )

    # Display document metadata after response
    doc_meta = thread_document_metadata(thread_key)
    if doc_meta:
        st.markdown(
            f'<p class="doc-meta">📄 Using: '
            f'{doc_meta.get("filename")} '
            f'({doc_meta.get("chunks")} chunks, {doc_meta.get("documents")} pages)</p>',
            unsafe_allow_html=True,
        )

st.divider()

# ============================================================================
# CONVERSATION SWITCHING
# ============================================================================
if selected_thread:
    st.session_state["thread_id"] = selected_thread
    messages = load_conversation(selected_thread)

    # Convert to display format (only user and assistant messages)
    temp_messages = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            role = "user"
        elif isinstance(msg, AIMessage):
            role = "assistant"
        else:
            continue  # Skip any other message types
        temp_messages.append({"role": role, "content": msg.content})

    st.session_state["message_history"] = temp_messages
    st.session_state["ingested_docs"].setdefault(str(selected_thread), {})
    st.rerun()
