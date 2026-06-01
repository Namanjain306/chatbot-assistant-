import streamlit as st
from langgraph_backend import chatbot
from langchain_core.messages import HumanMessage
import uuid

#****************************utiliy function************

def generate_thread_id():
    return str(uuid.uuid4())   # string bana diya (important)

def reset_chat():
    add_threads(st.session_state['thread_id'])
    st.session_state['thread_id'] = generate_thread_id()
    st.session_state['message_history'] = []

def add_threads(thread_id):
    if thread_id not in st.session_state['thread_ids']:   # FIX
        st.session_state['thread_ids'].append(thread_id)

#*********************************session state***************************

if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

if 'thread_id' not in st.session_state:
    st.session_state['thread_id'] = generate_thread_id()

if 'thread_ids' not in st.session_state:
    st.session_state['thread_ids'] = []

add_threads(st.session_state['thread_id'])

CONFIG = {'configurable': {'thread_id': st.session_state['thread_id']}}

# *************** Sidebar UI ***************
st.sidebar.title('LangGraph Chatbot')

if st.sidebar.button('New Chat'):
    reset_chat()

st.sidebar.header('My Conversations')


for thread_id in st.session_state['thread_ids']:
    st.sidebar.button(str(thread_id), key=f"thread_btn_{thread_id}")

# show old messages
for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.text(message['content'])

user_input = st.chat_input('type here')

if user_input:
    st.session_state['message_history'].append({
        'role': 'user',
        'content': user_input
    })

    with st.chat_message('user'):
        st.text(user_input)

    response = chatbot.invoke({
        'messages': [HumanMessage(content=user_input)]
    }, config=CONFIG)

    with st.chat_message('assistant'):
        ai_message = st.write_stream(
            message_chunk.content
            for message_chunk, metadata in chatbot.stream(
                {'messages': [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode='messages'
            )
        )

    st.session_state['message_history'].append({
        'role': 'assistant',
        'content': ai_message
    })