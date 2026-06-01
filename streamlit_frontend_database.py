import streamlit as st
from langgraph_database_backend import chatbot,retrive_all_threads
from langchain_core.messages import HumanMessage
import uuid

#****************************utiliy function************

def generate_thread_id():
   thread_id = str(uuid.uuid4())
   return thread_id

def reset_chat():
    thread_id = generate_thread_id()
    add_threads(st.session_state['thread_id'])
    st.session_state['thread_id'] = thread_id
    st.session_state['message_history'] = []

def add_threads(thread_id):
    if thread_id not in st.session_state['thread_ids']:
        st.session_state['thread_ids'].append(thread_id)

def load_conversastion(thread_id):
    return chatbot.get_state(
        config={'configurable': {'thread_id':thread_id}}
    ).values['messages']


#*********************************session state***************************
if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

if 'thread_id' not in st.session_state:
    st.session_state['thread_id'] = retrive_all_threads

if 'thread_ids' not in st.session_state:
    st.session_state['thread_ids'] = []

add_threads(st.session_state['thread_id'])

# CONFIG = {'configurable': {'thread_id': st.session_state['thread_id']}}


CONFIG = {
        "configurable": {"thread_id": st.session_state["thread_id"]},
        "metadata": {
            "thread_id": st.session_state["thread_id"]
        },
        "run_name": "chat_turn",
    }
# *************** Sidebar UI ***************
st.sidebar.title('LangGraph Chatbot')

if st.sidebar.button('New Chat'):
    reset_chat()

st.sidebar.header('My Conversations')

for thread_id in st.session_state['thread_ids'][::-1]:
    if st.sidebar.button(str(thread_id), key=f"thread_btn_{thread_id}"):
        st.session_state['thread_id'] = thread_id
        messages = load_conversastion(thread_id)

        temp_messages = []

        for msg in messages:
            if isinstance(msg, HumanMessage):
                role = "user"
            else:
                role = 'assistant'
            temp_messages.append({'role': role, 'content': msg.content})

       
        st.session_state['message_history'] = temp_messages


# show old messages
for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.text(message['content'])


user_input = st.chat_input('type here')

if user_input:
    # store user message
    st.session_state['message_history'].append({
        'role': 'user',
        'content': user_input
    })

    with st.chat_message('user'):
        st.text(user_input)

   
    with st.chat_message('assistant'):
        ai_message = st.write_stream(
            message_chunk.content 
            for message_chunk, metadata in chatbot.stream(
                {'messages': [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode='messages'
            )
        )

    # store AI message
    st.session_state['message_history'].append({
        'role': 'assistant',
        'content': ai_message
    })