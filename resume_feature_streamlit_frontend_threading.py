import streamlit as st
from langgraph_tool_bakend import chatbot
from langchain_core.messages import HumanMessage, AIMessage
import uuid


# **************************** utility functions ****************************

def generate_thread_id():
    return str(uuid.uuid4())


def add_threads(thread_id):
    if thread_id not in st.session_state['thread_ids']:
        st.session_state['thread_ids'].append(thread_id)


def reset_chat():
    thread_id = generate_thread_id()
    add_threads(thread_id)

    st.session_state['thread_id'] = thread_id
    st.session_state['message_history'] = []


def load_conversation(thread_id):

    state = chatbot.get_state(
        config={
            'configurable': {
                'thread_id': thread_id
            }
        }
    )

    return state.values.get('messages', [])


# **************************** session state ****************************

if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

if 'thread_id' not in st.session_state:
    st.session_state['thread_id'] = generate_thread_id()

if 'thread_ids' not in st.session_state:
    st.session_state['thread_ids'] = []

add_threads(st.session_state['thread_id'])

CONFIG = {
    'configurable': {
        'thread_id': st.session_state['thread_id']
    }
}


# **************************** Sidebar UI ****************************

st.sidebar.title('LangGraph Chatbot')

if st.sidebar.button('New Chat'):
    reset_chat()

st.sidebar.header('My Conversations')


for thread_id in st.session_state['thread_ids'][::-1]:

    if st.sidebar.button(
        str(thread_id),
        key=f"thread_btn_{thread_id}"
    ):

        st.session_state['thread_id'] = thread_id

        messages = load_conversation(thread_id)

        temp_messages = []

        for msg in messages:

            if isinstance(msg, HumanMessage):
                role = "user"

            elif isinstance(msg, AIMessage):
                role = "assistant"

            else:
                continue

            temp_messages.append({
                'role': role,
                'content': msg.content
            })

        st.session_state['message_history'] = temp_messages


# **************************** show old messages ****************************

for message in st.session_state['message_history']:

    with st.chat_message(message['role']):
        st.markdown(message['content'])


# **************************** user input ****************************

user_input = st.chat_input('Type here...')


if user_input:

    # store user message
    st.session_state['message_history'].append({
        'role': 'user',
        'content': user_input
    })

    # show user message
    with st.chat_message('user'):
        st.markdown(user_input)

    CONFIG = {
        'configurable': {
            'thread_id': st.session_state['thread_id']
        }
    }

    # assistant response
    with st.chat_message("assistant"):

        def ai_only_stream():

            for message_chunk, metadata in chatbot.stream(
                {
                    "messages": [
                        HumanMessage(content=user_input)
                    ]
                },
                config=CONFIG,
                stream_mode="messages"
            ):

                if isinstance(message_chunk, AIMessage):

                    if message_chunk.content:
                        yield message_chunk.content

        ai_message = st.write_stream(ai_only_stream())

    # save assistant message
    st.session_state['message_history'].append({
        'role': 'assistant',
        'content': ai_message
    })