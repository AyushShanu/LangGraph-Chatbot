import streamlit as st
from chatbot_backend import (
    chatbot,
    retrieve_thread,
    save_thread_title,
    get_thread_titles,
)
from langchain_core.messages import HumanMessage, AIMessage
import uuid


# =====================================================
# Utility Functions
# =====================================================

def generate_thread_id():
    return str(uuid.uuid4())


def add_thread(thread_id, title="New Chat"):
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)

    st.session_state["thread_titles"].setdefault(thread_id, title)


def reset_chat():
    thread_id = generate_thread_id()

    st.session_state["thread_id"] = thread_id

    add_thread(thread_id)

    st.session_state["message_history"] = []


def load_conversation(thread_id):
    state = chatbot.get_state(
        config={
            "configurable": {
                "thread_id": thread_id
            }
        }
    )

    if state is None or state.values is None:
        return []

    return state.values.get("messages", [])


# =====================================================
# Session Setup
# =====================================================

if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = retrieve_thread()

if "thread_titles" not in st.session_state:
    st.session_state["thread_titles"] = get_thread_titles()

# Ensure every thread has a title
for thread in st.session_state["chat_threads"]:
    st.session_state["thread_titles"].setdefault(
        thread,
        "New Chat"
    )

# Ensure current thread exists
add_thread(st.session_state["thread_id"])


# =====================================================
# Sidebar
# =====================================================

st.sidebar.title("🤖 LangGraph Chatbot")

if st.sidebar.button("➕ New Chat", key="new_chat"):

    reset_chat()

    st.rerun()

st.sidebar.divider()

st.sidebar.subheader("My Conversations")

for thread_id in reversed(st.session_state["chat_threads"]):

    title = st.session_state["thread_titles"].get(
        thread_id,
        "New Chat"
    )

    if st.sidebar.button(
        title,
        key=f"thread_{thread_id}",
        use_container_width=True,
    ):

        st.session_state["thread_id"] = thread_id

        messages = load_conversation(thread_id)

        history = []

        for msg in messages:

            role = (
                "user"
                if isinstance(msg, HumanMessage)
                else "assistant"
            )

            history.append(
                {
                    "role": role,
                    "content": msg.content,
                }
            )

        st.session_state["message_history"] = history

        st.rerun()


# =====================================================
# Main Chat Window
# =====================================================

for message in st.session_state["message_history"]:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


user_input = st.chat_input("Type your message...")


if user_input:

    current_thread = st.session_state["thread_id"]

    # -------------------------------------------------
    # Save title on first message
    # -------------------------------------------------

    if (
        st.session_state["thread_titles"].get(
            current_thread,
            "New Chat",
        )
        == "New Chat"
    ):

        title = user_input.strip()

        if len(title) > 35:
            title = title[:35] + "..."

        st.session_state["thread_titles"][current_thread] = title

        # Save in SQLite
        save_thread_title(
            current_thread,
            title,
        )

    # -------------------------------------------------
    # Show User Message
    # -------------------------------------------------

    st.session_state["message_history"].append(
        {
            "role": "user",
            "content": user_input,
        }
    )

    with st.chat_message("user"):
        st.markdown(user_input)

    CONFIG = {
        "configurable": {
            "thread_id": current_thread
        }
    }

    # -------------------------------------------------
    # Stream AI Response
    # -------------------------------------------------

    with st.chat_message("assistant"):

        def ai_stream():

            for chunk, metadata in chatbot.stream(
                {
                    "messages": [
                        HumanMessage(content=user_input)
                    ]
                },
                config=CONFIG,
                stream_mode="messages",
            ):

                if isinstance(chunk, AIMessage):
                    yield chunk.content

        ai_response = st.write_stream(ai_stream())

    st.session_state["message_history"].append(
        {
            "role": "assistant",
            "content": ai_response,
        }
    )