import streamlit as st
from chatbot_backend import chatbot, retrieve_thread
from langchain_core.messages import HumanMessage, AIMessage
import uuid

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
    state = chatbot.get_state(config={"configurable":{"thread_id":thread_id}})
    if state is None or state.values is None:
        return []
    return state.values.get("messages", [])

if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = retrieve_thread() or []

if "thread_titles" not in st.session_state:
    st.session_state["thread_titles"] = {}

for t in st.session_state["chat_threads"]:
    st.session_state["thread_titles"].setdefault(t, "New Chat")

add_thread(st.session_state["thread_id"])

st.sidebar.title("LangGraph Chatbot")

if st.sidebar.button("➕ New Chat", key="new_chat"):
    reset_chat()
    st.rerun()

st.sidebar.header("My Conversations")

for thread_id in reversed(st.session_state["chat_threads"]):
    title = st.session_state["thread_titles"].setdefault(thread_id, "New Chat")
    if st.sidebar.button(title, key=f"thread_{thread_id}", use_container_width=True):
        st.session_state["thread_id"] = thread_id
        msgs = load_conversation(thread_id)
        history = []
        for msg in msgs:
            role = "user" if isinstance(msg, HumanMessage) else "assistant"
            history.append({"role": role, "content": msg.content})
        st.session_state["message_history"] = history
        st.rerun()

for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_input = st.chat_input("Type your message...")

if user_input:
    current_thread = st.session_state["thread_id"]
    if st.session_state["thread_titles"].get(current_thread, "New Chat") == "New Chat":
        title = user_input[:35]
        if len(user_input) > 35:
            title += "..."
        st.session_state["thread_titles"][current_thread] = title

    st.session_state["message_history"].append({"role":"user","content":user_input})

    with st.chat_message("user"):
        st.markdown(user_input)

    config = {"configurable":{"thread_id":current_thread}}

    with st.chat_message("assistant"):
        def ai_stream():
            for chunk, metadata in chatbot.stream(
                {"messages":[HumanMessage(content=user_input)]},
                config=config,
                stream_mode="messages",
            ):
                if isinstance(chunk, AIMessage):
                    yield chunk.content
        ai_response = st.write_stream(ai_stream())

    st.session_state["message_history"].append(
        {"role":"assistant","content":ai_response}
    )
