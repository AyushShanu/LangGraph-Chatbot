import os
import uuid
import streamlit as st

from chatbot_backend import (
    chatbot,
    retrieve_thread,
    save_thread_title,
    get_thread_titles,
    index_document,
    reindex_thread,
)

from langchain_core.messages import HumanMessage, AIMessage, ToolMessage


# =====================================================
# Constants
# =====================================================

UPLOAD_DIR = "uploads"
ALLOWED_TYPES = ["pdf", "txt", "csv", "docx"]

os.makedirs(UPLOAD_DIR, exist_ok=True)


# =====================================================
# Utility Functions
# =====================================================

def generate_thread_id():
    return str(uuid.uuid4())


def add_thread(thread_id, title="New Chat"):
    if thread_id not in st.session_state["chat_threads"]:
        # newest thread goes to the front of the list
        st.session_state["chat_threads"].insert(0, thread_id)
    st.session_state["thread_titles"].setdefault(thread_id, title)


def reset_chat():
    thread_id = generate_thread_id()
    st.session_state["thread_id"] = thread_id
    add_thread(thread_id)
    st.session_state["message_history"] = []


def load_conversation(thread_id):
    state = chatbot.get_state(
        config={"configurable": {"thread_id": thread_id}}
    )

    if state is None or state.values is None:
        return []

    return state.values.get("messages", [])


# -----------------------------------------------------
# Per-thread attached files
# -----------------------------------------------------

def get_thread_files(thread_id):
    return st.session_state["thread_files"].setdefault(thread_id, [])


def add_files_to_thread(thread_id, uploaded_files):
    thread_dir = os.path.join(UPLOAD_DIR, thread_id)
    os.makedirs(thread_dir, exist_ok=True)

    existing_names = {f["name"] for f in get_thread_files(thread_id)}

    for uf in uploaded_files:
        if uf.name in existing_names:
            continue

        file_path = os.path.join(thread_dir, uf.name)

        with open(file_path, "wb") as f:
            f.write(uf.getbuffer())

        st.session_state["thread_files"][thread_id].append(
            {"name": uf.name, "path": file_path}
        )

        # RAG-index PDF/TXT/DOCX right away; CSVs are skipped internally
        # and stay on the direct-preview path via the read_csv tool.
        index_document(thread_id, file_path)


def remove_file_from_thread(thread_id, file_name):
    st.session_state["thread_files"][thread_id] = [
        f for f in get_thread_files(thread_id) if f["name"] != file_name
    ]

    # keep the RAG index in sync -- rebuild it from whatever's left
    remaining_paths = [f["path"] for f in get_thread_files(thread_id)]
    reindex_thread(thread_id, remaining_paths)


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

if "thread_files" not in st.session_state:
    st.session_state["thread_files"] = {}

for thread in st.session_state["chat_threads"]:
    st.session_state["thread_titles"].setdefault(thread, "New Chat")

add_thread(st.session_state["thread_id"])

# =====================================================
# Sidebar
# =====================================================

st.sidebar.title("🤖 LangGraph Chatbot")

if st.sidebar.button("➕ New Chat"):
    reset_chat()
    st.rerun()

st.sidebar.divider()
st.sidebar.subheader("My Conversations")

for thread_id in st.session_state["chat_threads"]:

    title = st.session_state["thread_titles"].get(thread_id, "New Chat")

    if st.sidebar.button(title, key=f"thread_{thread_id}", use_container_width=True):

        st.session_state["thread_id"] = thread_id

        history = []

        for msg in load_conversation(thread_id):

            if isinstance(msg, HumanMessage):
                history.append({"role": "user", "content": msg.content})

            elif isinstance(msg, AIMessage):
                if msg.content:
                    history.append({"role": "assistant", "content": msg.content})

            elif isinstance(msg, ToolMessage):
                continue

        st.session_state["message_history"] = history
        st.rerun()

# =====================================================
# Chat
# =====================================================

current_thread = st.session_state["thread_id"]

for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# -----------------------------------------------------
# Previously attached files for this thread (kept visible
# as removable chips, since a file attached a few turns ago
# should still be usable in follow-up questions)
# -----------------------------------------------------

thread_files = get_thread_files(current_thread)

if thread_files:
    st.caption("📎 Attached to this conversation:")
    chip_cols = st.columns(len(thread_files) + 1)

    for i, file_info in enumerate(thread_files):
        with chip_cols[i]:
            with st.container(border=True):
                name_col, remove_col = st.columns([5, 1])

                display_name = file_info["name"]
                if len(display_name) > 20:
                    display_name = display_name[:17] + "..."

                name_col.markdown(f"📄 {display_name}")

                if remove_col.button(
                    "❌",
                    key=f"remove_{current_thread}_{file_info['name']}",
                    help=f"Remove {file_info['name']}",
                ):
                    remove_file_from_thread(current_thread, file_info["name"])
                    st.rerun()

# -----------------------------------------------------
# Chat input with the 📎 attach icon built into the input
# bar itself (Streamlit >= 1.40). Selected files show as
# removable previews inside the input before you hit send.
# -----------------------------------------------------

prompt_submission = st.chat_input(
    "Type your message...",
    accept_file="multiple",
    file_type=ALLOWED_TYPES,
)

if prompt_submission:

    user_text = prompt_submission.text or ""
    newly_attached = prompt_submission.files or []

    if newly_attached:
        add_files_to_thread(current_thread, newly_attached)

    display_text = user_text.strip() if user_text.strip() else "📎 Attached file(s)"

    if st.session_state["thread_titles"].get(current_thread, "New Chat") == "New Chat":
        title = display_text[:35] + ("..." if len(display_text) > 35 else "")
        st.session_state["thread_titles"][current_thread] = title
        save_thread_title(current_thread, title)

    st.session_state["message_history"].append(
        {"role": "user", "content": display_text}
    )

    with st.chat_message("user"):
        st.markdown(display_text)

    prompt = user_text.strip() if user_text.strip() else "Please look at the attached file(s)."

    # every file ever attached in this thread is sent, not just this turn's
    thread_files = get_thread_files(current_thread)

    if thread_files:
        file_list_text = "\n".join(
            f"- {f['path']}" for f in thread_files
        )
        prompt += f'''

Attached files for this conversation:
{file_list_text}

If the user asks about a PDF, TXT or DOCX file, call the read_document
tool with a search query describing what they want to know -- it
automatically searches everything attached to this conversation, you
do not need to pass a file path.
If the user asks about a CSV file, call the read_csv tool with the
file's path from the list above.
'''

    config = {"configurable": {"thread_id": current_thread}}

    with st.chat_message("assistant"):

        def ai_stream():
            for chunk, _ in chatbot.stream(
                {
                    "messages": [HumanMessage(content=prompt)],
                    "thread_id": current_thread,
                },
                config=config,
                stream_mode="messages",
            ):
                if (
                    isinstance(chunk, AIMessage)
                    and chunk.content
                    and not chunk.tool_calls
                ):
                    yield chunk.content

        ai_response = st.write_stream(ai_stream())

    st.session_state["message_history"].append(
        {"role": "assistant", "content": ai_response}
    )