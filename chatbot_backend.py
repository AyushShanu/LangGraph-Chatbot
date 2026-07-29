from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
from dotenv import load_dotenv
import sqlite3

load_dotenv()

# ==========================================================
# LLM
# ==========================================================

llm = ChatGroq(model="llama-3.3-70b-versatile")


# ==========================================================
# LangGraph State
# ==========================================================

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def chat_node(state: ChatState):
    response = llm.invoke(state["messages"])
    return {"messages": [response]}


# ==========================================================
# Database
# ==========================================================

conn = sqlite3.connect(
    "chatbot.db",
    check_same_thread=False,
)

cursor = conn.cursor()

# Store chat thread metadata
cursor.execute("""
CREATE TABLE IF NOT EXISTS chat_threads (
    thread_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
)
""")

conn.commit()


# ==========================================================
# LangGraph Checkpointer
# ==========================================================

checkpointer = SqliteSaver(conn=conn)

graph = StateGraph(ChatState)

graph.add_node("chat_node", chat_node)

graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)

chatbot = graph.compile(
    checkpointer=checkpointer
)


# ==========================================================
# Thread Functions
# ==========================================================

def save_thread_title(thread_id: str, title: str):
    """
    Create a new thread or update an existing thread title.
    """

    conn.execute(
        """
        INSERT INTO chat_threads(thread_id, title)
        VALUES (?, ?)

        ON CONFLICT(thread_id)
        DO UPDATE SET
            title = excluded.title
        """,
        (thread_id, title),
    )

    conn.commit()


def retrieve_thread():
    """
    Returns all thread ids.
    """

    cursor = conn.execute(
        """
        SELECT thread_id
        FROM chat_threads
        ORDER BY created_at DESC
        """
    )

    return [row[0] for row in cursor.fetchall()]


def get_thread_titles():
    """
    Returns:
        {
            thread_id: title
        }
    """

    cursor = conn.execute(
        """
        SELECT thread_id, title
        FROM chat_threads
        """
    )

    return {
        row[0]: row[1]
        for row in cursor.fetchall()
    }


def get_thread_title(thread_id: str):
    cursor = conn.execute(
        """
        SELECT title
        FROM chat_threads
        WHERE thread_id = ?
        """,
        (thread_id,),
    )

    row = cursor.fetchone()

    if row:
        return row[0]

    return "New Chat"


def delete_thread(thread_id: str):
    """
    Deletes a thread title.
    (LangGraph checkpoints are left untouched.)
    """

    conn.execute(
        """
        DELETE FROM chat_threads
        WHERE thread_id = ?
        """,
        (thread_id,),
    )

    conn.commit()


def rename_thread(thread_id: str, new_title: str):
    conn.execute(
        """
        UPDATE chat_threads
        SET title = ?
        WHERE thread_id = ?
        """,
        (
            new_title,
            thread_id,
        ),
    )

    conn.commit()