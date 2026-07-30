from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import tool
from dotenv import load_dotenv
import sqlite3
import requests
import os
import pandas as pd
from pypdf import PdfReader
from docx import Document

load_dotenv()

# ==========================================================
# LLM
# ==========================================================

llm = ChatGroq(model="llama-3.3-70b-versatile")


# -------------------
# 2. Tools
# -------------------
# Tools

search_tool = DuckDuckGoSearchRun(region="us-en")

@tool
def calculator(first_num: float, second_num: float, operation: str) -> dict:
    """
    Perform a basic arithmetic operation on two numbers.
    Supported operations: add, sub, mul, div
    """
    try:
        if operation == "add":
            result = first_num + second_num
        elif operation == "sub":
            result = first_num - second_num
        elif operation == "mul":
            result = first_num * second_num
        elif operation == "div":
            if second_num == 0:
                return {"error": "Division by zero is not allowed"}
            result = first_num / second_num
        else:
            return {"error": f"Unsupported operation '{operation}'"}
        
        return {"first_num": first_num, "second_num": second_num, "operation": operation, "result": result}
    except Exception as e:
        return {"error": str(e)}




@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch latest stock price for a given symbol (e.g. 'AAPL', 'TSLA') 
    using Alpha Vantage with API key in the URL.
    """
    url = f"https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey=C9PE94QUEW9VWGFM"
    r = requests.get(url)
    return r.json()

@tool
def read_document(file_path: str) -> str:
    """
    Read PDF, TXT, CSV or DOCX files.

    Use this whenever the user asks about an uploaded document.
    """

    if not os.path.exists(file_path):
        return "File not found."

    extension = os.path.splitext(file_path)[1].lower()

    try:

        if extension == ".pdf":

            reader = PdfReader(file_path)

            text = ""

            for page in reader.pages:
                text += page.extract_text() + "\n"

            return text[:15000]

        elif extension == ".txt":

            with open(file_path, "r", encoding="utf-8") as f:
                return f.read()[:15000]

        elif extension == ".csv":

            df = pd.read_csv(file_path)

            return df.head(50).to_string()

        elif extension == ".docx":

            doc = Document(file_path)

            text = "\n".join(
                p.text for p in doc.paragraphs
            )

            return text[:15000]

        return "Unsupported file type."

    except Exception as e:
        return str(e)

tools = [search_tool, get_stock_price, calculator,read_document]
llm_with_tools = llm.bind_tools(tools)

# ==========================================================
# LangGraph State
# ==========================================================

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def chat_node(state: ChatState):


    response = llm_with_tools.invoke(state["messages"])

    return {"messages": [response]}

tool_node = ToolNode(tools)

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
graph.add_node("tools", tool_node)

graph.add_edge(START, "chat_node")

graph.add_conditional_edges("chat_node",tools_condition)
graph.add_edge('tools', 'chat_node')

chatbot = graph.compile(checkpointer=checkpointer)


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