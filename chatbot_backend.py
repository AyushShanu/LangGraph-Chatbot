from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition, InjectedState
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import tool
from langchain_core.documents import Document as LCDocument
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv
import sqlite3
import requests
import os
import shutil
import pandas as pd
from pypdf import PdfReader
from docx import Document as DocxDocument

load_dotenv()

# ==========================================================
# LLM
# ==========================================================

llm = ChatGroq(model="llama-3.3-70b-versatile")


# ==========================================================
# LangGraph State
# ==========================================================
# thread_id is carried in state (not just checkpointer config) so tools
# can access it via InjectedState without exposing it to the LLM.

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    thread_id: str


# ==========================================================
# RAG: per-thread FAISS index over attached PDF / TXT / DOCX files
# ==========================================================
# CSV files are intentionally NOT indexed here -- they stay on the
# direct-preview path via the read_csv tool, since chunking/embedding
# tabular data doesn't retrieve well.

UPLOAD_DIR = "uploads"

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

# in-memory cache so a hot thread doesn't hit disk on every tool call
_vectorstore_cache: dict[str, FAISS] = {}


def _vectorstore_path(thread_id: str) -> str:
    return os.path.join(UPLOAD_DIR, thread_id, "vectorstore")


def _load_vectorstore(thread_id: str):
    if thread_id in _vectorstore_cache:
        return _vectorstore_cache[thread_id]

    path = _vectorstore_path(thread_id)
    if not os.path.exists(path):
        return None

    vs = FAISS.load_local(path, embeddings, allow_dangerous_deserialization=True)
    _vectorstore_cache[thread_id] = vs
    return vs


def _persist_vectorstore(thread_id: str, vs: FAISS):
    path = _vectorstore_path(thread_id)
    os.makedirs(path, exist_ok=True)
    vs.save_local(path)
    _vectorstore_cache[thread_id] = vs


def _extract_full_text(file_path: str) -> str:
    """
    Full (untruncated) text extraction for PDF / TXT / DOCX, used only
    for chunking + embedding. CSVs return "" and are skipped by callers.
    """
    extension = os.path.splitext(file_path)[1].lower()

    try:
        if extension == ".pdf":
            reader = PdfReader(file_path)
            return "\n".join((page.extract_text() or "") for page in reader.pages)

        if extension == ".txt":
            with open(file_path, "r", encoding="utf-8") as f:
                return f.read()

        if extension == ".docx":
            doc = DocxDocument(file_path)
            return "\n".join(p.text for p in doc.paragraphs)

    except Exception:
        return ""

    return ""


def index_document(thread_id: str, file_path: str):
    """
    Chunk + embed a newly attached PDF/TXT/DOCX file and add it to the
    thread's FAISS index, creating the index if this is the first
    indexed file for this thread. Call this right after a file is
    saved to disk. No-op for CSVs and unsupported types.
    """
    text = _extract_full_text(file_path)
    if not text.strip():
        return

    lc_doc = LCDocument(
        page_content=text,
        metadata={"source": os.path.basename(file_path)},
    )
    chunks = text_splitter.split_documents([lc_doc])
    if not chunks:
        return

    vs = _load_vectorstore(thread_id)
    if vs is None:
        vs = FAISS.from_documents(chunks, embeddings)
    else:
        vs.add_documents(chunks)

    _persist_vectorstore(thread_id, vs)


def reindex_thread(thread_id: str, remaining_file_paths: list[str]):
    """
    Rebuild a thread's vector store from scratch. Call this after a
    file is removed from the thread so stale chunks don't linger.
    If remaining_file_paths has no indexable files, the index is
    simply deleted.
    """
    _vectorstore_cache.pop(thread_id, None)

    path = _vectorstore_path(thread_id)
    if os.path.exists(path):
        shutil.rmtree(path)

    all_chunks = []
    for fp in remaining_file_paths:
        text = _extract_full_text(fp)
        if not text.strip():
            continue
        lc_doc = LCDocument(
            page_content=text,
            metadata={"source": os.path.basename(fp)},
        )
        all_chunks.extend(text_splitter.split_documents([lc_doc]))

    if all_chunks:
        vs = FAISS.from_documents(all_chunks, embeddings)
        _persist_vectorstore(thread_id, vs)


# -------------------
# Tools
# -------------------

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
def read_document(query: str, state: Annotated[ChatState, InjectedState]) -> dict:
    """
    Search the PDF, TXT or DOCX documents attached to this conversation
    and return the most relevant excerpts for the query.

    Use this whenever the user asks a factual or conceptual question
    that might be answered from an attached document. You don't need
    to pass a file path -- it automatically searches everything
    attached to this conversation. For CSV files, use read_csv instead.
    """
    thread_id = state.get("thread_id")
    if not thread_id:
        return {"error": "No active conversation thread."}

    vs = _load_vectorstore(thread_id)
    if vs is None:
        return {
            "error": "No searchable documents (PDF/TXT/DOCX) are attached to this conversation yet."
        }

    retriever = vs.as_retriever(search_type="similarity", search_kwargs={"k": 4})
    results = retriever.invoke(query)

    return {
        "query": query,
        "context": [doc.page_content for doc in results],
        "sources": [doc.metadata.get("source") for doc in results],
    }


@tool
def read_csv(file_path: str) -> str:
    """
    Read a CSV file attached to this conversation and return a preview
    (first 50 rows). Use this specifically for CSV files -- for
    PDF/TXT/DOCX questions use read_document instead.
    """
    if not os.path.exists(file_path):
        return "File not found."

    if os.path.splitext(file_path)[1].lower() != ".csv":
        return "read_csv only supports .csv files."

    try:
        df = pd.read_csv(file_path)
        return df.head(50).to_string()
    except Exception as e:
        return str(e)


tools = [search_tool, get_stock_price, calculator, read_document, read_csv]
llm_with_tools = llm.bind_tools(tools)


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