


import aiosqlite

from typing import TypedDict, Annotated

from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.prebuilt import ToolNode, tools_condition

from langchain_core.messages import HumanMessage, BaseMessage
from langchain_ollama import ChatOllama

from dotenv import load_dotenv
from langraph_tool_backend import tools


load_dotenv()


# ---------------- LLM ----------------

llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0
)

llm_with_tools = llm.bind_tools(tools)


# ---------------- State ----------------

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# ---------------- Database ----------------

conn = None
checkpointer = None
chatBot = None


# ---------------- Build Graph ----------------

def build_graph():

    async def chat_node(state: ChatState):
        response = await llm_with_tools.ainvoke(
            state["messages"]
        )

        return {"messages": [response]}

    graph = StateGraph(ChatState)

    graph.add_node("chat_node", chat_node)
    graph.add_node("tools", ToolNode(tools))

    graph.add_edge(START, "chat_node")

    graph.add_conditional_edges(
        "chat_node",
        tools_condition
    )

    graph.add_edge("tools", "chat_node")

    # Use the globally initialized checkpointer
    return graph.compile(checkpointer=checkpointer)


# ---------------- Initialize Chatbot ----------------

async def initialize_chatbot():

    global conn, checkpointer, chatBot

    # Prevent duplicate initialization
    if chatBot is not None and checkpointer is not None:
        return

    print("Initializing chatbot...")

    try:
        if conn is None:
            conn = await aiosqlite.connect("chatbotDB")

        checkpointer = AsyncSqliteSaver(conn)

        await checkpointer.setup()

        chatBot = build_graph()

        print("Chatbot initialized successfully!")

    except Exception:
        if conn is not None:
            await conn.close()

        conn = None
        checkpointer = None
        chatBot = None

        raise
# ---------------- Delete Thread ----------------

async def delete_thread(thread_id: str):

    if checkpointer is None:
        raise RuntimeError("Chatbot has not been initialized.")

    await checkpointer.adelete_thread(thread_id)


# ---------------- Retrieve Threads ----------------

async def retrieve_all_threads():

    await initialize_chatbot()

    all_threads = set()

    async for checkpoint in checkpointer.alist(None):

        thread_id = checkpoint.config["configurable"]["thread_id"]

        all_threads.add(thread_id)

    return list(all_threads)

# ---------------- Retrieve Thread Title ----------------

async def get_thread_title(thread_id: str):

    await initialize_chatbot()

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    state = await chatBot.aget_state(config)

    messages = state.values.get("messages", [])

    for message in messages:
        if isinstance(message, HumanMessage):
            title = message.content

            if isinstance(title, str):
                title = title.strip().replace("\n", " ")

            return title[:30] + "..." if len(title) > 30 else title

    return "New Chat"

# ---------------- Close Database ----------------

async def close_database():

    global conn, checkpointer, chatBot

    if conn is not None:
        await conn.close()

    conn = None
    checkpointer = None
    chatBot = None
