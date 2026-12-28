
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
from langchain_ollama import ChatOllama
from dotenv import load_dotenv
import sqlite3

load_dotenv()

# Database connection
conn = sqlite3.connect(
    database="chatbotDB",
    check_same_thread=False
)

# LLM
llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0
)

# State
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

# Node
def chat_node(state: ChatState):
    response = llm.invoke(state["messages"])
    return {"messages": [response]}

# Checkpointer
checkpointer = SqliteSaver(conn)
checkpointer.setup()

# Graph
graph = StateGraph(ChatState)

graph.add_node("chat_node", chat_node)
graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)

chatBot = graph.compile(checkpointer=checkpointer)

def retrieve_all_threads():
 all_threads = set()
 for checkPoint in checkpointer.list(None):
    all_threads.add(checkPoint.config["configurable"]['thread_id'])
    return list(all_threads)