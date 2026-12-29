



import streamlit as st
from chatbotbackend import chatBot, retrieve_all_threads
from langchain_core.messages import HumanMessage
import uuid


# ---------------- Utility Functions ----------------

def add_threadId(thread_id):
    if thread_id not in st.session_state.chat_threads:
        st.session_state.chat_threads.append(thread_id)


def extract_text(content):
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        return "".join(
            block["text"]
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )

    return ""


def generate_title(message):
    title = message.strip().replace("\n", " ")

    if len(title) > 30:
        title = title[:30] + "..."

    return title


def load_conversation(thread_id):
    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    state = chatBot.get_state(config)

    graph_messages = state.values.get("messages", [])

    messages = []

    for msg in graph_messages:

        if msg.type == "human":
            role = "user"

        elif msg.type == "ai":
            role = "assistant"

        else:
            # Ignore ToolMessage
            continue

        content = extract_text(msg.content)

        # Ignore empty and intermediate tool-call messages
        if content and not getattr(msg, "tool_calls", []):
            messages.append({
                "role": role,
                "content": content
            })

    return messages


# ---------------- Page Configuration ----------------

st.set_page_config(
    page_title="My AI Chatbot",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 My AI Chatbot")
st.caption("Powered by LangGraph")


# ---------------- Session State ----------------

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []

if "chat_threads" not in st.session_state:
    st.session_state.chat_threads = retrieve_all_threads()

if "chat_titles" not in st.session_state:
    st.session_state.chat_titles = {}


add_threadId(st.session_state.thread_id)


# ---------------- Sidebar ----------------

with st.sidebar:

    st.header("Chat Settings")

    # New Chat
    if st.button("➕ New Chat", use_container_width=True):

        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.messages = []

        add_threadId(st.session_state.thread_id)

        st.rerun()

    st.divider()

    st.header("My Conversations")

    # Display saved conversations
    for thread_id in reversed(st.session_state.chat_threads):

        title = st.session_state.chat_titles.get(
            thread_id,
            "New Chat"
        )

        if st.button(
            f"💬 {title}",
            key=f"thread_{thread_id}",
            use_container_width=True
        ):

            st.session_state.thread_id = thread_id

            try:
                st.session_state.messages = load_conversation(thread_id)

            except Exception as e:
                st.error(f"Unable to load conversation: {e}")

            st.rerun()


# ---------------- Display Previous Messages ----------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# ---------------- Chat Input ----------------

prompt = st.chat_input("Type your message...")


# ---------------- Process User Prompt ----------------

if prompt:

    current_thread = st.session_state.thread_id

    # Generate title only once
    if current_thread not in st.session_state.chat_titles:
        st.session_state.chat_titles[current_thread] = generate_title(prompt)

    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)

    # Save user message
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    # LangGraph configuration
    config = {
        "configurable": {
            "thread_id": current_thread
        }
    }

    # Stream AI response
    with st.chat_message("assistant"):

        ai_response = ""
        response_placeholder = st.empty()

        try:

            with st.status(
                "Thinking...",
                expanded=True
            ) as status:

                for chunk in chatBot.stream(
                    {
                        "messages": [
                            HumanMessage(content=prompt)
                        ]
                    },
                    config=config,
                    stream_mode="messages"
                ):

                    message_chunk, metadata = chunk

                    node = metadata.get("langgraph_node")

                    # ---------------- Tool Node ----------------

                    if node == "tools":

                        tool_name = getattr(
                            message_chunk,
                            "name",
                            None
                        )

                        if tool_name:
                            status.write(
                                f"🔧 Executing tool: {tool_name}"
                            )

                        continue

                    # ---------------- Chat Node ----------------

                    if node != "chat_node":
                        continue

                    # Ignore tool-call messages
                    if getattr(message_chunk, "tool_calls", []):
                        for tool_call in message_chunk.tool_calls:

                            status.write(
                                f"🔧 Calling tool: {tool_call['name']}"
                            )

                        continue

                    # Extract response text
                    content = extract_text(message_chunk.content)

                    if content:

                        status.update(
                            label="Generating response...",
                            state="running"
                        )

                        ai_response += content

                        response_placeholder.markdown(
                            ai_response + "▌"
                        )

                # Final response
                response_placeholder.markdown(ai_response)

                status.update(
                    label="Response generated successfully!",
                    state="complete",
                    expanded=False
                )

            # Save assistant response
            if ai_response.strip():

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": ai_response
                })

            else:
                st.warning("The chatbot did not generate a response.")

        except Exception as e:

            st.error(f"Something went wrong: {e}")
