




import streamlit as st
import asyncio
import threading
import queue
import uuid

import chatbotbackend as backend

from langchain_core.messages import HumanMessage


# =====================================================
# 1. Persistent Async Event Loop
# =====================================================

class AsyncRuntime:

    def __init__(self):
        self.loop = asyncio.new_event_loop()

        self.thread = threading.Thread(
            target=self._run_loop,
            daemon=True
        )

        self.thread.start()

    def _run_loop(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    def run(self, coroutine):
        future = asyncio.run_coroutine_threadsafe(
            coroutine,
            self.loop
        )

        return future.result()


@st.cache_resource
def get_runtime():
    runtime = AsyncRuntime()

    # Initialize backend on the persistent event loop
    runtime.run(backend.initialize_chatbot())

    return runtime


runtime = get_runtime()


# =====================================================
# 2. Utility Functions
# =====================================================

def add_threadId(thread_id):

    if thread_id not in st.session_state.chat_threads:
        st.session_state.chat_threads.append(thread_id)


def extract_text(content):

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        return "".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict)
            and block.get("type") == "text"
        )

    return ""


def generate_title(message):

    title = message.strip().replace("\n", " ")

    if len(title) > 30:
        title = title[:30] + "..."

    return title


# =====================================================
# 3. Conversation Functions
# =====================================================

def load_conversation(thread_id):

    graph_messages = runtime.run(
        backend.load_conversation(thread_id)
    )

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

        # Ignore intermediate tool-call messages
        if content and not getattr(msg, "tool_calls", []):
            messages.append({
                "role": role,
                "content": content
            })

    return messages


def delete_conversation(thread_id):

    runtime.run(
        backend.delete_thread(thread_id)
    )


# =====================================================
# 4. Async Streaming Function
# =====================================================

async def stream_response(prompt, config, output_queue):

    try:

        async for chunk in backend.chatBot.astream(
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

            # Tool execution
            if node == "tools":

                tool_name = getattr(
                    message_chunk,
                    "name",
                    None
                )

                if tool_name:
                    output_queue.put((
                        "status",
                        f"🔧 Executing tool: {tool_name}"
                    ))

                continue

            if node != "chat_node":
                continue

            # Tool calls
            tool_calls = getattr(
                message_chunk,
                "tool_calls",
                []
            )

            for tool_call in tool_calls:

                tool_name = tool_call.get("name")

                if tool_name:
                    output_queue.put((
                        "status",
                        f"🔧 Calling tool: {tool_name}"
                    ))

            # Normal response content
            content = extract_text(message_chunk.content)

            if content:
                output_queue.put((
                    "text",
                    content
                ))

    except Exception as e:

        output_queue.put((
            "error",
            str(e)
        ))

    finally:

        output_queue.put((
            "done",
            None
        ))


# =====================================================
# 5. Page Configuration
# =====================================================

st.set_page_config(
    page_title="My AI Chatbot",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 My AI Chatbot")
st.caption("Powered by LangGraph")


# =====================================================
# 6. Session State
# =====================================================

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []

if "chat_threads" not in st.session_state:
    st.session_state.chat_threads = runtime.run(
        backend.retrieve_all_threads()
    )

if "chat_titles" not in st.session_state:
    st.session_state.chat_titles = {}

    # Restore conversation titles from SQLite
    for thread_id in st.session_state.chat_threads:
        st.session_state.chat_titles[thread_id] = runtime.run(
            backend.get_thread_title(thread_id)
        )

if "pending_delete" not in st.session_state:
    st.session_state.pending_delete = None

add_threadId(st.session_state.thread_id)

# =====================================================
# 7. Sidebar
# =====================================================

with st.sidebar:

    st.header("Chat Settings")

    # New Chat
    if st.button(
        "➕ New Chat",
        use_container_width=True
    ):

        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.session_state.pending_delete = None

        add_threadId(st.session_state.thread_id)

        st.rerun()

    st.divider()

    st.header("My Conversations")

    # Display conversations
    for thread_id in reversed(
        st.session_state.chat_threads
    ):

        title = st.session_state.chat_titles.get(
            thread_id,
            "New Chat"
        )

        col1, col2 = st.columns([5, 1])

        # Open conversation
        with col1:

            if st.button(
                f"💬 {title}",
                key=f"thread_{thread_id}",
                use_container_width=True
            ):

                st.session_state.thread_id = thread_id
                st.session_state.pending_delete = None

                try:
                    st.session_state.messages = (
                        load_conversation(thread_id)
                    )

                except Exception as e:
                    st.error(
                        f"Unable to load conversation: {e}"
                    )

                st.rerun()

        # Delete button
        with col2:

            if st.button(
                "🗑️",
                key=f"delete_{thread_id}",
                help="Delete this conversation"
            ):

                st.session_state.pending_delete = thread_id
                st.rerun()


    # =================================================
    # 8. Delete Confirmation
    # =================================================

    if st.session_state.pending_delete:

        delete_id = st.session_state.pending_delete

        delete_title = st.session_state.chat_titles.get(
            delete_id,
            "New Chat"
        )

        st.divider()

        st.warning(
            f"Are you sure you want to delete '{delete_title}'?"
        )

        col1, col2 = st.columns(2)

        with col1:

            if st.button(
                "Cancel",
                use_container_width=True
            ):

                st.session_state.pending_delete = None
                st.rerun()

        with col2:

            if st.button(
                "Delete",
                type="primary",
                use_container_width=True
            ):

                try:

                    delete_conversation(delete_id)

                    if delete_id in st.session_state.chat_threads:
                        st.session_state.chat_threads.remove(
                            delete_id
                        )

                    st.session_state.chat_titles.pop(
                        delete_id,
                        None
                    )

                    if st.session_state.thread_id == delete_id:

                        st.session_state.thread_id = str(
                            uuid.uuid4()
                        )

                        st.session_state.messages = []

                        add_threadId(
                            st.session_state.thread_id
                        )

                    st.session_state.pending_delete = None

                    st.success(
                        "Conversation deleted successfully!"
                    )

                    st.rerun()

                except Exception as e:

                    st.error(
                        f"Unable to delete conversation: {e}"
                    )


# =====================================================
# 9. Display Previous Messages
# =====================================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# =====================================================
# 10. Chat Input
# =====================================================

prompt = st.chat_input("Type your message...")


# =====================================================
# 11. Process User Prompt
# =====================================================

if prompt:

    current_thread = st.session_state.thread_id

    # Generate title once
    if current_thread not in st.session_state.chat_titles:

        st.session_state.chat_titles[current_thread] = (
            generate_title(prompt)
        )

    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)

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

    # Assistant response
    with st.chat_message("assistant"):

        ai_response = ""
        response_placeholder = st.empty()

        output_queue = queue.Queue()

        try:

            with st.status(
                "Thinking...",
                expanded=True
            ) as status:

                # Submit streaming coroutine to persistent loop
                future = asyncio.run_coroutine_threadsafe(
                    stream_response(
                        prompt,
                        config,
                        output_queue
                    ),
                    runtime.loop
                )

                # Read streamed events on Streamlit thread
                while True:

                    event_type, data = output_queue.get()

                    if event_type == "status":

                        status.write(data)

                    elif event_type == "text":

                        ai_response += data

                        response_placeholder.markdown(
                            ai_response + "▌"
                        )

                    elif event_type == "error":

                        raise RuntimeError(data)

                    elif event_type == "done":

                        break

                # Check task completion
                future.result()

                response_placeholder.markdown(
                    ai_response
                )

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

                st.warning(
                    "The chatbot did not generate a response."
                )

        except Exception as e:

            st.error(
                f"Something went wrong: {e}"
            )
