import os
import re
import json
import tempfile
from io import BytesIO

import streamlit as st
import pandas as pd
from sqlalchemy import create_engine, text

# --- LangChain imports (with compatibility fallbacks) ---
try:
    from langchain_openai import ChatOpenAI
except ImportError:
    raise ImportError("Please install langchain-openai: pip install langchain-openai")

# SQLDatabase moved between versions; try both
try:
    from langchain.sql_database import SQLDatabase
except Exception:
    try:
        from langchain_community.utilities import SQLDatabase  # fallback for newer LC
    except Exception as e:
        raise e

# SQL Toolkit moved too; try both
try:
    from langchain.agents.agent_toolkits import SQLDatabaseToolkit
except Exception:
    try:
        from langchain_community.agent_toolkits import SQLDatabaseToolkit
    except Exception as e:
        raise e

from langchain.agents import initialize_agent
from langchain.agents.agent_types import AgentType

# Chat memory (compat imports)
try:
    from langchain.schema import BaseChatMessageHistory
    from langchain.memory import ChatMessageHistory
except Exception:
    # Newer LC namespaces
    from langchain_core.chat_history import BaseChatMessageHistory
    from langchain_community.chat_message_histories import ChatMessageHistory

from langchain_core.runnables.history import RunnableWithMessageHistory

# ====================== Streamlit UI ======================
st.set_page_config(page_title="Data Query Bot", page_icon="🤖")
st.title("Data Query Bot")
st.sidebar.title("⚙️ Settings")

api_key = st.sidebar.text_input("OpenAI API Key:", type="password")
Session_ID = st.sidebar.text_input("Session ID", value="default_session")

engine_choice = st.sidebar.selectbox(
    "AI Model",
    ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini", "gpt-4.1", "gpt-4-turbo", "gpt-4"]
)
temperature = st.sidebar.slider("Temperature", 0.0, 1.0, 0.3)
max_tokens = st.sidebar.slider("Max Tokens", 64, 2000, 500)

uploaded_file = st.sidebar.file_uploader(
    "Upload your data file (Excel or CSV)", type=["xlsx", "csv"]
)

st.sidebar.markdown("---")
show_debug = st.sidebar.checkbox("Show DB debug info", value=False)

# ====================== Helpers ======================

def sanitize_columns(cols):
    """Sanitize column names to be SQLite-friendly and consistent with your agent."""
    out = []
    for c in cols:
        c2 = re.sub(r'[^A-Za-z0-9_]+', '_', str(c)).strip('_')
        # Avoid leading digits
        if re.match(r'^\d', c2 or ""):
            c2 = f"col_{c2}"
        # Avoid empty names
        if c2 == "":
            c2 = "col_unnamed"
        out.append(c2)
    # Deduplicate if needed
    seen = {}
    final = []
    for c in out:
        if c not in seen:
            seen[c] = 1
            final.append(c)
        else:
            seen[c] += 1
            final.append(f"{c}_{seen[c]}")
    return final

@st.cache_data(show_spinner=False)
def _read_file_to_df(file_bytes: bytes, filename: str) -> pd.DataFrame:
    """Read CSV/XLSX bytes into a DataFrame (cached)."""
    if filename.lower().endswith(".csv"):
        return pd.read_csv(BytesIO(file_bytes))
    else:
        # require openpyxl for xlsx
        return pd.read_excel(BytesIO(file_bytes))

@st.cache_resource(show_spinner=False)
def build_sql_db_from_bytes(file_bytes: bytes, filename: str, session_id: str) -> tuple[SQLDatabase, str]:
    """
    Create a persistent SQLite database file for this session+file and return (SQLDatabase, db_path).
    Using cache_resource ensures the same DB file/connection is reused across reruns.
    """
    # Unique DB path for session+file-hash
    import hashlib
    h = hashlib.sha256(file_bytes + filename.encode() + session_id.encode()).hexdigest()[:16]
    tmp_dir = tempfile.gettempdir()
    db_path = os.path.join(tmp_dir, f"datatable_{session_id}_{h}.sqlite")

    # Read file into DataFrame
    df = _read_file_to_df(file_bytes, filename)
    # Sanitize column names
    df.columns = sanitize_columns(df.columns)

    # Persist DB file and write table
    engine = create_engine(f"sqlite:///{db_path}")
    df.to_sql("datatable", engine, index=False, if_exists="replace")

    # Return SQLDatabase wrapper (LangChain)
    sql_db = SQLDatabase(engine)
    return sql_db, db_path

def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if "store" not in st.session_state:
        st.session_state.store = {}
    if session_id not in st.session_state.store:
        st.session_state.store[session_id] = ChatMessageHistory()
    return st.session_state.store[session_id]

def process_response(response):
    """
    Try to extract a usable text block from the agent response.
    Falls back to the raw response if needed.
    """
    try:
        if isinstance(response, dict) and "output" in response:
            return response["output"]

        if isinstance(response, str):
            fence = re.search(r"```json\s*(.*?)\s*```", response, re.DOTALL)
            if fence:
                return json.loads(fence.group(1)).get("output", response)
            else:
                # if it parses as JSON, return "output" else raw
                try:
                    j = json.loads(response)
                    return j.get("output", response)
                except json.JSONDecodeError:
                    return response
        # If the agent returns a LC object (rare), just cast
        return str(response)
    except Exception as e:
        st.error(f"❌ Error processing response: {e}")
        return str(response)

# ====================== Build DB (if file uploaded) ======================

db = None
db_path = None
df_preview = None

if uploaded_file is not None:
    file_bytes = uploaded_file.getvalue()
    try:
        db, db_path = build_sql_db_from_bytes(file_bytes, uploaded_file.name, Session_ID)
        # small preview for user confidence
        df_preview = _read_file_to_df(file_bytes, uploaded_file.name).head(10)
        df_preview.columns = sanitize_columns(df_preview.columns)
    except Exception as e:
        st.error(f"❌ Error loading file: {e}")
        db = None

# ====================== LLM Configuration ======================

llm = None
if api_key:
    try:
        llm = ChatOpenAI(
            model=engine_choice,
            api_key=api_key,          # <- correct for langchain_openai
            temperature=temperature,
            max_tokens=max_tokens,
        )
    except Exception as e:
        st.error(f"❌ Error creating LLM: {e}")
else:
    st.info("Enter your OpenAI API key to enable querying.")

# ====================== Agent Setup ======================

conversational_rag_chain = None
if db and llm:
    try:
        toolkit = SQLDatabaseToolkit(db=db, llm=llm, verbose=True)
        tools = toolkit.get_tools()

        prefix_instructions = (
            "You are an expert in querying the database.\n"
            "The user's data is in a table named 'datatable'. You MUST use this table for all queries.\n"
            "Always show the SQL you execute.\n"
            "Always return results in a clear, readable format (tables or bullet lists when appropriate).\n"
            "If the user asks for columns that don't exist, suggest the closest matches.\n"
            "If unsure, ask a brief clarifying question before proceeding.\n"
        )

        agent = initialize_agent(
            tools=tools,
            llm=llm,
            agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
            verbose=True,
            handle_parsing_errors=True,
            agent_kwargs={
                "prefix": prefix_instructions
            }
        )

        # Wrap with memory
        conversational_rag_chain = RunnableWithMessageHistory(
            agent,
            get_session_history,
            input_messages_key="input",
            history_messages_key="chat_history",
            output_messages_key="output",  # normalize to 'output'
        )
    except Exception as e:
        st.error(f"❌ Error initializing agent: {e}")
        conversational_rag_chain = None

# ====================== Chat State ======================

if "messages" not in st.session_state:
    st.session_state["messages"] = [{"role": "assistant", "content": "How can I help you?"}]

if st.sidebar.button("Clear chat"):
    st.session_state["messages"] = [{"role": "assistant", "content": "Chat cleared. How can I help you now?"}]
    # also clear memory for this Session_ID
    if "store" in st.session_state and Session_ID in st.session_state["store"]:
        st.session_state["store"].pop(Session_ID, None)

# ====================== Debug / Info Panels ======================

if df_preview is not None:
    with st.expander("🔎 Data preview (first 10 rows)"):
        st.dataframe(df_preview, use_container_width=True)

if db_path and show_debug:
    st.caption(f"SQLite DB path: `{db_path}`")
    try:
        # show tables and columns
        eng = create_engine(f"sqlite:///{db_path}")
        with eng.connect() as conn:
            tables = conn.execute(text("SELECT name FROM sqlite_master WHERE type='table';")).fetchall()
            st.write("Tables:", [t[0] for t in tables])
            cols = conn.execute(text("PRAGMA table_info('datatable');")).fetchall()
            st.write("`datatable` columns:", [c[1] for c in cols])
            count = conn.execute(text("SELECT COUNT(*) FROM datatable;")).fetchone()[0]
            st.write("Row count:", count)
    except Exception as e:
        st.warning(f"Debug query failed: {e}")

# ====================== Display Chat History ======================

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# ====================== User Input Handling ======================

user_query = st.chat_input(placeholder="Ask a question about your data")

if user_query:
    if uploaded_file is None:
        st.warning("Please upload a data file first.")
    elif not api_key:
        st.warning("Please enter your OpenAI API key.")
    elif conversational_rag_chain is None:
        st.error("Agent is not ready. Check errors above.")
    else:
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.write(user_query)

        with st.spinner("Thinking..."):
            try:
                response = conversational_rag_chain.invoke(
                    {"input": user_query},
                    config={"configurable": {"session_id": Session_ID}}
                )
                processed = process_response(response)
            except Exception as e:
                st.error(f"⚠️ An error occurred: {e}")
                processed = "Sorry, I ran into a problem. Please try again."

        st.session_state.messages.append({"role": "assistant", "content": processed})
        with st.chat_message("assistant"):
            st.write(processed)
