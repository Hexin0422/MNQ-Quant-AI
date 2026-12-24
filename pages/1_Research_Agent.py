
import sys
from pathlib import Path

import streamlit as st


# 1. Project configuration

BASE_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(BASE_DIR))

from agent import run_agent, MODEL, TOOLS
from agent_memory import ConversationMemory
from agent_logger import save_experiment


st.set_page_config(
    page_title="MNQ Quant AI Research Agent",
    page_icon="📊",
    layout="wide"
)


# 2. Initialize session state

if "research_memory" not in st.session_state:

    st.session_state.research_memory = (
        ConversationMemory(max_turns=6)
    )

if "research_messages" not in st.session_state:

    st.session_state.research_messages = []


# 3. Page header

st.title("MNQ-Quant-AI")

st.subheader(
    "Autonomous Quantitative Research Agent"
)

st.caption(
    "AI-powered quantitative research, "
    "statistical inference and risk intelligence."
)

st.divider()


# 4. System overview

col1, col2, col3 = st.columns(3)

col1.metric(
    "AI Model",
    MODEL
)

col2.metric(
    "Research Tools",
    len(TOOLS)
)

col3.metric(
    "Memory Turns",
    st.session_state.research_memory.count()
)


# 5. Sidebar

with st.sidebar:

    st.header("Agent Configuration")

    st.write("Model:", MODEL)

    st.write(
        "Mode: Historical Research"
    )

    st.write(
        "Memory capacity: 6 turns"
    )

    if st.button(
        "Clear Conversation",
        use_container_width=True
    ):

        st.session_state.research_memory.clear()

        st.session_state.research_messages = []

        st.rerun()

    st.divider()

    st.subheader("Available Research Tools")

    for tool in TOOLS:

        st.code(
            tool["name"],
            language=None
        )

    st.divider()

    st.caption(
        "Historical simulations only. "
        "No live trading or order execution."
    )


# 6. Render previous messages

def render_message(message):

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("status") not in (
            None, "completed"
        ):

            st.warning(
                "Research task did not complete."
            )

        trace = message.get("tool_trace", [])

        if trace:

            with st.expander(
                f"Research Tool Trace ({len(trace)} calls)"
            ):

                for index, item in enumerate(
                    trace, 1
                ):

                    st.markdown(
                        f"**Step {index}: "
                        f"{item['tool']}**"
                    )

                    st.caption("Arguments")

                    st.json(
                        item["arguments"]
                    )

                    st.caption("Tool Results")

                    st.json(
                        item["result"]
                    )

        if message.get("experiment_id"):

            st.caption(
                "Saved experiment: "
                + message["experiment_id"]
            )


for message in st.session_state.research_messages:

    render_message(message)


# 7. Welcome screen

if not st.session_state.research_messages:

    st.info(
        "Ask a quantitative research question "
        "to begin your analysis."
    )

    st.markdown("""
### Example Research Questions

- Analyze recent MNQ market volatility.
- Compare historical quantitative strategies.
- Run 2,000 Monte Carlo simulations.
- Evaluate automatic recovery effectiveness.
- Perform paired bootstrap statistical inference.
- Analyze capital sensitivity.
- Run a customized historical backtest.
""")


# 8. Research input

question = st.chat_input(
    "Enter your quantitative research question..."
)


# 9. Execute Agent

if question:

    user_message = {
        "role": "user",
        "content": question
    }

    st.session_state.research_messages.append(
        user_message
    )

    render_message(user_message)

    try:

        with st.spinner(
            "Agent is conducting research..."
        ):

            result = run_agent(
                question=question,
                verbose=False,
                memory=(
                    st.session_state.research_memory
                )
            )

        # Save successful conversation turns

        if result["status"] == "completed":

            st.session_state.research_memory.add_turn(
                question=question,
                answer=result["answer"],
                tool_trace=result["tool_trace"]
            )

        assistant_message = {
            "role": "assistant",
            "content": result["answer"],
            "status": result["status"],
            "tool_trace": result["tool_trace"]
        }

        # Save experiment records

        try:

            saved = save_experiment(
                question=question,
                result=result,
                model=MODEL
            )

            assistant_message["experiment_id"] = (
                saved["experiment_id"]
            )

        except Exception:

            st.warning(
                "Research finished, but experiment "
                "logging failed."
            )

        st.session_state.research_messages.append(
            assistant_message
        )

        st.rerun()

    except Exception as error:

        st.error(
            f"Agent execution failed: "
            f"{type(error).__name__}. "
            "Check API configuration and connectivity."
        )
