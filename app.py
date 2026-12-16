"""
IIT Bombay Assistant - Streamlit chat UI for the RAG agent, with Sarvam AI voice.

Run:   streamlit run app.py
Needs: rag_agent.py and sarvam_voice.py in the same folder, a filled .env, and indexed docs.
Voice needs SARVAM_API_KEY in .env (text chat works without it).
"""

import json
import re
import time
from pathlib import Path

import streamlit as st
from openai import OpenAI

import rag_agent as ra       # vector store, tools and LLM config
import sarvam_voice as sv    # Sarvam speech-to-text / text-to-speech

# ------------------------------------------------------------------ page setup
st.set_page_config(page_title="IIT Bombay Assistant", page_icon="🎓", layout="centered")

st.markdown(
    """
<style>
#MainMenu, footer {visibility: hidden;}
.block-container {padding-top: 1.5rem; max-width: 820px;}
.hero {
    background: linear-gradient(135deg, #0b3c7d 0%, #1e6fd9 100%);
    border-radius: 18px; padding: 22px 26px; color: #fff; margin-bottom: 18px;
    box-shadow: 0 6px 20px rgba(14, 70, 150, 0.25);
}
.hero h1 {margin: 0; font-size: 1.7rem; color: #fff;}
.hero p {margin: 4px 0 0 0; opacity: .9; font-size: .95rem; color: #fff;}
.welcome {text-align: center; margin: 10px 0 18px 0; opacity: .85;}
[data-testid="stChatMessage"] {border-radius: 14px; padding: 10px 14px;}
.stButton > button {border-radius: 12px; text-align: left;}
</style>
""",
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------ config check
if not (ra.API_KEY and ra.MODEL):
    st.error("Missing LLM settings. Fill LLM_API_KEY, LLM_BASE_URL and LLM_MODEL in your .env file.")
    st.stop()


@st.cache_resource
def get_client() -> OpenAI:
    return OpenAI(api_key=ra.API_KEY, base_url=ra.BASE_URL)


client = get_client()


@st.cache_resource(show_spinner="Setting up the knowledge base (first start only)...")
def ensure_index() -> int:
    """On a fresh server the vector store is empty, so index the docs folder once."""
    if ra.collection.count() == 0 and Path("docs").is_dir():
        ra.ingest("docs")
    return ra.collection.count()


ensure_index()

SYSTEM_PROMPT = (
    "You are the IIT Bombay Assistant, a friendly guide to IIT Bombay and Techfest. "
    "For any question about IIT Bombay, call search_docs first (you may search more than once "
    "with different queries). Answer ONLY from the retrieved text. Do not add steps, numbers or "
    "facts that are not in it, and keep exact details faithful to the source (for example which "
    "exam is used for which programme). If the documents do not contain the answer, say you do "
    "not have that information and suggest checking iitb.ac.in. "
    "The documents are in English, but ALWAYS reply in the same language the user wrote or spoke "
    "in (for example English, Hindi or Marathi), translating faithfully. Keep proper nouns, exam "
    "names and numbers accurate. Mention source file names in square brackets, like "
    "[02_admissions_and_programs.txt]. Keep answers clear and concise, using short lists only when "
    "they help. For greetings or small talk, reply directly without tools."
)

SUGGESTIONS = [
    "How do I get into IIT Bombay for B.Tech?",
    "What are the main fests at IIT Bombay?",
    "Tell me about hostels and campus life",
    "What will I learn in the Techfest AI workshop?",
]

# ------------------------------------------------------------------ session state
if "messages" not in st.session_state:
    st.session_state.messages = []  # what we display
if "history" not in st.session_state:
    st.session_state.history = [{"role": "system", "content": SYSTEM_PROMPT}]  # what the LLM sees
if "pending" not in st.session_state:
    st.session_state.pending = None
if "mic_n" not in st.session_state:
    st.session_state.mic_n = 0  # changing the mic widget key resets (empties) it


def set_pending(q: str) -> None:
    st.session_state.pending = q


def clear_chat() -> None:
    st.session_state.messages = []
    st.session_state.history = [{"role": "system", "content": SYSTEM_PROMPT}]


# ------------------------------------------------------------------ agent loop
def ask_agent(history: list, on_step=None):
    """Run the tool-calling loop. Returns (answer, steps, sources)."""
    steps, sources = [], []
    for _ in range(ra.MAX_STEPS):
        resp = client.chat.completions.create(
            model=ra.MODEL, messages=history, tools=ra.TOOLS, tool_choice="auto"
        )
        msg = resp.choices[0].message

        if not msg.tool_calls:
            answer = msg.content or ""
            history.append({"role": "assistant", "content": answer})
            return answer, steps, sources

        history.append(
            {
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in msg.tool_calls
                ],
            }
        )
        for tc in msg.tool_calls:
            args = json.loads(tc.function.arguments or "{}")
            label = f"🔧 **{tc.function.name}** — `{args.get('query', '') or 'no arguments'}`"
            steps.append(label)
            if on_step:
                on_step(label)
            try:
                result = ra.TOOL_FUNCTIONS[tc.function.name](**args)
            except Exception as e:
                result = f"Tool error: {e}"
            for name, _loc in re.findall(r"^\[([^\]]+?) - ([^\]]+)\]", result, flags=re.M):
                if name not in sources:
                    sources.append(name)
            history.append({"role": "tool", "tool_call_id": tc.id, "content": result})

    return "I couldn't finish that within the step limit. Please try rephrasing.", steps, sources


def stream_text(text: str):
    for piece in re.split(r"(\s+)", text):
        yield piece
        time.sleep(0.01)


def render_meta(steps: list, sources: list) -> None:
    if show_steps and steps:
        with st.expander(f"🔍 Agent steps ({len(steps)})"):
            for s in steps:
                st.markdown(s)
    if sources:
        st.caption("📚 Sources: " + "  ·  ".join(f"`{s}`" for s in sources))


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("### ⚙️ Control panel")
    show_steps = st.toggle("Show agent steps", value=True)

    st.markdown("### 🎙️ Voice (Sarvam AI)")
    if sv.enabled():
        speak_on = st.toggle("🔊 Speak answers", value=True)
        reply_lang = st.selectbox(
            "Reply language",
            ["Auto (match my language)"] + list(sv.LANGUAGES),
            help="Auto answers in the language you wrote or spoke in.",
        )
        audio_in = st.audio_input(
            "Ask by voice (max 30 sec)", key=f"mic_{st.session_state.mic_n}"
        )
    else:
        speak_on, reply_lang, audio_in = False, "Auto (match my language)", None
        st.info("Add SARVAM_API_KEY to your .env file to enable voice.")

    st.markdown("### 📚 Knowledge base")
    try:
        n_chunks = ra.collection.count()
        st.metric("Indexed chunks", n_chunks)
        if n_chunks:
            for name in ra.list_sources().splitlines():
                st.markdown(f"- 📄 `{name}`")
        else:
            st.warning("Nothing indexed yet.")
    except Exception as e:
        st.error(f"Could not read the knowledge base: {e}")

    if st.button("🔄 Re-index docs folder", use_container_width=True):
        if Path("docs").is_dir():
            with st.spinner("Indexing..."):
                ra.ingest("docs")
            st.success("Done. Documents re-indexed.")
            st.rerun()
        else:
            st.error("No 'docs' folder found next to app.py.")

    st.button("🗑️ Clear chat", on_click=clear_chat, use_container_width=True)
    st.caption(f"Model: `{ra.MODEL}`")

# ------------------------------------------------------------------ main area
st.markdown(
    """
<div class="hero">
  <h1>🎓 IIT Bombay Assistant</h1>
  <p>Ask about admissions, campus life, fests and Techfest. Type or speak, in English or Indian languages.</p>
</div>
""",
    unsafe_allow_html=True,
)

user_input = st.chat_input("Ask anything about IIT Bombay...")
prompt = st.session_state.pending or user_input
st.session_state.pending = None

# Voice input: transcribe the recording if no typed question was sent
from_voice, detected_lang = False, None
if audio_in is not None and not prompt:
    st.session_state.mic_n += 1  # empties the mic widget on the next run
    try:
        with st.spinner("🎙️ Transcribing your voice..."):
            prompt, detected_lang = sv.transcribe(audio_in.getvalue())
        from_voice = True
        if not prompt:
            st.warning("I couldn't hear anything in that recording. Please try again.")
            prompt = None
    except Exception as e:
        st.error(f"Voice input failed: {e}")
        prompt = None

# Replay earlier messages
for m in st.session_state.messages:
    with st.chat_message(m["role"], avatar="🧑‍🎓" if m["role"] == "user" else "🎓"):
        st.markdown(m["content"])
        if m["role"] == "assistant":
            render_meta(m.get("steps", []), m.get("sources", []))
            if m.get("audio"):
                st.audio(m["audio"], format="audio/wav")

# Welcome screen with suggestion buttons
if not st.session_state.messages and not prompt:
    st.markdown('<div class="welcome">👋 Hi! Try one of these, or use the mic in the sidebar:</div>', unsafe_allow_html=True)
    cols = st.columns(2)
    for i, q in enumerate(SUGGESTIONS):
        cols[i % 2].button(q, key=f"sugg_{i}", on_click=set_pending, args=(q,), use_container_width=True)

# Handle a new question
if prompt:
    shown = f"🎙️ {prompt}" if from_voice else prompt
    st.session_state.messages.append({"role": "user", "content": shown})
    with st.chat_message("user", avatar="🧑‍🎓"):
        st.markdown(shown)

    explicit_lang = None if reply_lang.startswith("Auto") else reply_lang
    hint = f"\n\n(Please reply in {explicit_lang}.)" if explicit_lang else ""

    checkpoint = len(st.session_state.history)
    st.session_state.history.append({"role": "user", "content": prompt + hint})

    with st.chat_message("assistant", avatar="🎓"):
        status = st.status("Thinking...", expanded=False)
        try:
            answer, steps, sources = ask_agent(
                st.session_state.history, on_step=lambda s: status.write(s)
            )
            status.update(
                label=f"Used {len(steps)} tool call(s)" if steps else "Answered directly",
                state="complete",
            )
            if not answer.strip():
                answer = "I got an empty reply from the model. Please try again or switch LLM_MODEL in .env."
                st.markdown(answer)
            else:
                st.write_stream(stream_text(answer))
            render_meta(steps, sources)

            # Voice output
            audio_bytes = None
            if speak_on and answer.strip():
                lang_code = (
                    sv.LANGUAGES[explicit_lang] if explicit_lang else sv.guess_language(answer, detected_lang)
                )
                try:
                    with st.spinner("🔊 Generating voice..."):
                        audio_bytes = sv.speak(answer, lang_code)
                    st.audio(audio_bytes, format="audio/wav", autoplay=True)
                except Exception as e:
                    st.warning(f"Voice output unavailable: {e}")

            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "steps": steps, "sources": sources, "audio": audio_bytes}
            )
        except Exception as e:
            status.update(label="Something went wrong", state="error")
            st.error(f"Error: {e}")
            del st.session_state.history[checkpoint:]  # drop the failed turn so the chat can continue
            st.session_state.messages.pop()
