"""Streamlit chat.  uv run streamlit run app.py"""

import os
import re
from uuid import uuid4

import streamlit as st

from rag.chats import recent_chats, save_chat
from rag.config import load_manuals, ready_manuals
from rag.extract import page_image
from rag.graph import build_graph
from rag.store import CANDIDATES, KEEP_TOP, RRF_K

HISTORY_TURNS = 6
AVATARS = {"user": ":material/person:", "assistant": ":material/home_repair_service:"}
CITATION = re.compile(r"\[(\d+)((?:, [^\]]*)?)\](?!\()")  # [5] or [5, p. 13], but not a link

st.set_page_config(page_title="Appliance Helper", page_icon=":material/home_repair_service:")


@st.cache_resource(show_spinner=False)  # the app shows its own message
def get_graph():
    return build_graph()


@st.cache_data(max_entries=50, show_spinner=False)
def get_page_image(manual_id: str, page: int) -> bytes:
    return page_image(load_manuals()[manual_id], page, dpi=110)


def cited_sources(answer: str, documents) -> list[dict]:
    """The excerpts the answer cites, in order of number. [5] and [5, p. 13] both count."""
    numbers = sorted({int(n) for n, _ in CITATION.findall(answer)})
    return [
        {"number": n, "text": documents[n - 1].page_content, **documents[n - 1].metadata}
        for n in numbers
        if 1 <= n <= len(documents)
    ]


def link_citations(answer: str, sources: list[dict], message: int) -> str:
    """Turn each citation into a link that opens its manual page. message: its place in the chat."""
    manuals = load_manuals()
    pages = {
        s["number"]: f"{manuals[s['manual_id']].brand} {manuals[s['manual_id']].appliance} manual, page {int(s['page'])}"
        for s in sources
    }

    def link(match: re.Match) -> str:
        number = int(match[1])
        if number not in pages:
            return match[0]
        return rf'[\[{number}{match[2]}\]](#cite-{message}-{number} "{pages[number]}")'

    return CITATION.sub(link, answer)


# Streamlit can't tell Python that a link was clicked, so this small script does.
citation_clicks = st.components.v2.component(
    "citation_clicks",
    js="""
export default function ({ setTriggerValue }) {
  // Streamlit calls this on every rerun; keep one listener.
  document.removeEventListener("click", window.citationListener, true);
  window.citationListener = (event) => {
    const link = event.target.closest?.('a[href^="#cite-"]');
    if (!link) return;
    event.preventDefault();
    event.stopPropagation();
    setTriggerValue("opened", link.getAttribute("href").slice("#cite-".length));
  };
  document.addEventListener("click", window.citationListener, true);
}
""",
)


@st.dialog("From the manual", width="large")
def open_page(source: dict) -> None:
    manual = load_manuals()[source["manual_id"]]
    st.markdown(f"**[{source['number']}] {manual.display_label}, page {int(source['page'])}**")
    st.caption(plain(source["section"]))
    original, text = st.tabs(["Manual page", "Text the answer used"])
    original.image(get_page_image(source["manual_id"], int(source["page"])))
    text.markdown(source["text"])


def open_clicked_citation(messages: list[dict]) -> None:
    clicked = citation_clicks(key="citation-clicks", on_opened_change=lambda: None).opened
    if not clicked:
        return
    message, number = map(int, clicked.split("-"))
    if message < len(messages):
        for source in messages[message].get("sources", []):
            if source["number"] == number:
                open_page(source)


def plain(text: str) -> str:
    """Escape Markdown, so a search query is shown as written."""
    return re.sub(r"([\\`*_\[\]$:<>~#|])", r"\\\1", text)


def ranking_table(documents: list) -> list[str]:
    """How the two searches were merged. Empty unless both of them ran."""
    if any(len(d.metadata.get("places", [])) != 2 for d in documents):
        return []
    manuals = load_manuals()
    rows = ["| | Passage | Meaning | Words | Points |", "|---|---|---|---|---|"]
    for n, d in enumerate(documents, 1):
        manual = manuals[d.metadata["manual_id"]]
        where = f"{manual.brand} {manual.appliance} p. {int(d.metadata['page'])}: {plain(d.metadata['section'])}"
        meaning, words = (f"#{place}" if place else "–" for place in d.metadata["places"])
        rows.append(f"| [{n}] | {where} | {meaning} | {words} | {1000 * d.metadata['score']:.1f} |")
    return [
        ":material/leaderboard: **How they ranked**",
        "\n".join(rows),
        f"A passage earns 1000 ÷ ({RRF_K} + its place) points from each search, so one that both searches "
        f"found moves up. A dash means it wasn't in that search's top {CANDIDATES}. "
        f"The top {KEEP_TOP} by meaning always stay in.",
    ]


def describe_step(node: str, update: dict, before: list) -> list[str]:
    """What one step of the workflow in rag/graph.py did, for the viewer. before: passages found so far."""
    if node == "triage":
        if update["route"] == "catalog":
            return [":material/list_alt: Answered from the app's list of manuals, so there was no need to search them"]
        if update["route"] != "search":
            return [":material/block: This isn't something I cover, so I didn't search the manuals"]
        lines = []
        if update["only"]:
            manual = load_manuals()[update["only"]]
            lines.append(f":material/filter_alt: Looked only in the {manual.brand} {manual.display_name} manual, because you picked it")
        lines.append(f":material/search: Searched by meaning for: *{plain(update['search_query'])}*")
        if update["keywords"].strip():
            lines.append(f":material/key: Searched for the exact words: **{plain(update['keywords'])}**")
        else:
            lines.append(":material/key: Searched for the same words in the text")
        return lines
    if node == "retrieve":
        pages: dict[str, list[int]] = {}
        for d in update["documents"]:
            found = pages.setdefault(d.metadata["manual_id"], [])
            if int(d.metadata["page"]) not in found:
                found.append(int(d.metadata["page"]))
        manuals = load_manuals()
        where = " · ".join(
            f"{manuals[i].brand} {manuals[i].appliance} p. {', '.join(map(str, numbers))}"
            for i, numbers in pages.items()
        )
        return [f":material/menu_book: Found {len(update['documents'])} passages: {where}"] + ranking_table(update["documents"])
    if node == "follow_up":
        lines = [f":material/arrow_forward: The manual pointed elsewhere, so also looked up: *{plain(q)}*" for q in update["lookups"]]
        manuals = load_manuals()
        added = [
            f"[{n}] {manuals[d.metadata['manual_id']].brand} {manuals[d.metadata['manual_id']].appliance} "
            f"p. {int(d.metadata['page'])}"
            for n, d in enumerate(update["documents"], 1)
            if n > len(before)
        ]
        return lines + ([f":material/add: Added: {', '.join(added)}"] if added else [])
    return []


def show_steps(steps: list[str], route: str, message: int) -> None:
    """message: its place in the chat."""
    with st.expander("How I found this" if route in ("search", "catalog") else "Why I didn't search"):
        with st.container(key=f"steps-{message}", gap=None):
            for step in steps:
                st.markdown(step)


def find_answer(question: str, history: list[dict], picked: str | None) -> tuple[dict, list[str]]:
    """Run the workflow and note what each step did."""
    result, steps = {"documents": []}, []
    inputs = {"question": question, "history": history, "picked": picked or ""}
    with st.spinner("Checking the manuals..."):
        for updates in get_graph().stream(inputs, stream_mode="updates"):
            for node, update in updates.items():
                before = result["documents"]
                result |= update
                if lines := describe_step(node, update, before):
                    steps.append("\n\n".join(lines))
    return result, steps


def new_chat() -> None:
    st.session_state.chat_id = uuid4().hex
    st.session_state.messages = []
    st.session_state.picked = None


def open_chat(chat_id: str) -> None:
    for chat in recent_chats():
        if chat["id"] == chat_id:
            st.session_state.chat_id = chat_id
            st.session_state.messages = chat["messages"]
            st.session_state.picked = None


def chat_icon(chat: dict) -> str:
    """The appliance that the chat's first cited page is about."""
    manuals = load_manuals()
    cited = (s["manual_id"] for m in chat["messages"] for s in m.get("sources", []))
    return next((manuals[i].icon for i in cited if i in manuals), ":material/chat:")


def show_sidebar() -> None:
    with st.sidebar:
        st.button("New chat", icon=":material/add:", type="primary", width="stretch", on_click=new_chat)
        chats = recent_chats()
        if chats:
            st.caption("Recent chats")
        with st.container(key="chats", gap="xsmall"):
            for chat in chats:
                st.button(
                    plain(chat["title"]),
                    icon=chat_icon(chat),
                    key=f"chat-{chat['id']}",
                    type="secondary" if chat["id"] == st.session_state.chat_id else "tertiary",
                    width="stretch",
                    on_click=open_chat,
                    args=(chat["id"],),
                )


def pick(manual_id: str) -> None:
    """Focus on one appliance. Picking it again clears it."""
    st.session_state.picked = None if st.session_state.picked == manual_id else manual_id


def show_pick() -> None:
    """What the next question is assumed to be about, with a way to clear it."""
    if manual := load_manuals().get(st.session_state.picked):
        st.button(
            f"Asking about: {manual.brand} {manual.display_name} :material/close:",
            icon=manual.icon,
            key="clear-pick",
            help="Clear, to ask about any appliance",
            on_click=pick,
            args=(manual.id,),
        )


def ask(question: str) -> None:
    st.session_state.asked = question


def show_welcome() -> None:
    """A card per appliance. Picking one shows questions to try."""
    manuals = ready_manuals()
    picked = st.session_state.get("picked")
    st.markdown("I've read the manuals so you don't have to. Ask about any appliance, or **pick one** to focus on it.")
    with st.container(horizontal=True, key="cards"):
        for m in manuals:
            name = "TV" if m.appliance == "tv" else m.appliance.capitalize()
            st.button(
                name,
                icon=m.icon,
                key=f"card-{m.id}",
                help=m.display_label,
                type="primary" if m.id == picked else "secondary",
                on_click=pick,
                args=(m.id,),
            )
    for m in manuals:
        if m.id == picked:
            st.markdown(f"**{m.icon} Try asking about the {m.brand} {m.model}:**")
            for i, sample in enumerate(m.samples):
                st.button(sample, key=f"sample-{m.id}-{i}", on_click=ask, args=(sample,))


# Streamlit has no card button, so this stacks the icon above the name.
st.html("""<style>
.st-key-cards button { width: 5.25rem; height: 5.25rem; padding: 0.25rem; }
.st-key-cards button > div, .st-key-cards button > div > span { flex-direction: column; justify-content: center; gap: 0.25rem; }
.st-key-cards [data-testid="stIconEmoji"] { font-size: 2rem; line-height: 1.2;
    font-family: "Apple Color Emoji", "Segoe UI Emoji", "Noto Color Emoji", sans-serif; }
.st-key-cards [data-testid="stIconMaterial"] { font-size: 2.4rem; line-height: 1; }
.st-key-cards button[kind="secondary"] [data-testid="stIconMaterial"] { color: #C2410C; }
[data-testid="stStatusWidget"] { display: none; }  /* the running icon and Stop button */
/* Wide enough for the larger text, and for all the cards in one row. */
:is([data-testid="stMainBlockContainer"], [data-testid="stBottomBlockContainer"]) { max-width: 52rem; }
[data-testid="stExpander"] summary p, [data-testid="stChatInput"] textarea { font-size: 1rem; }
/* Answers: room between lines, paragraphs and list items. */
[data-testid="stChatMessage"] { padding-block: 1.25rem; }
[data-testid="stChatMessage"] :is(p, li) { line-height: 1.7; }
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] > :is(p, ul, ol):not(:last-child) { margin-bottom: 1rem; }
[data-testid="stChatMessage"] li:not(:last-child) { margin-bottom: 0.5rem; }
[data-testid="stChatMessage"] [data-testid="stExpander"] { margin-top: 0.75rem; }
/* "How I found this": a line between steps. */
[class*="st-key-steps-"] > div { padding-block: 1rem; }
[class*="st-key-steps-"] > div:first-child { padding-top: 0.25rem; }
[class*="st-key-steps-"] > div:last-child { padding-bottom: 0.25rem; }
[class*="st-key-steps-"] > div + div { border-top: 1px solid rgba(194, 116, 60, 0.3); }
[class*="st-key-steps-"] table { width: 100%; margin-block: 0.25rem 1rem; }
[class*="st-key-steps-"] :is(th, td) { padding: 0.6rem 0.75rem; line-height: 1.45; vertical-align: top; }
@media (max-width: 640px) {
    [data-testid="stChatMessage"] > [data-testid^="stChatMessageAvatar"] { display: none; }
    [data-testid="stChatMessage"] { padding-inline: 0.5rem; }
    [data-testid="stExpander"] table { font-size: 0.8rem; }
    [class*="st-key-steps-"] :is(th, td) { padding: 0.4rem 0.25rem; overflow-wrap: normal; word-break: normal; }
    [class*="st-key-steps-"] td:nth-child(2) { overflow-wrap: break-word; }
}
.st-key-chats, .st-key-chats div { min-width: 0; max-width: 100%; }
.st-key-chats button { justify-content: flex-start; max-width: 100%; overflow: hidden; padding: 0.25rem 0.6rem; }
.st-key-chats button > div, .st-key-chats button > div > span { min-width: 0; justify-content: flex-start; }
.st-key-chats button p { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
</style>""")

st.title(":material/home_repair_service: What's acting up today?")

if missing := [k for k in ("PINECONE_API_KEY", "OPENAI_API_KEY") if not os.environ.get(k)]:
    st.error(f"Add {' and '.join(missing)} to the .env file, then restart the app. The README has the setup steps.")
    st.stop()

if "chat_id" not in st.session_state:
    new_chat()
messages = st.session_state.messages
with st.bottom:
    show_pick()
    typed = st.chat_input("Ask about setup, settings or an error code")
question = st.session_state.pop("asked", None) or typed

# Streamlit leaves old items on the page until a run ends. Filling a placeholder replaces them at once.
welcome = st.empty()
if not (messages or question):
    with welcome.container():
        show_welcome()

open_clicked_citation(messages)

for number, message in enumerate(messages):
    with st.chat_message(message["role"], avatar=AVATARS[message["role"]]):
        st.markdown(link_citations(message["content"], message.get("sources", []), number))
        if message["role"] == "assistant":
            show_steps(message["steps"], message["route"], number)

if question:
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(question)
    history = [{"role": m["role"], "content": m["content"]} for m in messages[-HISTORY_TURNS:]]
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        try:
            result, steps = find_answer(question, history, st.session_state.picked)
        except Exception as error:  # show it in the chat instead of a stack trace
            st.error(f"Something went wrong: {error}")
            show_sidebar()
            st.stop()
        sources = cited_sources(result["answer"], result["documents"])
        st.markdown(link_citations(result["answer"], sources, len(messages) + 1))
        show_steps(steps, result["route"], len(messages) + 1)
    messages.append({"role": "user", "content": question})
    messages.append(
        {
            "role": "assistant",
            "content": result["answer"],
            "sources": sources,
            "steps": steps,
            "route": result["route"],
        }
    )
    save_chat(st.session_state.chat_id, messages)

show_sidebar()  # last, so it includes the chat that was just saved
