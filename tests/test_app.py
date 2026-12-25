import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from streamlit.testing.v1 import AppTest

import rag.chats
import rag.graph
from rag.config import ROOT, load_manuals, ready_manuals
from rag.graph import POINTER, FollowUp, Lookup, Triage, build_graph, catalog_message

DRYER = load_manuals()["lg-dryer"]


@pytest.fixture(autouse=True)
def chats_file(tmp_path, monkeypatch):
    """Keep the tests away from the real saved chats."""
    monkeypatch.setattr(rag.chats, "CHATS_FILE", tmp_path / "chats.json")
    return tmp_path / "chats.json"


DOC = Document(
    "LG dryer | Error Messages\n\nd90: Do not use the appliance.",
    metadata={"manual_id": "lg-dryer", "section": "Error Messages", "page": 50.0, "source": DRYER.file},
)


class FakeLLM:
    def __init__(self, triage, answer="Stop using it [1].", stop="stop", follow_up=None):
        self.follow_up = follow_up
        self.triage, self.answer, self.stop, self.prompts = triage, answer, stop, []

    def with_structured_output(self, schema, **kwargs):
        assert kwargs["method"] == "json_schema"
        parsed = self.follow_up if schema is FollowUp else self.triage
        return RunnableLambda(lambda _: {"parsed": parsed})

    def invoke(self, messages):
        self.prompts.append(messages)
        return AIMessage(self.answer, response_metadata={"finish_reason": self.stop})


class FakeStore:
    def __init__(self, documents=(DOC,)):
        self.documents, self.calls = list(documents), []

    def similarity_search(self, query, k, filter, keywords=""):
        self.calls.append((query, keywords, filter))
        return self.documents


def run(llm, store, question="My dryer says d90"):
    return build_graph(llm, store, [DRYER]).invoke({"question": question})


def test_search_route_retrieves_and_answers():
    llm, store = FakeLLM(Triage(about_picked=False, appliances=[], route="search", search_query="dryer d90", keywords="d90")), FakeStore()
    assert run(llm, store)["answer"] == "Stop using it [1]."
    assert store.calls == [("dryer d90", "d90", {"manual_id": {"$in": ["lg-dryer"]}})]
    assert '<excerpt number="1" page="50">' in llm.prompts[0][-1]["content"]


@pytest.mark.parametrize("route", ["warranty", "other_appliance", "out_of_scope"])
def test_other_routes_decline_without_searching_or_answering(route):
    llm, store = FakeLLM(Triage(about_picked=False, appliances=[], route=route, search_query="", keywords="")), FakeStore()
    result = run(llm, store)
    assert result["answer"] and "[" not in result["answer"] and result["documents"] == []
    assert not store.calls and not llm.prompts


def test_malformed_triage_falls_back_to_search():
    store = FakeStore()
    run(FakeLLM(None), store, "tE7")
    assert store.calls[0][0] == "tE7"


def test_no_results_and_refusals_get_a_plain_message():
    triage = Triage(about_picked=False, appliances=[], route="search", search_query="x", keywords="")
    assert "couldn't find" in run(FakeLLM(triage), FakeStore([]))["answer"]
    assert "rephrasing" in run(FakeLLM(triage, "", "content_filter"), FakeStore())["answer"]


@pytest.mark.parametrize(
    "text, points",
    [
        ("See the Care in Cold Climates section for instructions.", True),
        ("Refer to the **Venting the Dryer** section", True),
        ("Refer to the filter cleaning instructions.", True),
        ("see Leveling the Washer to level it again", True),
        ("you may see some changes in energy usage", False),
        ("hold the filter up to a light to see if it is dirty", False),
        ("refer to your wireless router manual", False),
    ],
)
def test_pointers_to_other_sections_are_spotted(text, points):
    assert bool(POINTER.search(text)) == points


def test_a_pointer_is_followed_in_its_own_manual():
    table = Document("FF: See the Care in Cold Climates section.", id="a", metadata=dict(DOC.metadata, manual_id="lg-washer"))
    target = Document("Pour hot water in the drum.", id="b", metadata=dict(DOC.metadata, page=39.0))

    class Store(FakeStore):
        def similarity_search(self, query, k, filter, keywords=""):
            super().similarity_search(query, k, filter, keywords)
            return [table] if len(self.calls) == 1 else [table, target]

    triage = Triage(about_picked=False, appliances=[], route="search", search_query="FF", keywords="FF")
    lookups = [Lookup(excerpt=1, query="Care in Cold Climates"), Lookup(excerpt=9, query="no such excerpt")]
    llm, store = FakeLLM(triage, follow_up=FollowUp(lookups=lookups)), Store()
    result = run(llm, store)
    assert [d.id for d in result["documents"]] == ["a", "b"]
    assert [c[2] for c in store.calls[1:]] == [{"manual_id": {"$in": ["lg-washer"]}}]
    assert "Pour hot water" in llm.prompts[0][-1]["content"]
    # Malformed output: answer from what was found.
    assert [d.id for d in run(FakeLLM(triage), Store())["documents"]] == ["a"]


def test_chat_shows_the_answer_and_its_source(monkeypatch):
    llm = FakeLLM(Triage(about_picked=False, appliances=[], route="search", search_query="d90", keywords="d90"))
    ranked = DOC.model_copy(update={"metadata": DOC.metadata | {"places": [3, None], "score": 1 / 63}})
    graph = build_graph(llm, FakeStore([ranked]), [DRYER])
    monkeypatch.setattr(rag.graph, "build_graph", lambda: graph)
    monkeypatch.setenv("PINECONE_API_KEY", "test")
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    app.chat_input[0].set_value("My dryer says d90").run()
    assert not app.exception and not app.error
    link = r'Stop using it [\[1\]](#cite-1-1 "LG dryer manual, page 50").'
    assert any(m.value == link for m in app.markdown)
    assert not app.status and app.expander[0].label == "How I found this"
    steps = " ".join(m.value for m in app.expander[0].markdown)
    assert "exact words: **d90**" in steps and "LG dryer p. 50" in steps
    assert "| [1] | LG dryer p. 50: Error Messages | #3 | – | 15.9 |" in steps
    app.chat_input[0].set_value("Is that dangerous?").run()
    assert len(app.expander) == 2  # the first answer keeps its steps
    assert not app.exception and len(app.chat_message) == 4
    assert len(llm.prompts[-1]) == 4  # system, first question, first answer, new question
    assert llm.prompts[-1][2]["content"] == "Stop using it [1]."  # the model never sees the links


def test_picking_an_appliance_suggests_questions(monkeypatch):
    llm = FakeLLM(Triage(about_picked=False, appliances=[], route="search", search_query="d90", keywords="d90"))
    graph = build_graph(llm, FakeStore(), [DRYER])
    monkeypatch.setattr(rag.graph, "build_graph", lambda: graph)
    monkeypatch.setenv("PINECONE_API_KEY", "test")
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    app.button(key="card-lg-dryer").click().run()
    app.button(key="sample-lg-dryer-0").click().run()
    assert not app.exception and not app.error
    assert app.chat_message[0].markdown[0].value == DRYER.samples[0]
    assert not any(b.key == "card-lg-dryer" for b in app.button)
    app.button(key="clear-pick").click().run()  # the pick outlasts the question, until it's cleared
    assert not app.exception and not any(b.key == "clear-pick" for b in app.button)

    # The chat is saved, and can be reopened after a new one is started.
    chat = next(b for b in app.sidebar.button if b.label == DRYER.samples[0])
    app.sidebar.button[0].click().run()
    assert app.sidebar.button[0].label == "New chat"
    assert not app.chat_message and app.button(key="card-lg-dryer")
    app.button(key=chat.key).click().run()
    assert not app.exception and len(app.chat_message) == 2
    app.chat_input[0].set_value("And then?").run()
    assert len(app.chat_message) == 4 and len(rag.chats.recent_chats()) == 1



def test_every_manual_has_a_card():
    assert all(m.icon != "🔧" and len(m.samples) >= 3 for m in ready_manuals())


def test_chat_explains_a_missing_key(monkeypatch):
    monkeypatch.setenv("PINECONE_API_KEY", "")
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert "PINECONE_API_KEY" in app.error[0].value and not app.chat_input


def test_only_the_last_ten_chats_are_kept(chats_file):
    for n in range(11):
        rag.chats.save_chat(str(n), [{"role": "user", "content": f"question {n}"}])
    rag.chats.save_chat("5", [{"role": "user", "content": "question 5"}])  # used again
    assert [c["id"] for c in rag.chats.recent_chats()] == ["5", "10", "9", "8", "7", "6", "4", "3", "2", "1"]
    assert rag.chats.recent_chats()[0]["title"] == "question 5"
    chats_file.write_text("{half a file")
    assert rag.chats.recent_chats() == [] and chats_file.with_suffix(".broken.json").exists()


def test_model_questions_are_answered_from_the_list_of_manuals():
    llm, store = FakeLLM(Triage(about_picked=False, appliances=["Router"], route="catalog", search_query="", keywords="")), FakeStore()
    result = build_graph(llm, store, ready_manuals()).invoke({"question": "What model is my router?"})
    assert "TP-Link Deco X5000" in result["answer"] and "LG" not in result["answer"]
    assert not store.calls and not llm.prompts  # no search, and nothing for the model to make up
    assert all(m.display_label in catalog_message([], ready_manuals()) for m in ready_manuals())


@pytest.mark.parametrize(
    "picked, about_picked, searched",
    [
        ("lg-washer", True, ["lg-washer"]),
        ("lg-washer", False, None),  # the question names another appliance
        ("", True, None),  # nothing was picked, whatever the model says
        ("gone", True, None),
    ],
)
def test_a_picked_appliance_narrows_the_search(picked, about_picked, searched):
    triage = Triage(about_picked=about_picked, appliances=[], route="search", search_query="PF", keywords="PF")
    store = FakeStore()
    build_graph(FakeLLM(triage), store, ready_manuals()).invoke({"question": "PF?", "picked": picked})
    assert store.calls[0][2]["manual_id"]["$in"] == (searched or [m.id for m in ready_manuals()])
