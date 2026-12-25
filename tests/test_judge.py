import json

import pytest
from langchain_core.runnables import RunnableLambda

from eval.judge import CASES, Completeness, Faithfulness, Judge, cited_pages, self_test, split_context
from rag.config import load_manuals

MANUALS = list(load_manuals().values())
ROW = {
    "id": "x",
    "question": "q",
    "answer": "Do this [2]. Then that [1, p. 47].",
    "expected_answer": "e",
    "must_not_say": "",
    "retrieved_pages": "lg-dryer:47;lg-washer:48;lg-dryer:19",
    "context": "\n\n---\n\n".join(
        [
            "LG dryer (DLGX4081B) | A\n\none\n\n---\n\nstill one",
            "LG washer (WM3700HVA) | B\n\ntwo",
            "LG dryer (DLGX4081B) | C\n\nthree",
        ]
    ),
}


def test_passages_that_contain_the_separator_stay_whole():
    assert len(split_context(ROW["context"], MANUALS)) == 3


def test_only_cited_pages_are_shown_from_the_right_manual():
    assert [(m.id, p) for m, p in cited_pages(ROW, MANUALS)] == [("lg-dryer", 47), ("lg-washer", 48)]
    assert len(cited_pages(ROW | {"answer": "No citation."}, MANUALS)) == 3
    with pytest.raises(ValueError, match="3 passages but 1 pages"):
        cited_pages(ROW | {"retrieved_pages": "47"}, MANUALS)


def test_unusable_output_is_retried_once_and_never_counts_as_a_pass():
    calls = []

    class LLM:
        def with_structured_output(self, schema, **kwargs):
            return RunnableLambda(lambda _: calls.append(schema) or {"raw": None, "parsed": None})

    assert Judge(LLM()).check([ROW]) == [(None, None)]
    assert sorted(calls, key=str) == sorted([Faithfulness, Completeness] * 2, key=str)


def test_a_failed_call_is_reported_without_losing_the_others():
    def answer(schema):
        if schema is Faithfulness:
            raise RuntimeError("no credit")
        return {"raw": None, "parsed": Completeness(missing=[], forbidden=[])}

    class LLM:
        def with_structured_output(self, schema, **kwargs):
            return RunnableLambda(lambda _: answer(schema))

    judge = Judge(LLM())
    [(faithful, complete)] = judge.check([ROW])
    assert faithful is None and complete is not None and judge.errors == ["no credit"]


def test_self_test_cases_are_readable():
    cases = json.loads(CASES.read_text())
    assert {c["fails"] for c in cases} == {None, "faithful", "complete"}
    for case in cases:
        assert cited_pages(case, MANUALS)


def test_unjudged_answers_never_count_as_correct(capsys):
    class NoCredit:
        def with_structured_output(self, schema, **kwargs):
            return RunnableLambda(lambda _: 1 / 0)

    self_test(Judge(NoCredit()))
    assert "Judged correctly: 0/" in capsys.readouterr().out
