import csv

import pytest
from langchain_core.documents import Document

from eval.run_eval import needed_pages, ranks, select_questions
from rag.config import ROOT, load_manuals
from rag.store import HybridStore, merge_rankings

MANUALS = load_manuals()


def docs(*ids):
    return [Document(i, id=i) for i in ids]


def test_merging_rewards_chunks_that_both_searches_find():
    merged = merge_rankings([docs("a", "b", "c"), docs("d", "b")], k=3)
    assert [d.id for d in merged] == ["b", "a", "d"]
    assert [d.metadata["places"] for d in merged] == [[2, 2], [1, None], [None, 1]]
    assert merged[0].metadata["score"] == pytest.approx(2 / 62)


def test_merging_keeps_the_best_semantic_results():
    shared = ["c", "d", "e", "f"]
    merged = merge_rankings([docs("a", "b", *shared), docs(*shared)], k=4)
    assert {d.id for d in merged} == {"a", "b", "c", "d"}


def test_each_mode_uses_the_right_index():
    class Index:
        def __init__(self, *ids):
            self.ids, self.filters, self.queries = ids, [], []

        def similarity_search(self, query, k, filter):
            self.filters.append(filter)
            self.queries.append(query)
            return docs(*self.ids)[:k]

    dense, sparse = Index("a"), Index("b")
    store = HybridStore(dense, sparse)
    only = {"manual_id": {"$in": ["lg-dryer"]}}
    assert [d.id for d in store.similarity_search("q", 6, only, mode="semantic")] == ["a"]
    assert [d.id for d in store.similarity_search("q", 6, only, mode="keyword")] == ["b"]
    assert {d.id for d in store.similarity_search("q", 6, only)} == {"a", "b"}
    assert dense.filters == sparse.filters == [only, only]

    store.similarity_search("LG washer OE error", 6, only, keywords="OE")
    assert (dense.queries[-1], sparse.queries[-1]) == ("LG washer OE error", "OE")
    # Pinecone returns an error for a keyword query without words.
    assert [d.id for d in store.similarity_search("???", 6, only)] == ["a"]
    assert sparse.queries[-1] == "OE"


def test_a_page_counts_only_for_its_own_manual():
    row = {
        "id": "x",
        "source_pdf": ";".join(MANUALS[i].file for i in ("lg-washer", "lg-dryer")),
        "pdf_pages": "48;29",
        "needed_pages": "lg-washer:48|lg-washer:30;lg-dryer:29",
    }
    groups = needed_pages(row, MANUALS.values())
    found = [
        Document("", metadata={"manual_id": m, "page": float(p)})
        for m, p in (("lg-washer", 29), ("lg-washer", 30))
    ]
    assert ranks(found, groups) == [2, None]
    with pytest.raises(ValueError, match="name the manual"):
        needed_pages(row | {"needed_pages": ""}, MANUALS.values())


def test_every_question_has_usable_pages():
    with open(ROOT / "eval" / "questions.csv", newline="") as f:
        rows = select_questions(list(csv.DictReader(f)), MANUALS.values())
    for row in rows:
        for group in needed_pages(row, MANUALS.values()):
            assert all(page in MANUALS[manual_id].pages for manual_id, page in group), row["id"]
