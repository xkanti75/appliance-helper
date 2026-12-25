"""Score the app on eval/questions.csv, using the manuals that are ready.

    uv run python eval/run_eval.py              # routing, and hybrid against semantic and keyword search
    uv run python eval/run_eval.py --answers    # also write answers, to review by hand

Every run calls OpenAI and Pinecone, which costs money.
"""

import argparse
import csv
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.config import TOP_K, ready_manuals  # noqa: E402

HERE = Path(__file__).resolve().parent
# app: what the answer is written from, which is hybrid search plus followed pointers
MODES = ("app", "hybrid", "semantic", "keyword")


def expected_route(row: dict) -> str:
    if row["category"] == "out_of_scope":
        return "out_of_scope"
    if row["category"] == "catalog":
        return "catalog"
    if "warranty" in row["question"]:
        return "warranty"
    if row["appliance"] == "dishwasher":
        return "other_appliance"
    return "search"


def select_questions(rows: list[dict], manuals) -> list[dict]:
    """Questions about manuals that are ready, plus the ones that need no manual."""
    files = {m.file for m in manuals}
    chosen = []
    for row in rows:
        sources = set(filter(None, row["source_pdf"].split(";")))
        if sources <= files:
            chosen.append(row)
    return chosen


def needed_pages(row: dict, manuals) -> list[set[tuple[str, int]]]:
    """What a complete answer needs: one page from every group.

    In needed_pages, ";" separates groups and "|" separates pages that say the same thing.
    A page can name its manual, as in lg-washer:48. Blank means every page in pdf_pages.
    """
    ids = {m.file: m.id for m in manuals}
    sources = [ids[f] for f in row["source_pdf"].split(";") if f]
    groups = []
    for group in filter(None, (row["needed_pages"] or row["pdf_pages"]).split(";")):
        pages = set()
        for item in group.split("|"):
            manual_id, _, page = item.rpartition(":")
            if not manual_id:
                if len(sources) != 1:
                    raise ValueError(f"{row['id']}: name the manual for page {page} in needed_pages")
                manual_id = sources[0]
            pages.add((manual_id, int(page)))
        groups.append(pages)
    return groups


def ranks(documents, groups) -> list[int | None]:
    """For each group, the position of the first retrieved chunk from one of its pages."""
    found = [(d.metadata["manual_id"], int(d.metadata["page"])) for d in documents]
    return [next((i for i, page in enumerate(found, 1) if page in g), None) for g in groups]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--answers", action="store_true", help="run the whole app and save its answers")
    args = parser.parse_args()

    from rag.graph import build_graph
    from rag.store import open_store, search

    manuals = ready_manuals()
    with open(HERE / "questions.csv", newline="") as f:
        rows = select_questions(list(csv.DictReader(f)), manuals)
    store = open_store()
    graph = build_graph(store=store, manuals=manuals)
    stop = {} if args.answers else {"interrupt_before": ["generate"]}
    results = graph.batch(
        [{"question": r["question"], "picked": r["picked"]} for r in rows], config={"max_concurrency": 12}, **stop
    )

    # Every search mode gets the same query, so only the search differs.
    def compare(result: dict) -> dict:
        if not result.get("search_query") or result["route"] != "search":
            return {}
        ids = [result["only"]] if result["only"] else [m.id for m in manuals]
        query, keywords = result["search_query"], result["keywords"]
        found = {m: search(store, query, ids, keywords=keywords, mode=m) for m in MODES[1:]}
        return {"app": result["documents"], **found}

    with ThreadPoolExecutor(12) as pool:
        searches = list(pool.map(compare, results))

    saved, scores = [], {mode: defaultdict(list) for mode in MODES}
    routed = 0
    for row, result, by_mode in zip(rows, results, searches):
        documents = result.get("documents", [])
        route_ok = result["route"] == expected_route(row)
        routed += route_ok
        if not route_ok:
            print(f"WRONG ROUTE {row['id']}  {result['route']}  {row['question']}")
        groups = needed_pages(row, manuals)
        line = {}
        for mode in MODES:
            found = ranks(by_mode.get(mode, []), groups)
            if groups:
                scores[mode][row["search_type"]].append(found)
                line[mode] = ";".join(str(r or "-") for r in found)
        if groups and None in ranks(documents, groups):
            print(f"INCOMPLETE {row['id']}  {line}  {row['question']}")
        saved.append(
            {
                "id": row["id"],
                "question": row["question"],
                "picked": row["picked"],
                "only": result.get("only", ""),
                "route": result["route"],
                "route_ok": route_ok,
                "search_query": result.get("search_query", ""),
                "keywords": result.get("keywords", ""),
                "lookups": " | ".join(result.get("lookups", [])),
                **{f"ranks_{mode}": line.get(mode, "") for mode in MODES},
                "retrieved_pages": ";".join(
                    f"{d.metadata['manual_id']}:{int(d.metadata['page'])}" for d in documents
                ),
                "answer": result.get("answer", ""),
                "expected_answer": row["expected_answer"],
                "must_not_say": row["must_not_say"],
                "context": "\n\n---\n\n".join(d.page_content for d in documents),
            }
        )

    print(f"\nRouting: {routed}/{len(rows)} correct")
    followed = [r for r in saved if r["lookups"]]
    print(f"Pointers followed for {len(followed)} questions: {' '.join(r['id'] for r in followed)}")
    print(f"\nRetrieval, top {TOP_K} (app: plus followed pointers). Complete = every page the answer needs was found.")
    print(f"{'search':<10}{'questions':<11}{'complete':>10}{'any page':>10}{'first':>8}")
    for mode in MODES:
        kinds = scores[mode]
        for kind, found in [("all", sum(kinds.values(), [])), *sorted(kinds.items())]:
            total = len(found)
            complete = sum(None not in r for r in found)
            some = sum(any(r) for r in found)
            first = sum(1 in r for r in found)
            print(f"{mode:<10}{kind:<11}{complete:>7}/{total}{some:>7}/{total}{first:>5}/{total}")
    out = HERE / "results" / f"{datetime.now():%Y%m%d-%H%M%S}.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=saved[0].keys())
        writer.writeheader()
        writer.writerows(saved)
    print(f"Details: {out}")


if __name__ == "__main__":
    main()
