"""Read a manual, chunk it and load it into Pinecone.

    uv run python ingest.py --dry-run     # extract and chunk text pages only; no API calls
    uv run python ingest.py               # every manual marked ready in manuals.yaml
"""

import argparse
import json

from rag.chunk import chunk_pages
from rag.config import ROOT, load_manuals
from rag.extract import cached_image_pages, read_image_pages, read_text_pages, shuffled_pages


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manual", help="id from manuals.yaml (default: all that are ready)")
    parser.add_argument("--dry-run", action="store_true", help="no API calls; write chunks to data/chunks/")
    args = parser.parse_args()

    manuals = load_manuals()
    if args.manual and args.manual not in manuals:
        parser.error(f"unknown manual {args.manual!r}; choose from {', '.join(manuals)}")
    chosen = [manuals[args.manual]] if args.manual else [m for m in manuals.values() if m.ready]
    for manual in chosen:
        if not manual.ready:
            parser.error(f"{manual.id} is not ready: its cleaning rules aren't built yet")

    for manual in chosen:
        print(f"{manual.label}: {len(manual.pages)} pages, {len(manual.image_pages)} read as images")
        pages = read_text_pages(manual)
        if shuffled := shuffled_pages(manual, pages):
            print(f"  WARNING: columns may be mixed up on pages {shuffled}; see docs/data-decisions.md")
        pages |= cached_image_pages(manual) if args.dry_run else read_image_pages(manual)
        docs = chunk_pages(manual, pages)

        out = ROOT / "data" / "chunks" / f"{manual.id}.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            "".join(json.dumps({"id": d.id, "text": d.page_content, **d.metadata}) + "\n" for d in docs)
        )
        print(f"  {len(docs)} chunks written to {out.relative_to(ROOT)}")
        if args.dry_run:
            if left := sorted(set(manual.pages) - set(pages)):
                print(f"  not included, still to be read as images: {left}")
            continue

        from rag.store import ensure_index, sync_manual

        ensure_index()
        added, removed = sync_manual(manual.id, docs)
        print(f"  Pinecone: {added} chunks loaded, {removed} outdated chunks deleted")


if __name__ == "__main__":
    main()
