"""Clean page Markdown -> chunks that each belong to one section and one page."""

import re

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import Manual

MAX_CHARS = 2400  # about 600 tokens
MERGE_BELOW = 900
# Printed as headings, but they belong to the section they appear in.
CALLOUTS = {"NOTE", "WARNING", "CAUTION", "DANGER", "HINT"}

_splitter = RecursiveCharacterTextSplitter(
    chunk_size=MAX_CHARS, chunk_overlap=200, separators=["\n\n", "\n", ". ", " "]
)


def _split_table(lines: list[str]) -> list[str]:
    """Split a long table between rows and repeat its header in every part."""
    header, rows = lines[:2], lines[2:]
    parts, current = [], []
    for row in rows:
        if current and sum(map(len, header + current)) + len(row) > MAX_CHARS:
            parts.append("\n".join(header + current))
            current = []
        current.append(row)
    parts.append("\n".join(header + current))
    return parts


def _split_section(text: str) -> list[str]:
    if len(text) <= MAX_CHARS:
        return [text]
    blocks = re.split(r"((?:^\|.*\n?)+)", text, flags=re.M)
    pieces = []
    for block in filter(str.strip, blocks):
        block = block.strip()
        if block.startswith("|"):
            pieces.extend(_split_table(block.split("\n")))
        else:
            pieces.extend(_splitter.split_text(block))
    # Join small neighbors again, so an intro line stays with what follows it.
    merged = [pieces[0]]
    for piece in pieces[1:]:
        if len(merged[-1]) + len(piece) + 2 <= MAX_CHARS:
            merged[-1] += "\n\n" + piece
        else:
            merged.append(piece)
    return merged


def chunk_pages(manual: Manual, pages: dict[int, str]) -> list[Document]:
    stack: list[tuple[int, str]] = []  # open headings; carries over to the next page
    docs = []
    previous = None
    for page in sorted(pages):
        if previous is not None and page != previous + 1:
            stack = []  # pages were skipped, so the open headings may no longer apply
        previous = page
        sections: list[tuple[tuple[str, ...], list[str]]] = [(tuple(t for _, t in stack), [])]
        for line in pages[page].split("\n"):
            match = re.match(r"(#{1,6})\s+(.+)", line)
            title = match[2].strip() if match else ""
            if match and title.rstrip(":").upper() not in CALLOUTS:
                level = len(match[1])
                stack = [h for h in stack if h[0] < level] + [(level, title)]
                sections.append((tuple(t for _, t in stack), []))
            else:
                sections[-1][1].append(title or line)

        # Fold short sections into the previous one on the same page.
        folded: list[tuple[tuple[str, ...], str]] = []
        for path, lines in sections:
            body = "\n".join(lines).strip()
            if not body:
                continue
            same_chapter = folded and folded[-1][0][:1] == path[:1]
            if same_chapter and len(folded[-1][1]) + len(body) < MERGE_BELOW:
                before_path, before = folded[-1]
                folded[-1] = (before_path, f"{before}\n\n{path[-1]}\n{body}")
            else:
                folded.append((path, body))

        number = 0
        for path, body in folded:
            section = " > ".join(path)
            for part in _split_section(body):
                number += 1
                docs.append(
                    Document(
                        id=f"{manual.id}#p{page:03}#{number:02}",
                        # The heading trail is embedded too: "Turn off the appliance and call
                        # for service" means little without its appliance and section.
                        page_content=f"{manual.label} | {section or 'General'}\n\n{part}",
                        metadata={
                            "manual_id": manual.id,
                            "appliance": manual.appliance,
                            "brand": manual.brand,
                            "model": manual.model,
                            "section": section or "General",
                            "page": page,
                            "source": manual.file,
                        },
                    )
                )
    return docs
