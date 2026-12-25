"""PDF pages -> clean Markdown, one string per page."""

import base64
import re

import pymupdf
import pymupdf4llm

from .config import CHAT_MODEL, PAGE_CACHE, Manual

TRANSCRIBE_PROMPT = """Transcribe this page of an appliance manual into Markdown.

- English text only. Skip any text in other languages.
- On two-column pages, read the whole left column first, then the right one. Full-width sections come in their place from top to bottom.
- Copy the wording exactly. Do not summarize, correct or add anything.
- Use # headings that follow the page's visual hierarchy. Write NOTE, WARNING and CAUTION labels in bold, not as headings.
- Write tables as Markdown tables. If a cell spans several rows, repeat its text in each row.
- If shading or color in a table carries a meaning, such as "default setting", write that meaning in the cell, for example Warm (default).
- Display codes are drawn in a seven-segment style. Write them as the characters a person would read on the display, for example d90, tE1, PS. Write the "big" display as bIg, without spaces.
- Skip the running header, the printed page number and side tabs.
- Describe a diagram in one line only if it carries information that the text does not.

Reply with the Markdown only."""


def page_image(manual: Manual, page: int, dpi: int = 150) -> bytes:
    with pymupdf.open(manual.path) as doc:
        return doc[page - 1].get_pixmap(dpi=dpi).tobytes("png")


# --- text pages -------------------------------------------------------------


def _drop_picture_noise(match: re.Match) -> str:
    """Keep labels found inside pictures, unless they are single stray letters."""
    lines = [x.strip() for x in match[1].split("<br>") if x.strip()]
    useful = [x for x in lines if len(x) > 3]
    return "\n".join(useful) if len(useful) > len(lines) / 2 else ""


def _tidy_tables(text: str) -> str:
    """Repeat a row label that spans several rows, so every row stands alone."""
    out: list[str] = []
    rows: list[list[str]] = []

    def flush() -> None:
        if not rows:
            return
        # The layout parser can split one label over two rows ("Clothes take too long" /
        # "to dry."). A label starting in lower case continues the one above.
        labels: list[str] = []
        owner: list[int] = []
        for row in rows:
            cell = row[0]
            if labels and (not cell or cell[0].islower()):
                labels[-1] = f"{labels[-1]} {cell}".strip()
            else:
                labels.append(cell)
            owner.append(len(labels) - 1)
        for row, i in zip(rows, owner):
            out.append("|" + "|".join([labels[i], *row[1:]]) + "|")
        rows.clear()

    in_body = False
    for line in text.split("\n"):
        if not line.startswith("|"):
            flush()
            in_body = False
            out.append(line)
        elif re.fullmatch(r"\|(:?-+:?\|)+", line):
            out.append(line)
            in_body = True
        elif in_body:
            rows.append([c.strip() for c in line.strip()[1:-1].split("|")])
        else:
            out.append(line)
    flush()
    return "\n".join(out)


def clean_markdown(text: str, page: int) -> str:
    text = re.sub(
        r"<!-- Start of picture text -->(.*?)<!-- End of picture text -->",
        _drop_picture_noise,
        text,
        flags=re.S,
    )
    text = re.sub(r"<sup>\W*TM\W*</sup>", "", text)
    text = text.replace("<br>", " ")
    # Emphasis carries no meaning for search and splits words such as "the**Power**button".
    text = re.sub(r"(?<=\w)\*\*(?=\w)", " ", text).replace("**", "")
    # Running header: only the printed page number next to a capitalized section name.
    # Other lines that hold just a number can be step numbers, so they stay.
    text = re.sub(rf"\A\s*(?:{page}\s+[A-Z &]+|[A-Z &]+\s+{page})\s*\n", "", text)
    text = _tidy_tables(text)
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


KEPT_TITLE = "Emergency: smoke, burning smell or gas leak"  # ours; the manuals just list these items


def _keep_only(text: str, starts: list[str], where: str) -> str:
    """The list items that start with the given words, each with its indented sub-items."""
    kept = [f"# {KEPT_TITLE}"]
    items = re.split(r"\n(?=- )", text)
    for start in starts:
        found = [i for i in items if i.startswith(f"- {start}")]
        if len(found) != 1:
            raise ValueError(f"{where}: expected one item starting with {start!r}, found {len(found)}")
        kept.append(found[0].strip())
    return "\n\n".join(kept)


def _apply_drop_text(manual: Manual, page: int, text: str) -> str:
    if rule := manual.drop_text.get(page):
        return _drop_range(text, rule["from"], rule["to"], f"{manual.id} page {page}")
    return text


def _drop_range(text: str, start: str, end: str, where: str) -> str:
    i = text.find(start)
    j = text.find(end, i)
    if i < 0 or j < 0:
        raise ValueError(f"{where}: can't find the text to drop ({start!r} to {end!r})")
    # Cut whole lines, so heading markers aren't left behind.
    i = text.rfind("\n", 0, i) + 1
    j = text.rfind("\n", 0, j) + 1
    return text[:i] + text[j:]


def _drop_lines(text: str, patterns: list[str]) -> str:
    kept = [x for x in text.split("\n") if not any(re.search(p, x) for p in patterns)]
    text = re.sub(r"</?u>|</?mark>|~~", "", "\n".join(kept))
    text = re.sub(r"\[(https?://[^\]]+)\]\([^)]*\)", r"\1", text)  # keep a link's visible address
    return re.sub(r"\n{3,}", "\n\n", text).strip()


# --- guides with numbered sections (Sony) -----------------------------------

TITLE_SIZE = 18  # points; only section titles are printed this large


def _numbered_sections(manual: Manual) -> tuple[dict[int, list[str]], dict[int, int]]:
    """Section number -> its heading trail, and page -> the section that is open at its top."""
    trails: dict[int, list[str]] = {}
    titles: dict[int, str] = {}
    open_at: dict[int, int] = {}
    current = 0
    in_trail = in_title = False
    with pymupdf.open(manual.path) as doc:
        for number, page in enumerate(doc, 1):
            open_at[number] = current
            for block in page.get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    text = "".join(s["text"] for s in line["spans"]).strip()
                    size = max((s["size"] for s in line["spans"]), default=0)
                    match = re.match(r"\[(\d+)\]\s*(.*)", text)
                    if re.fullmatch(r"[\d\s]*", text):
                        continue  # page and step numbers
                    if match and int(match[1]) == current + 1:
                        current += 1
                        trails[current], titles[current] = [match[2]], ""
                        in_trail = in_title = True
                    elif in_title and size >= TITLE_SIZE:
                        titles[current] = f"{titles[current]} {text}".strip()
                        in_trail = False
                    elif in_trail:
                        trails[current][0] += f" {text}"  # a trail that wraps to a second line
                    elif titles.get(current):
                        in_title = False
    full = {
        n: [*(p.strip() for p in trails[n][0].split("|") if p.strip()), titles[n]] for n in trails
    }
    return full, open_at


def _apply_sections(manual: Manual, pages: dict[int, str]) -> dict[int, str]:
    """Drop unwanted sections, and start every other one with its full heading trail."""

    def squash(s: str) -> str:
        return re.sub(r"[^a-z0-9]", "", s.lower())

    trails, open_at = _numbered_sections(manual)
    result = {}
    for page, text in pages.items():
        current = open_at[page]
        out: list[str] = []

        def start(section: int) -> None:
            if section and section not in manual.drop_sections:
                out.extend(f"{'#' * i} {t}\n" for i, t in enumerate(trails[section], 1))

        start(current)
        # What is still printed of the heading that we have just written ourselves.
        pending = "".join(map(squash, trails[current])) if current else ""
        for line in text.split("\n"):
            match = re.match(r"(?:- )?\[(\d+)\]", line)
            if match and int(match[1]) == current + 1:
                current += 1
                start(current)
                pending = "".join(map(squash, trails[current]))
                continue
            if current == 0 or current in manual.drop_sections:
                continue
            if pending and squash(line):
                if squash(line) in pending:
                    continue
                pending = ""
            if heading := re.match(r"(#+) (.*)", line):
                level = min(6, len(trails[current]) + len(heading[1]))
                # Numbered steps are printed in bold and get mistaken for headings.
                is_step = re.match(r"\d+ ", heading[2])
                line = heading[2] if is_step else f"{'#' * level} {heading[2]}"
            out.append(line)
        result[page] = re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()
    return result


def read_text_pages(manual: Manual) -> dict[int, str]:
    wanted = [p for p in manual.pages if p not in manual.image_pages]
    if not wanted:
        return {}
    results = pymupdf4llm.to_markdown(
        str(manual.path), pages=[p - 1 for p in wanted], page_chunks=True, show_progress=False
    )
    pages = {}
    for page, result in zip(wanted, results, strict=True):
        text = clean_markdown(result["text"], page)
        text = _apply_drop_text(manual, page, text)
        if starts := manual.keep_only.get(page):
            text = _keep_only(text, starts, f"{manual.id} page {page}")
        if manual.drop_lines:
            text = _drop_lines(text, manual.drop_lines)
        pages[page] = text
    return _apply_sections(manual, pages) if manual.drop_sections else pages


def shuffled_pages(manual: Manual, pages: dict[int, str]) -> list[int]:
    """Two-column pages where the extracted text jumps from the right column back to the left.

    That mixes the steps of separate procedures. A page with several two-column bands
    can be flagged although it is fine, so check the page before moving it to image_pages.
    """

    def squash(s: str) -> str:
        return re.sub(r"[^a-z0-9]", "", s.lower())

    flagged = []
    with pymupdf.open(manual.path) as doc:
        for number, text in pages.items():
            page, squashed, found = doc[number - 1], squash(text), []
            middle = page.rect.width / 2
            for x0, _, x1, _, block, _, kind in page.get_text("blocks"):
                key = squash(block)[:40]
                # Short or repeated text can't be placed reliably.
                if kind != 0 or len(key) < 20 or squashed.count(key) != 1:
                    continue
                side = "L" if x1 < middle * 1.06 else "R" if x0 > middle * 0.94 else "F"
                found.append((squashed.index(key), side))
            if "RL" in "".join(side for _, side in sorted(found)):
                flagged.append(number)
    return flagged


# --- image pages ------------------------------------------------------------


def _cache_file(manual: Manual, page: int):
    return PAGE_CACHE / manual.id / f"p{page:03}.md"


def missing_codes(manual: Manual, page: int, text: str) -> list[str]:
    words = {w.casefold() for w in re.findall(r"[A-Za-z0-9]+", text)}
    return [c for c in manual.expected_codes.get(page, []) if c.casefold() not in words]


def cached_image_pages(manual: Manual) -> dict[int, str]:
    files = {p: _cache_file(manual, p) for p in manual.image_pages}
    return {p: _apply_drop_text(manual, p, f.read_text()) for p, f in files.items() if f.exists()}


def read_image_pages(manual: Manual, llm=None) -> dict[int, str]:
    """Transcribe pages with the chat model. Results are cached, so each page is paid for once."""
    pages = cached_image_pages(manual)
    todo = [p for p in manual.image_pages if p not in pages]
    if not todo:
        return pages
    if llm is None:
        from .llm import chat_model

        llm = chat_model(CHAT_MODEL)
    requests = [
        [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "base64": base64.b64encode(page_image(manual, p)).decode(),
                        "mime_type": "image/png",
                    },
                    {"type": "text", "text": TRANSCRIBE_PROMPT},
                ],
            }
        ]
        for p in todo
    ]
    problems = []
    for page, reply in zip(todo, llm.batch(requests, config={"max_concurrency": 4})):
        stop = reply.response_metadata.get("finish_reason", "stop")
        text = reply.text.strip()
        if stop != "stop" or not text:
            problems.append(f"page {page}: no complete transcription (finish reason: {stop})")
        elif lost := missing_codes(manual, page, text):
            problems.append(f"page {page}: codes not found in the transcription: {', '.join(lost)}")
        else:
            file = _cache_file(manual, page)
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(text)  # the whole page; drop_text applies when it is used
            pages[page] = _apply_drop_text(manual, page, text)
    if problems:
        raise RuntimeError(
            f"{manual.id}: some image pages failed. Good pages were cached; run again to retry.\n  "
            + "\n  ".join(problems)
        )
    return pages
