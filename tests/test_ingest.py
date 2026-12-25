import csv
import re
from dataclasses import replace

import pytest
from langchain_core.messages import AIMessage

from rag import extract
from rag.chunk import MAX_CHARS, chunk_pages
from rag.config import ROOT, load_manuals, parse_pages

DRYER = load_manuals()["lg-dryer"]


@pytest.fixture(scope="session")
def pages():
    return extract.read_text_pages(DRYER)


@pytest.fixture(scope="session")
def chunks(pages):
    return chunk_pages(DRYER, pages)


def plain(text):
    return re.sub(r"\W+", " ", text)


def test_page_lists_match_the_decisions_document():
    doc = (ROOT / "docs" / "data-decisions.md").read_text()
    rows = dict(re.findall(r"\(`([^`]+\.pdf)`\) \| \d+ \| ([\d, -]+) \|", doc))
    assert {m.file: m.pages for m in load_manuals().values()} == {
        f: parse_pages(p) for f, p in rows.items()
    }


def test_image_pages_are_included_pages():
    for m in load_manuals().values():
        assert set(m.image_pages) <= set(m.pages)
        assert set(m.expected_codes) <= set(m.image_pages)


def test_excluded_content_is_gone(pages):
    text = "\n".join(pages.values())
    for phrase in ("ARBITRATION", "FCC Notice", "Open Source Software Notice"):
        assert phrase not in text
    assert "Smart Diagnosis" in pages[45]


def test_page_numbers_go_but_step_numbers_stay(pages):
    assert not re.match(r"\W*(22|INSTALLATION 22|22 INSTALLATION)\b", pages[22])
    assert re.search(r"\b5 Turn on your laundry", pages[22])


def test_columns_are_read_in_order(pages):
    assert extract.shuffled_pages(DRYER, pages) == []
    # Page 41 mixes TurboSteam and Reduce Static when its text is extracted.
    as_text = replace(DRYER, pages=[41], image_pages=[], drop_text={})
    assert extract.shuffled_pages(as_text, extract.read_text_pages(as_text)) == [41]


def test_row_labels_are_repeated(pages):
    rows = [r for r in pages[51].split("\n") if "Energy Saver option is selected" in r]
    assert rows[0].startswith("|The appliance does not heat.|")
    assert "|to dry.|" not in pages[51]


def test_chunks_are_usable(chunks):
    assert len({c.id for c in chunks}) == len(chunks)
    assert max(len(c.page_content) for c in chunks) < MAX_CHARS + 200
    assert all(c.page_content.startswith("LG dryer (DLGX4081B) | ") for c in chunks)


def test_eval_evidence_survives_chunking(chunks):
    with open(ROOT / "eval" / "questions.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["source_pdf"] == DRYER.file and r["evidence"]]
    checked = 0
    for r in rows:
        targets = {int(p) for p in r["pdf_pages"].split(";")} - set(DRYER.image_pages)
        if not targets:
            continue
        checked += 1
        assert any(
            plain(r["evidence"]) in plain(c.page_content) for c in chunks if c.metadata["page"] in targets
        ), r["id"]
    assert checked >= 4


class FakeVision:
    def __init__(self, text, stop="stop"):
        self.text, self.stop, self.calls = text, stop, 0

    def batch(self, requests, config=None):
        self.calls += len(requests)
        return [AIMessage(self.text, response_metadata={"finish_reason": self.stop}) for _ in requests]


ALL_CODES = " ".join(c for codes in DRYER.expected_codes.values() for c in codes)


def test_image_pages_are_read_once(tmp_path, monkeypatch):
    monkeypatch.setattr(extract, "PAGE_CACHE", tmp_path)
    vision = FakeVision(ALL_CODES)
    assert set(extract.read_image_pages(DRYER, vision)) == set(DRYER.image_pages)
    extract.read_image_pages(DRYER, vision)
    assert vision.calls == len(DRYER.image_pages)


@pytest.mark.parametrize("text, stop", [("d8O dGO dGs 218 114", "stop"), (ALL_CODES, "length")])
def test_bad_image_readings_stop_ingestion(tmp_path, monkeypatch, text, stop):
    monkeypatch.setattr(extract, "PAGE_CACHE", tmp_path)
    with pytest.raises(RuntimeError, match="page 50"):
        extract.read_image_pages(DRYER, FakeVision(text, stop))
    assert not (tmp_path / DRYER.id / "p050.md").exists()


# --- the whole collection ---------------------------------------------------


@pytest.fixture(scope="session")
def all_pages():
    return {
        m.id: extract.read_text_pages(m) | extract.cached_image_pages(m)
        for m in load_manuals().values()
    }


def test_every_included_page_has_text(all_pages):
    for m in load_manuals().values():
        assert set(all_pages[m.id]) == set(m.pages)
        # Pages 89 and 106 of the TV guide only hold 3D sections.
        empty = {p for p, text in all_pages[m.id].items() if not text}
        assert empty <= ({89, 106} if m.id == "sony-tv" else set()), m.id


def test_expected_codes_were_transcribed(all_pages):
    for m in load_manuals().values():
        for page in m.expected_codes:
            assert extract.missing_codes(m, page, all_pages[m.id][page]) == []


def test_tv_guide_has_no_3d_or_oled_content(all_pages):
    text = "\n".join(all_pages["sony-tv"].values())
    assert not re.search(r"\b3D|OLED|Panel refresh|Pixel shift", text)
    assert "asking for permission" in text  # section 106, between two dropped ones
    assert "# Setting a timer" in text  # section 84, on the same page as a dropped one


def test_footers_and_markup_are_gone(all_pages):
    for text in all_pages["dacor-fridge"].values():
        assert not re.search(r"\.indd|\d{4}-\d\d-\d\d|<mark>|~~", text)
    assert not any(re.search(r"\n\d+\Z", t) for t in all_pages["deco-router"].values())


def test_fridge_causes_stay_with_their_symptom(all_pages):
    row = next(r for r in all_pages["dacor-fridge"][45].split("\n") if "just been installed" in r)
    assert "Ice maker does not make ice." in row


def test_all_eval_evidence_is_ingested(all_pages):
    ids = {m.file: m.id for m in load_manuals().values()}
    missing = []
    with open(ROOT / "eval" / "questions.csv", newline="") as f:
        for r in csv.DictReader(f):
            # "VISUAL: ..." names a place on the page instead of quoting it.
            if not r["evidence"] or r["evidence"].startswith("VISUAL") or ";" in r["source_pdf"]:
                continue
            pages = all_pages[ids[r["source_pdf"]]]
            text = plain(" ".join(pages.get(int(p), "") for p in r["pdf_pages"].split(";")))
            if plain(r["evidence"]).strip().lower() not in text.lower():
                missing.append(r["id"])
    assert missing == []


def test_general_safety_chapters_are_left_out(all_pages):
    text = plain(" ".join(t for pages in all_pages.values() for t in pages.values()))
    assert "We have provided many important safety messages" not in text
    for manual_id, page, words in (
        ("lg-dryer", 6, "unplug it immediately"),
        ("lg-washer", 5, "unplug it immediately"),
        ("dacor-fridge", 13, "Do not use a ventilating fan"),
    ):
        kept = all_pages[manual_id][page]
        assert words in kept and len(kept) < 900  # the emergency items, without the rest of the list
    assert "WHAT TO DO IF YOU SMELL GAS" in text  # kept: an emergency procedure
    assert "A 120 Volt 60 Hz AC only" in text  # kept: the microwave's electrical requirements
