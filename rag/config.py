"""Settings and the manual catalog."""

from dataclasses import dataclass, field
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
MANUALS_DIR = ROOT / "Manuals"
PAGE_CACHE = ROOT / "data" / "pages"

CHAT_MODEL = "gpt-6.2-sol"
JUDGE_MODEL = "gpt-6.2-sol"  # checks answers in eval/judge.py
EMBED_MODEL = "llama-text-embed-v2"  # hosted by Pinecone
EMBED_DIMENSION = 1024
SPARSE_MODEL = "pinecone-sparse-english-v0"  # keyword search, also hosted by Pinecone
INDEX_NAME = "appliance-helper"
SPARSE_INDEX_NAME = "appliance-helper-sparse"
NAMESPACE = "manuals"
TOP_K = 6

load_dotenv(ROOT / ".env")


def parse_pages(spec: str) -> list[int]:
    """'3-5, 9' -> [3, 4, 5, 9]"""
    pages = []
    for part in filter(None, (p.strip() for p in spec.split(","))):
        first, _, last = part.partition("-")
        pages.extend(range(int(first), int(last or first) + 1))
    return pages


@dataclass(frozen=True)
class Manual:
    id: str
    file: str
    appliance: str
    brand: str
    model: str
    ready: bool
    pages: list[int]
    image_pages: list[int]
    expected_codes: dict[int, list[str]] = field(default_factory=dict)
    drop_text: dict[int, dict[str, str]] = field(default_factory=dict)
    keep_only: dict[int, list[str]] = field(default_factory=dict)
    drop_lines: list[str] = field(default_factory=list)
    drop_sections: list[int] = field(default_factory=list)
    icon: str = "🔧"
    samples: list[str] = field(default_factory=list)

    @property
    def path(self) -> Path:
        return MANUALS_DIR / self.file

    @property
    def label(self) -> str:
        return f"{self.brand} {self.appliance} ({self.model})"

    @property
    def display_name(self) -> str:
        """The kind of appliance as people see it. `label` is part of the stored passages, so it stays as is."""
        return {"tv": "TV", "coffee": "coffee machine"}.get(self.appliance, self.appliance)

    @property
    def display_label(self) -> str:
        return f"{self.brand} {self.display_name} ({self.model})"


def load_manuals(path: Path = ROOT / "manuals.yaml") -> dict[str, Manual]:
    manuals = {}
    for manual_id, entry in yaml.safe_load(path.read_text()).items():
        entry = dict(entry)
        entry["pages"] = parse_pages(entry["pages"])
        entry["image_pages"] = parse_pages(entry.get("image_pages", ""))
        entry["drop_sections"] = parse_pages(entry.get("drop_sections", ""))
        manuals[manual_id] = Manual(id=manual_id, **entry)
    return manuals


def ready_manuals() -> list[Manual]:
    return [m for m in load_manuals().values() if m.ready]
