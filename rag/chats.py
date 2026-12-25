"""The most recent chats, kept in a file so they survive a refresh or a restart.

There is no login, so everyone who can open the app sees the same chats.
"""

import json
import os
import threading

from .config import ROOT

CHATS_FILE = ROOT / "data" / "chats.json"
MAX_CHATS = 10

_lock = threading.Lock()  # browser tabs share this process


def recent_chats() -> list[dict]:
    """Each chat has an id, a title and messages. The last one used comes first."""
    try:
        return json.loads(CHATS_FILE.read_text())
    except FileNotFoundError:
        return []
    except json.JSONDecodeError:
        CHATS_FILE.replace(CHATS_FILE.with_suffix(".broken.json"))  # keep it, but don't let it block the app
        return []


def save_chat(chat_id: str, messages: list[dict]) -> None:
    """Add or update a chat, and drop the ones unused for longest beyond MAX_CHATS."""
    with _lock:
        others = [c for c in recent_chats() if c["id"] != chat_id]
        chat = {"id": chat_id, "title": messages[0]["content"], "messages": messages}
        CHATS_FILE.parent.mkdir(parents=True, exist_ok=True)
        # Write a new file and swap it in, so a crash can't leave half a file.
        temporary = CHATS_FILE.with_suffix(".tmp")
        temporary.write_text(json.dumps([chat, *others][:MAX_CHATS], ensure_ascii=False))
        os.replace(temporary, CHATS_FILE)
