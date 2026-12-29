import hashlib
import json
import re
import unicodedata
from typing import Any, Dict, Optional
from uuid import NAMESPACE_URL, uuid5


DENSE_MODEL = "intfloat/multilingual-e5-small"
SPARSE_MODEL = "qdrant/bm25"
DENSE_SIZE = 384
TEXT_FIELDS = (
    "title", "content", "description", "people", "tags",
    "program", "sport", "music", "animal", "art",
)


# Appended after the annotation, summary first: E5 truncates its input at 512 tokens.
OVERVIEW_FIELDS = ("summary", "transcript")
# Transcription notes such as "[Müzik]" or "[telif hakkı nedeniyle atlandı]" are not speech.
_TRANSCRIPT_MARKER = re.compile(r"\[[^\]]*\]")


def _spoken_text(transcript: Any) -> str:
    if not isinstance(transcript, str):
        return ""
    text = _TRANSCRIPT_MARKER.sub(" ", transcript)
    return text if any(char.isalnum() for char in text) else ""


def prepare_search_text(annotation: Dict[str, Any], overview: Optional[Dict[str, Any]] = None) -> str:
    parts = []
    values = [annotation.get(field) for field in TEXT_FIELDS]
    overview = overview or {}
    values += [overview.get("summary"), _spoken_text(overview.get("transcript"))]
    for value in values:
        for item in value if isinstance(value, list) else [value]:
            if not isinstance(item, str):
                continue
            text = " ".join(unicodedata.normalize("NFC", item).split())
            if text and text != "-" and text not in parts:
                parts.append(text)
    return " ".join(parts)


def point_id(tweet_id: str) -> str:
    return str(uuid5(NAMESPACE_URL, f"tepki:tweet:{tweet_id}"))


def content_hash(text: str, schema_version: int) -> str:
    serialized = json.dumps(
        [text, schema_version, DENSE_MODEL, SPARSE_MODEL, "turkish", "e5-prefix-v1"],
        ensure_ascii=False,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()
