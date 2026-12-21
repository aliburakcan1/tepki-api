import hashlib
import json
import unicodedata
from typing import Any, Dict
from uuid import NAMESPACE_URL, uuid5


DENSE_MODEL = "intfloat/multilingual-e5-small"
SPARSE_MODEL = "qdrant/bm25"
DENSE_SIZE = 384
TEXT_FIELDS = (
    "title", "content", "description", "people", "tags",
    "program", "sport", "music", "animal", "art",
)


def prepare_search_text(annotation: Dict[str, Any]) -> str:
    parts = []
    for field in TEXT_FIELDS:
        value = annotation.get(field)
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
