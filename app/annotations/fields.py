"""Annotation field model, normalization and strict tweet input parsing."""
import re
import unicodedata
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator

LIST_FIELDS = ("people", "tags", "program", "music", "animal", "sport", "art")
VOCABULARY_FIELDS = LIST_FIELDS
FIELD_NAMES = ("title", "content") + LIST_FIELDS

MAX_TITLE = 200
MAX_CONTENT = 5000
MAX_LIST_ITEMS = 25
MAX_LIST_ITEM = 100
MAX_INPUT = 500

_TWEET_ID = re.compile(r"^[0-9]{1,20}$")
_X_USERNAME = re.compile(r"[A-Za-z0-9_]{1,15}")
_TWEET_HOSTS = {
    "x.com", "www.x.com", "mobile.x.com",
    "twitter.com", "www.twitter.com", "mobile.twitter.com",
}
_STATUS_PATH = re.compile(
    r"^/(?:(?:[A-Za-z0-9_]{1,15})|i|i/web)/status(?:es)?/([0-9]{1,20})"
    r"(?:/(?:photo|video)/[1-4])?/?$"
)


def valid_x_username(value: Any) -> Optional[str]:
    return value if isinstance(value, str) and _X_USERNAME.fullmatch(value) else None


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        value = str(value)
    text = unicodedata.normalize("NFC", value).strip()
    return "" if text == "-" else text


def _clean_list(values: Any) -> List[str]:
    if values is None:
        return []
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, (list, tuple)):
        values = [values]
    result: List[str] = []
    seen = set()
    for value in values:
        text = " ".join(_clean_text(value).split())
        key = text.casefold()
        if text and key not in seen:
            seen.add(key)
            result.append(text)
    return result


def _clean_scalar(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return ", ".join(_clean_list(value))
    return " ".join(_clean_text(value).split())


class AnnotationFields(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(default="", max_length=MAX_TITLE)
    content: str = Field(default="", max_length=MAX_CONTENT)
    people: List[str] = Field(default_factory=list, max_length=MAX_LIST_ITEMS)
    tags: List[str] = Field(default_factory=list, max_length=MAX_LIST_ITEMS)
    program: List[str] = Field(default_factory=list, max_length=MAX_LIST_ITEMS)
    music: List[str] = Field(default_factory=list, max_length=MAX_LIST_ITEMS)
    animal: List[str] = Field(default_factory=list, max_length=MAX_LIST_ITEMS)
    sport: List[str] = Field(default_factory=list, max_length=MAX_LIST_ITEMS)
    art: List[str] = Field(default_factory=list, max_length=MAX_LIST_ITEMS)

    @field_validator("title", mode="after")
    @classmethod
    def _single_line(cls, value: str) -> str:
        return _clean_scalar(value)

    @field_validator("content", mode="after")
    @classmethod
    def _content(cls, value: str) -> str:
        return _clean_text(value)

    @field_validator("program", "music", "animal", "sport", mode="before")
    @classmethod
    def _legacy_scalar(cls, value: Any) -> Any:
        return _clean_list(value) if isinstance(value, str) or value is None else value

    @field_validator(*LIST_FIELDS, mode="after")
    @classmethod
    def _items(cls, values: List[str]) -> List[str]:
        cleaned = _clean_list(values)
        for item in cleaned:
            if len(item) > MAX_LIST_ITEM:
                raise ValueError(f"list items must be at most {MAX_LIST_ITEM} characters")
        return cleaned


def normalize_fields(document: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Convert a stored (possibly legacy) annotation into AnnotationFields JSON.

    Legacy scalar values become single-item lists, "-" placeholders become empty
    and missing content falls back to the legacy description field.
    """
    if document is None:
        return None
    content = document.get("content")
    if not _clean_text(content) and isinstance(document.get("description"), str):
        content = document.get("description")
    return {
        "title": _clean_scalar(document.get("title")),
        "content": _clean_text(content),
        "people": _clean_list(document.get("people")),
        "tags": _clean_list(document.get("tags")),
        "program": _clean_list(document.get("program")),
        "music": _clean_list(document.get("music")),
        "animal": _clean_list(document.get("animal")),
        "sport": _clean_list(document.get("sport")),
        "art": _clean_list(document.get("art")),
    }


def parse_tweet_input(value: str) -> str:
    """Return the numeric tweet ID from a bare ID or an x.com/twitter.com status URL.

    Raises ValueError for anything else. Never performs network access.
    """
    if not isinstance(value, str):
        raise ValueError("input must be a string")
    text = value.strip()
    if not text or len(text) > MAX_INPUT:
        raise ValueError("input must be a tweet URL or numeric tweet ID")
    if _TWEET_ID.match(text):
        return _valid_id(text)
    if "://" not in text and text.split("/", 1)[0].lower() in _TWEET_HOSTS:
        text = "https://" + text
    try:
        parts = urlsplit(text)
        port = parts.port
    except ValueError as exc:
        raise ValueError("input is not a valid URL") from exc
    if parts.scheme.lower() not in {"http", "https"}:
        raise ValueError("only http(s) x.com or twitter.com status URLs are accepted")
    if parts.username is not None or parts.password is not None or port is not None:
        raise ValueError("URL must not contain credentials or a port")
    if (parts.hostname or "").lower() not in _TWEET_HOSTS:
        raise ValueError("only x.com or twitter.com status URLs are accepted")
    match = _STATUS_PATH.match(parts.path)
    if not match:
        raise ValueError("URL is not a tweet status URL")
    return _valid_id(match.group(1))


def _valid_id(text: str) -> str:
    tweet_id = text.lstrip("0")
    if not tweet_id or int(tweet_id) > 2**63 - 1:
        raise ValueError("tweet ID is out of range")
    return tweet_id

def validate_tweet_id(value: str) -> str:
    """Validate a path tweet ID (digits only) and return its canonical form."""
    if not isinstance(value, str) or not _TWEET_ID.match(value):
        raise ValueError("tweet ID must be numeric")
    return _valid_id(value)