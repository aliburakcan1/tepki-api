"""Shared exact-label semantics for API, MongoDB and Qdrant payloads."""
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.annotations.fields import normalize_fields
from app.people_aliases import clean_name, name_key

FilterField = Literal["people", "program", "sport"]
FILTER_FIELDS = ("people", "program", "sport")
FILTER_SCHEMA_VERSION = 1
Label = Annotated[str, Field(min_length=1, max_length=100)]


class SearchFilters(BaseModel):
    model_config = ConfigDict(extra="forbid")
    people: list[Label] = Field(default_factory=list, max_length=5)
    program: list[Label] = Field(default_factory=list, max_length=5)
    sport: list[Label] = Field(default_factory=list, max_length=5)

    @field_validator(*FILTER_FIELDS)
    @classmethod
    def clean_labels(cls, values: list[str]) -> list[str]:
        result = {}
        for value in values:
            value = clean_name(value)
            if not value or value == "-":
                raise ValueError("Filter labels must not be empty")
            result.setdefault(name_key(value), value)
        return list(result.values())

    def active(self) -> dict[str, list[str]]:
        return {field: values for field, values in self.model_dump().items() if values}


def filter_payload(document: dict[str, Any]) -> dict[str, Any]:
    fields = normalize_fields({field: document.get(field) for field in FILTER_FIELDS})
    assert fields is not None
    return {
        "filter_schema_version": FILTER_SCHEMA_VERSION,
        **{f"filter_{field}": [name_key(value) for value in fields[field]] for field in FILTER_FIELDS},
    }


def matches_filters(document: dict[str, Any], filters: dict[str, list[str]]) -> bool:
    payload = filter_payload(document)
    return all(set(values) & set(payload[f"filter_{field}"]) for field, values in filters.items())
