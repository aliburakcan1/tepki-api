"""Admin-managed equivalent names; annotations themselves are never rewritten."""
import logging
import re
import unicodedata
from datetime import datetime, timezone
from typing import Any, Dict, List, NoReturn, Optional

from bson import ObjectId
from bson.errors import InvalidId
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator
from pymongo import ReturnDocument
from pymongo.errors import DuplicateKeyError, PyMongoError

logger = logging.getLogger(__name__)
COLLECTION = "people_alias"
MAX_NAME = 100
MAX_ALIASES = 25
PAGE_SIZE = 20


def clean_name(value: str) -> str:
    return " ".join(unicodedata.normalize("NFC", value).split())


def name_key(value: str) -> str:
    return clean_name(value).casefold()


class AliasFields(BaseModel):
    model_config = ConfigDict(extra="forbid")
    canonical_name: str = Field(min_length=1, max_length=MAX_NAME)
    aliases: List[str] = Field(min_length=1, max_length=MAX_ALIASES)

    @model_validator(mode="after")
    def normalize_names(self):
        self.canonical_name = clean_name(self.canonical_name)
        if not self.canonical_name or self.canonical_name == "-":
            raise ValueError("Canonical name must not be empty")
        seen = {name_key(self.canonical_name)}
        aliases = []
        for value in self.aliases:
            value = clean_name(value)
            if not value or value == "-" or len(value) > MAX_NAME:
                raise ValueError(f"Each alias must contain 1 to {MAX_NAME} characters")
            key = name_key(value)
            if key not in seen:
                aliases.append(value)
                seen.add(key)
        if not aliases:
            raise ValueError("At least one distinct alias is required")
        self.aliases = aliases
        return self


def _id(value: str) -> ObjectId:
    try:
        return ObjectId(value)
    except (InvalidId, TypeError) as exc:
        raise HTTPException(404, "Name mapping not found") from exc


def serialize_alias(document: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": str(document["_id"]),
        "canonical_name": document["canonical_name"],
        "aliases": document["aliases"],
        "revision": document["revision"],
        "updated_at": document["updated_at"].replace(tzinfo=timezone.utc).isoformat(),
    }


class PeopleAliasService:
    def __init__(self, database: Any):
        if database is None:
            logger.error("Alias lookup requested before MongoDB connection")
            raise PyMongoError("Database is not available for name lookup")
        self.collection = database[COLLECTION]

    async def ensure_indexes(self) -> None:
        await self.collection.create_index("names", unique=True, name="alias_names_unique")
        await self.collection.create_index([("canonical_key", 1), ("_id", 1)], name="alias_order")

    async def expand(self, query: str) -> List[str]:
        """Expand an exact full name only, avoiding accidental substring matches."""
        document = await self.collection.find_one({"names": name_key(query)})
        if document is None:
            return [query]
        # Normalized lookup keys can agree while literal keyword searches do not.
        pattern = re.compile(re.escape(query), re.IGNORECASE)
        return [query] + [
            name for name in [document["canonical_name"], *document["aliases"]]
            if pattern.fullmatch(name) is None
        ]

    async def list(self, page: int, query: str) -> Dict[str, Any]:
        match = {}
        if query:
            pattern = re.compile(re.escape(clean_name(query)), re.IGNORECASE)
            match = {"$or": [{"canonical_name": pattern}, {"aliases": pattern}]}
        documents = await self.collection.find(match).sort([
            ("canonical_key", 1), ("_id", 1),
        ]).skip((page - 1) * PAGE_SIZE).limit(PAGE_SIZE + 1).to_list(length=PAGE_SIZE + 1)
        return {"items": [serialize_alias(doc) for doc in documents[:PAGE_SIZE]], "has_more": len(documents) > PAGE_SIZE}

    async def expand_filter_names(self, name: str) -> List[str]:
        document = await self.collection.find_one({"names": name_key(name)})
        return list(document["names"]) if document else [name_key(name)]

    async def save(
        self, uid: str, fields: AliasFields, alias_id: Optional[str] = None, revision: Optional[int] = None,
    ) -> Dict[str, Any]:
        now = datetime.now(timezone.utc)
        values = {
            **fields.model_dump(),
            "canonical_key": name_key(fields.canonical_name),
            "names": [name_key(name) for name in [fields.canonical_name, *fields.aliases]],
            "updated_at": now,
            "updated_by": uid,
        }
        try:
            if alias_id is None:
                document = {"_id": ObjectId(), **values, "revision": 1, "created_at": now, "created_by": uid}
                await self.collection.insert_one(document)
            else:
                document = await self.collection.find_one_and_update(
                    {"_id": _id(alias_id), "revision": revision},
                    {"$set": values, "$inc": {"revision": 1}},
                    return_document=ReturnDocument.AFTER,
                )
                if document is None:
                    await self._missing_or_conflict(alias_id)
        except DuplicateKeyError as exc:
            logger.warning("Alias save blocked by overlapping name uid=%s id=%s", uid, alias_id)
            raise HTTPException(409, "A name already belongs to another mapping; edit that mapping instead") from exc
        logger.info("Alias saved uid=%s id=%s revision=%s", uid, document["_id"], document["revision"])
        return serialize_alias(document)

    async def delete(self, uid: str, alias_id: str, revision: int) -> Dict[str, bool]:
        deleted = await self.collection.find_one_and_delete({"_id": _id(alias_id), "revision": revision})
        if deleted is None:
            await self._missing_or_conflict(alias_id)
        logger.info("Alias deleted uid=%s id=%s revision=%s", uid, alias_id, revision)
        return {"deleted": True}

    async def _missing_or_conflict(self, alias_id: str) -> NoReturn:
        if await self.collection.find_one({"_id": _id(alias_id)}) is None:
            raise HTTPException(404, "Name mapping not found")
        raise HTTPException(409, "Name mapping changed; reload it before saving or deleting")


def get_people_alias_service() -> PeopleAliasService:
    from app.database import database

    if database.database is None:
        logger.error("Alias service requested before MongoDB connection")
        raise HTTPException(503, "Database is not available")
    return PeopleAliasService(database.database)
