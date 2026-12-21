"""Idempotent scalar-to-list migration with compare-and-set writes."""
import logging
from typing import Any, Dict

from app.annotations.fields import normalize_fields

logger = logging.getLogger(__name__)
LEGACY_FIELDS = ("program", "music", "animal", "sport")


def list_field_updates(fields: Dict[str, Any]) -> Dict[str, Any]:
    updates = {}
    for name in (*LEGACY_FIELDS, "art"):
        value = fields.get(name)
        if value is not None and not isinstance(value, (str, list)):
            raise ValueError(f"{name} must be a string, list or null")
        if isinstance(value, list):
            if not all(isinstance(item, str) for item in value):
                raise ValueError(f"{name} list contains a non-string value")
            continue
        if name == "art" and isinstance(value, str):
            raise ValueError("art must be a list or null")
        updates[name] = normalize_fields(fields)[name]
    return updates


async def migrate_list_fields(database: Any, annotation_collection: str, *, apply: bool = False) -> Dict[str, Any]:
    report = {"mode": "apply" if apply else "dry-run", "collections": {}}
    for collection_name, containers in (
        (annotation_collection, ("",)),
        ("annotation_contribution", ("fields", "base_fields")),
    ):
        collection = database[collection_name]
        counts = {"scanned": 0, "eligible": 0, "updated": 0, "conflicts": 0, "invalid": 0}
        async for document in collection.find({}):
            counts["scanned"] += 1
            updates = {}
            expected = {"_id": document["_id"]}
            try:
                for container in containers:
                    fields = document if not container else document.get(container)
                    if fields is None and container == "base_fields":
                        continue
                    if not isinstance(fields, dict):
                        raise ValueError(f"{container} must be an object")
                    changes = list_field_updates(fields)
                    for name, value in changes.items():
                        path = f"{container}.{name}" if container else name
                        updates[path] = value
                        if not container:
                            expected[path] = fields[name] if name in fields else {"$exists": False}
                    if container and changes:
                        expected[container] = fields
            except ValueError as exc:
                counts["invalid"] += 1
                logger.error("List migration invalid collection=%s id=%s: %s", collection_name, document["_id"], exc)
                continue
            if not updates:
                continue
            counts["eligible"] += 1
            if apply:
                result = await collection.update_one(expected, {"$set": updates})
                if result.matched_count != 1:
                    counts["conflicts"] += 1
                    logger.warning("List migration concurrent change collection=%s id=%s", collection_name, document["_id"])
                else:
                    counts["updated"] += 1
        report["collections"][collection_name] = counts
        logger.info("List migration collection=%s counts=%s", collection_name, counts)
    return report
