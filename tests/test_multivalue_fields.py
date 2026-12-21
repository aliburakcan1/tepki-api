import asyncio
import copy
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from app.annotations.fields import AnnotationFields, LIST_FIELDS, normalize_fields
from app.annotations.migration import list_field_updates, migrate_list_fields
from app.repository import VideoRepository
from app.search_text import prepare_search_text


def test_legacy_scalars_are_preserved_as_single_values():
    fields = normalize_fields({"title": "Title", "program": "First, Second", "music": "-",
                               "animal": ["Cat", "Dog"], "sport": None})
    assert fields["program"] == ["First, Second"]
    assert fields["music"] == fields["sport"] == fields["art"] == []
    assert fields["animal"] == ["Cat", "Dog"]


def test_multivalue_fields_validate_and_normalize():
    fields = AnnotationFields(title="Title", animal=["Cat", " Dog ", "cat", "-"],
                              program=["Show 1", "Show 2"], art=["Painting", "Theatre"])
    assert fields.animal == ["Cat", "Dog"]
    assert fields.program == ["Show 1", "Show 2"]
    assert fields.art == ["Painting", "Theatre"]
    assert AnnotationFields(program="Old show").program == ["Old show"]
    with pytest.raises(ValidationError):
        AnnotationFields(art=["x" * 101])
    with pytest.raises(ValidationError):
        AnnotationFields(animal=[str(i) for i in range(26)])


def test_art_and_multiple_values_reach_search_and_public_response():
    annotation = {"title": "Title", "program": ["First", "Second"], "art": ["Painting", "Dance"]}
    assert prepare_search_text(annotation) == "Title First Second Painting Dance"
    video = asyncio.run(VideoRepository()._build_video_dict({"id": "123"}, annotation))
    assert video["program"] == ["First", "Second"]
    assert video["art"] == ["Painting", "Dance"]


def test_suggestions_use_recent_nonempty_annotations():
    from app.config import settings
    docs = [
        {"tweet_id": "1", "people": ["Zed Sparse"]},
        {"tweet_id": "2", "people": ["Ada Full"], "tags": ["full"], "program": ["Show"],
         "sport": ["Chess"], "music": ["Song"], "animal": ["Cat"], "art": ["Art"]},
        *[{"tweet_id": str(i), "music": ["", "-"]} for i in range(500)],
        {"tweet_id": "3", "people": ["Bea Also Full"], "tags": ["also-full"], "program": ["Show 2"],
         "sport": ["Chess 2"], "music": ["Song 2"], "animal": ["Dog"], "art": ["Art 2"]},
    ]
    class Cursor:
        async def __aiter__(self):
            for doc in docs:
                yield doc

        async def close(self):
            pass

    repo = VideoRepository()
    repo._get_db = AsyncMock(return_value={
        settings.mongo_annotation_collection: SimpleNamespace(
            aggregate=lambda _pipeline, **_kwargs: Cursor(),
        ),
    })

    suggestions = asyncio.run(repo.get_suggestions())
    assert suggestions["people"] == ["Zed Sparse", "Ada Full"]
    assert suggestions["tags"] == ["full", "also-full"]
    assert suggestions["art"] == ["Art", "Art 2"]


def test_suggestions_do_not_transfer_the_catalog_for_an_empty_category():
    from app.config import settings
    fields = {field: ["Newest", "Older"] for field in LIST_FIELDS if field != "art"}
    docs = [fields, *[{} for _ in range(500)]]
    transferred = []
    closed = []

    class Cursor:
        def __init__(self, match):
            self.match = match

        async def __aiter__(self):
            for doc in docs:
                for field, condition in self.match.items():
                    if field == "is_deleted":
                        continue
                    values = doc.get(field, [])
                    if isinstance(values, str):
                        values = [values]
                    if not any(re.search(condition["$regex"], value) for value in values):
                        break
                else:
                    transferred.append(doc)
                    yield doc

        async def close(self):
            closed.append(self)

    repo = VideoRepository()
    repo._get_db = AsyncMock(return_value={
        settings.mongo_annotation_collection: SimpleNamespace(
            aggregate=lambda pipeline, **kwargs: Cursor(pipeline[0]["$match"]),
        ),
    })
    suggestions = asyncio.run(repo.get_suggestions())
    assert suggestions == {**fields, "art": []}
    assert len(transferred) < len(docs)
    assert len(closed) > 0


def test_suggestions_are_cached_for_five_minutes():
    from app.config import settings
    repo = VideoRepository()
    class Cursor:
        async def __aiter__(self):
            if False:
                yield None

        async def close(self):
            pass

    calls = []
    def aggregate(_pipeline, **_kwargs):
        calls.append(True)
        return Cursor()

    repo._get_db = AsyncMock(return_value={
        settings.mongo_annotation_collection: SimpleNamespace(
            aggregate=aggregate,
        ),
    })
    asyncio.run(repo.get_suggestions())
    initial_calls = len(calls)
    assert initial_calls > 0
    asyncio.run(repo.get_suggestions())
    assert len(calls) == initial_calls


def test_migration_preserves_lists_and_legacy_values_without_splitting_or_truncation():
    original = {"program": "First, Second", "music": "x" * 200, "animal": ["Cat", "Dog"], "sport": "-"}
    updates = list_field_updates(original)
    assert updates == {"program": ["First, Second"], "music": ["x" * 200], "sport": [], "art": []}
    migrated = {**original, **updates}
    assert list_field_updates(migrated) == {}
    assert normalize_fields(original) == normalize_fields(migrated)
    with pytest.raises(ValueError, match="non-string"):
        list_field_updates({"animal": [12]})


def test_migration_dry_run_apply_and_concurrent_change_reporting():
    class Cursor:
        def __init__(self, documents):
            self.documents = documents

        async def __aiter__(self):
            for document in self.documents:
                yield copy.deepcopy(document)

    async def run():
        fields = {"program": "Show", "music": "-", "animal": "Cat", "sport": None}
        catalog_documents = [{"_id": "a", **fields, "unrelated": "keep"}]

        async def apply_catalog(expected, update):
            catalog_documents[0].update(update["$set"])
            return SimpleNamespace(matched_count=1)

        catalog = SimpleNamespace(
            find=lambda _: Cursor(catalog_documents),
            update_one=AsyncMock(side_effect=apply_catalog),
        )
        contributions = SimpleNamespace(
            find=lambda _: Cursor([
                {"_id": "b", "fields": fields, "base_fields": fields, "revision": 7},
                {"_id": "c", "fields": fields, "base_fields": None},
                {"_id": "invalid", "fields": {"animal": 123}},
            ]),
            update_one=AsyncMock(side_effect=[
                SimpleNamespace(matched_count=1), SimpleNamespace(matched_count=0),
            ]),
        )
        database = {"annotation": catalog, "annotation_contribution": contributions}
        dry = await migrate_list_fields(database, "annotation")
        assert dry["collections"]["annotation"]["eligible"] == 1
        assert dry["collections"]["annotation_contribution"]["invalid"] == 1
        catalog.update_one.assert_not_awaited()
        contributions.update_one.assert_not_awaited()
        applied = await migrate_list_fields(database, "annotation", apply=True)
        assert applied["collections"]["annotation"]["updated"] == 1
        assert applied["collections"]["annotation_contribution"]["updated"] == 1
        assert applied["collections"]["annotation_contribution"]["conflicts"] == 1
        expected, update = catalog.update_one.call_args.args
        assert expected["art"] == {"$exists": False}
        assert "unrelated" not in update["$set"]
        expected, update = contributions.update_one.call_args_list[0].args
        assert expected["fields"] == expected["base_fields"] == fields
        assert update["$set"]["base_fields.program"] == ["Show"]
        assert "revision" not in update["$set"]
        rerun = await migrate_list_fields(database, "annotation")
        assert rerun["collections"]["annotation"]["eligible"] == 0
        assert catalog_documents[0]["unrelated"] == "keep"
        assert catalog.update_one.await_count == 1
    asyncio.run(run())


def test_migration_cli_requires_explicit_production_confirmation(monkeypatch):
    from app import annotation_admin
    from app.config import settings

    monkeypatch.setattr(settings, "app_env", "prod")
    monkeypatch.setattr(annotation_admin, "print_banner", lambda: None)
    execute = AsyncMock(return_value=0)
    monkeypatch.setattr(annotation_admin, "_migrate_list_fields", execute)
    monkeypatch.setattr("sys.argv", ["annotation_admin", "migrate-list-fields", "--apply"])
    with pytest.raises(SystemExit, match="without --confirm-prod"):
        annotation_admin.main()
    execute.assert_not_awaited()
    monkeypatch.setattr("sys.argv", ["annotation_admin", "migrate-list-fields"])
    assert annotation_admin.main() == 0
    execute.assert_awaited_with(False)
    monkeypatch.setattr("sys.argv", ["annotation_admin", "migrate-list-fields", "--apply", "--confirm-prod"])
    assert annotation_admin.main() == 0
    execute.assert_awaited_with(True)
