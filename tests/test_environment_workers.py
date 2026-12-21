import ast
import asyncio
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import cli_guard
from app.config import Settings, settings
from app.dev_snapshot import snapshot_guard
from app.tweet_deletion_checker import TweetDeletionChecker

NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)
OLD = int((NOW - timedelta(days=30)).timestamp())


def _next_in(update):
    return (update["$set"]["deletion_check"]["next_at"] - NOW).total_seconds()


def test_due_query_selects_unscheduled_and_overdue_string_ids():
    query = TweetDeletionChecker()._due_query(NOW)
    assert query == {
        "deletion_check.next_at": {"$not": {"$gt": NOW}},
        "id": {"$type": "string", "$ne": ""},
    }


def test_interval_depends_on_tweet_state(monkeypatch):
    checker = TweetDeletionChecker()
    active = {"status": "active"}
    cases = [
        ({"inserted_at": int(NOW.timestamp())}, True, settings.deletion_check_new_interval_seconds),
        ({"inserted_at": OLD}, True, settings.deletion_check_visible_interval_seconds),
        ({"inserted_at": OLD}, False, settings.deletion_check_hidden_interval_seconds),
    ]
    for doc, visible, interval in cases:
        update, transition = checker._plan_update(doc, active, NOW, visible)
        assert transition is None and "is_deleted" not in update["$set"]
        assert interval * 0.9 <= _next_in(update) <= interval * 1.1
    update, _ = checker._plan_update({"is_deleted": True}, {"status": "deleted"}, NOW, False)
    assert "is_deleted" not in update["$set"]
    interval = settings.deletion_check_deleted_interval_seconds
    assert interval * 0.9 <= _next_in(update) <= interval * 1.1


def test_deletion_needs_two_confirmations_and_revival_one():
    checker = TweetDeletionChecker()
    deleted = {"status": "deleted", "reason": "Tweet not found (404)"}
    update, transition = checker._plan_update({"inserted_at": OLD}, deleted, NOW, True)
    assert transition == "candidate" and "is_deleted" not in update["$set"]
    check = update["$set"]["deletion_check"]
    assert check["deleted_since_candidate"] == NOW

    # An error between the two answers keeps the candidate but never flips the flag.
    update, transition = checker._plan_update({"deletion_check": check}, {"status": "error"}, NOW, True)
    assert transition is None and "is_deleted" not in update["$set"]
    check = update["$set"]["deletion_check"]
    assert check["deleted_since_candidate"] == NOW and check["error_count"] == 1

    update, transition = checker._plan_update({"deletion_check": check}, deleted, NOW, True)
    assert transition == "deleted"
    assert update["$set"]["is_deleted"] is True
    assert update["$set"]["deletion_check"]["deleted_since_candidate"] is None

    update, transition = checker._plan_update({"is_deleted": True}, {"status": "active"}, NOW, True)
    assert transition == "revived" and update["$set"]["is_deleted"] is False
    assert update["$unset"] == {"deleted_at": "", "deletion_reason": ""}


def test_error_backoff_is_exponential_and_capped():
    checker = TweetDeletionChecker()
    doc = {}
    previous = 0
    for _ in range(20):
        update, _ = checker._plan_update(doc, {"status": "error"}, NOW, True)
        doc = {"deletion_check": update["$set"]["deletion_check"]}
        seconds = _next_in(update)
        assert seconds <= settings.deletion_check_error_max_seconds * 1.1
        previous = max(previous, seconds)
    assert doc["deletion_check"]["error_count"] == 20
    assert previous >= settings.deletion_check_error_max_seconds * 0.9


def _checker_with(result, monkeypatch):
    checker = TweetDeletionChecker()
    tweets = SimpleNamespace(update_one=AsyncMock())
    annotations = SimpleNamespace(find_one=AsyncMock(return_value={"_id": 1}))
    checker.db = {settings.mongo_tweet_collection: tweets, settings.mongo_annotation_collection: annotations}
    monkeypatch.setattr(checker, "_check_tweet", AsyncMock(return_value=result))
    return checker, tweets


def test_rate_limit_pauses_globally_without_writing(monkeypatch):
    async def run():
        checker, tweets = _checker_with({"status": "rate_limited", "retry_after": 120}, monkeypatch)
        assert await checker.process_tweet({"_id": 1, "id": "1"}) is None
        tweets.update_one.assert_not_called()
        assert 100 < checker.paused_until - time.monotonic() <= 120
        assert checker.stats["total_checked"] == 0
    asyncio.run(run())


def test_transient_outage_pauses_after_threshold(monkeypatch):
    async def run():
        checker, tweets = _checker_with({"status": "error", "error": "HTTP 503", "transient": True}, monkeypatch)
        for _ in range(4):
            await checker.process_tweet({"_id": 1, "id": "1"})
        assert checker.paused_until == 0
        await checker.process_tweet({"_id": 1, "id": "1"})
        assert checker.paused_until > time.monotonic()
        assert tweets.update_one.await_count == 5
    asyncio.run(run())


def test_active_check_writes_schedule_only(monkeypatch):
    async def run():
        checker, tweets = _checker_with({"status": "active"}, monkeypatch)
        await checker.process_tweet({"_id": 1, "id": "1", "is_deleted": False, "inserted_at": OLD})
        tweets.update_one.assert_awaited_once()
        update = tweets.update_one.call_args.args[1]
        assert set(update) == {"$set"} and set(update["$set"]) == {"deletion_check"}
    asyncio.run(run())


def test_lease_is_exclusive(monkeypatch):
    async def run():
        from pymongo.errors import DuplicateKeyError
        checker = TweetDeletionChecker()
        lease = SimpleNamespace(find_one_and_update=AsyncMock(side_effect=DuplicateKeyError("owned")))
        monkeypatch.setattr(checker, "_lease_collection", lambda: lease)
        assert not await checker._acquire_lease()
        lease.find_one_and_update = AsyncMock(return_value=None)
        assert not await checker._acquire_lease()
        lease.find_one_and_update = AsyncMock(return_value={"owner": checker.owner})
        assert await checker._acquire_lease()
    asyncio.run(run())


def test_deletion_checker_never_touches_qdrant():
    tree = ast.parse((ROOT / "app" / "tweet_deletion_checker.py").read_text(encoding="utf-8"))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            modules.add(node.module or "")
    assert not any("qdrant" in module for module in modules)


def _settings(**overrides):
    base = dict(
        _env_file=None, atlas_username="test", atlas_password="test",
        atlas_cluster_address="example.invalid",
    )
    return Settings(**(base | overrides))


def test_app_import_does_not_require_legacy_admin_secrets(tmp_path):
    env = {key: os.environ[key] for key in ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP") if key in os.environ}
    env.update({
        "PYTHONPATH": str(ROOT),
        "APP_ENV": "dev",
        "ATLAS_USERNAME": "test",
        "ATLAS_PASSWORD": "test",
        "ATLAS_CLUSTER_ADDRESS": "example.invalid",
        "QDRANT_SYNC_ENABLED": "false",
        "TWEET_DELETION_CHECKER_ENABLED": "false",
    })
    result = subprocess.run(
        [sys.executable, "-c", "import pytest_socket; pytest_socket.disable_socket(allow_unix_socket=True); import app.main"],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr


def test_dev_snapshot_refuses_anything_but_dev(monkeypatch):
    for key in ("APP_ENV", "ATLAS_DATABASE", "SNAPSHOT_SOURCE_MONGODB_URI", "QDRANT_SYNC_ENABLED"):
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(SystemExit):
        snapshot_guard(_settings(app_env="prod", snapshot_source_mongodb_uri="mongodb://ro"))
    with pytest.raises(SystemExit):
        snapshot_guard(_settings(app_env="dev"))
    assert snapshot_guard(_settings(app_env="dev", snapshot_source_mongodb_uri="mongodb://ro")) == "reaction"


def test_prod_cli_writes_need_confirmation(monkeypatch):
    monkeypatch.setattr(settings, "app_env", "prod")
    with pytest.raises(SystemExit):
        cli_guard.require_prod_confirmation(False, "rebuild")
    cli_guard.require_prod_confirmation(True, "rebuild")
    monkeypatch.setattr(settings, "app_env", "dev")
    cli_guard.require_prod_confirmation(False, "rebuild")
