import copy
import re
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from bson import ObjectId
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.testclient import TestClient
from pymongo.errors import AutoReconnect, DuplicateKeyError, PyMongoError

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import firebase_auth, main
from app.annotations import service as service_module
from app.annotations.fields import AnnotationFields, normalize_fields, parse_tweet_input, validate_tweet_id
from app.annotations.rate_limit import AccountRateLimiter, annotation_rate_limiter
from app.annotations.resolver import (
    ResolverNotConfigured, TweetResolutionError, XApiTweetResolver, extract_video_metadata,
)
from app.annotations.service import AnnotationContributionService, get_annotation_service
from app.config import settings
from app.firebase_auth import FirebaseUser, get_firebase_user
from app.routers import annotations as annotation_routes
from app.people_aliases import PeopleAliasService, get_people_alias_service

KNOWN = "1687900158422384641"
NEW = "1800000000000000001"


# --------------------------------------------------------------------------- fake MongoDB

def _matches(doc, flt):
    for key, cond in flt.items():
        if key == "$or":
            if not any(_matches(doc, branch) for branch in cond):
                return False
            continue
        value = doc.get(key)
        if isinstance(cond, dict) and any(k.startswith("$") for k in cond):
            for op, arg in cond.items():
                if op == "$in" and value not in arg:
                    return False
                if op == "$ne" and value == arg:
                    return False
                if op == "$regex" and not re.search(arg, value or "", re.IGNORECASE if cond.get("$options") == "i" else 0):
                    return False
        elif value != cond:
            return False
    return True


def _sorted(docs, sort):
    for key, direction in reversed(sort or []):
        docs = sorted(docs, key=lambda d: (d.get(key) is None, d.get(key)), reverse=direction < 0)
    return docs


class FakeCursor:
    def __init__(self, docs):
        self.docs = docs
        self._skip = 0
        self._limit = None

    def sort(self, sort):
        self.docs = _sorted(self.docs, sort)
        return self

    def skip(self, n):
        self._skip = n
        return self

    def limit(self, n):
        self._limit = n
        return self

    async def to_list(self, length=None):
        docs = self.docs[self._skip:]
        if self._limit is not None:
            docs = docs[:self._limit]
        return [copy.deepcopy(d) for d in docs]


class FakeCollection:
    def __init__(self, name):
        self.name = name
        self.docs = []
        self.unique = []
        self.aggregate_rows = []
        self.pipelines = []
        self.fail_insert = None

    def _check_unique(self, doc):
        for keys in self.unique:
            for other in self.docs:
                if all(other.get(k) == doc.get(k) for k in keys):
                    raise DuplicateKeyError("duplicate key")

    async def create_index(self, keys, unique=False, **_):
        if unique:
            self.unique.append([k for k, _ in keys] if isinstance(keys, list) else [keys])

    async def find_one(self, flt, projection=None, sort=None, session=None):
        docs = _sorted([d for d in self.docs if _matches(d, flt)], sort)
        return copy.deepcopy(docs[0]) if docs else None

    def find(self, flt, projection=None):
        return FakeCursor([d for d in self.docs if _matches(d, flt)])

    async def count_documents(self, flt):
        return sum(_matches(doc, flt) for doc in self.docs)

    async def insert_one(self, doc, session=None):
        if self.fail_insert:
            raise self.fail_insert
        doc.setdefault("_id", ObjectId())
        self._check_unique(doc)
        self.docs.append(copy.deepcopy(doc))

    @staticmethod
    def _apply(doc, update):
        for key, value in update.get("$set", {}).items():
            doc[key] = copy.deepcopy(value)
        for key in update.get("$unset", {}):
            doc.pop(key, None)
        for key, value in update.get("$inc", {}).items():
            doc[key] = doc.get(key, 0) + value

    async def find_one_and_update(self, flt, update, return_document=None, upsert=False, session=None):
        for doc in self.docs:
            if _matches(doc, flt):
                self._apply(doc, update)
                return copy.deepcopy(doc)
        if upsert:
            doc = {k: v for k, v in flt.items() if not isinstance(v, dict)}
            doc.update(copy.deepcopy(update.get("$setOnInsert", {})))
            self._apply(doc, update)
            doc.setdefault("_id", ObjectId())
            self.docs.append(doc)
        return None

    async def update_one(self, flt, update, upsert=False, session=None):
        await self.find_one_and_update(flt, update, upsert=upsert, session=session)

    async def find_one_and_delete(self, flt):
        for index, doc in enumerate(self.docs):
            if _matches(doc, flt):
                return copy.deepcopy(self.docs.pop(index))
        return None

    async def delete_one(self, flt):
        await self.find_one_and_delete(flt)

    def aggregate(self, pipeline, **_):
        self.pipelines.append(pipeline)
        return FakeCursor(list(self.aggregate_rows))


class FakeTransaction:
    def __init__(self, client):
        self.client = client

    async def __aenter__(self):
        self.snapshot = {name: copy.deepcopy(c.docs) for name, c in self.client.collections.items()}

    async def __aexit__(self, exc_type, exc, tb):
        if exc_type is not None:
            for name, docs in self.snapshot.items():
                self.client.collections[name].docs = docs
        return False


class FakeSession:
    def __init__(self, client):
        self.client = client

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def start_transaction(self, **_):
        return FakeTransaction(self.client)


class FakeDB:
    def __init__(self, client):
        self.client = client

    def __getitem__(self, name):
        return self.client.collections.setdefault(name, FakeCollection(name))


class FakeClient:
    def __init__(self):
        self.collections = {}

    def __getitem__(self, db_name):
        assert db_name == "reaction"
        return FakeDB(self)

    async def start_session(self):
        return FakeSession(self)


def _seed(client):
    db = client["reaction"]
    db["tweet"].docs.append({"_id": ObjectId(), "id": KNOWN, "download_link": "https://video.twimg.com/a.mp4"})
    db["annotation"].docs.append({
        "_id": ObjectId(), "tweet_id": KNOWN, "title": "Eski", "content": "icerik",
        "people": ["Arda Turan", "-"], "tags": ["spor"], "program": "-",
        "music": ["Sezen Aksu", "Tarkan"], "animal": "-", "sport": "Futbol",
    })


METADATA = {
    "id": NEW, "timestamp": 1700000000, "download_link": "https://video.twimg.com/new.mp4",
    "media_duration": 12.5, "views": 10, "sensitive": False,
}


@pytest.fixture
def env(monkeypatch):
    import asyncio
    client = FakeClient()
    _seed(client)
    service = AnnotationContributionService(client, "reaction", XApiTweetResolver(None), page_size=2)
    async def public_metadata(_self, tweet_id):
        return {**METADATA, "id": tweet_id}
    monkeypatch.setattr(service_module.PublicTweetResolver, "resolve", public_metadata)
    asyncio.run(service.ensure_indexes())
    app = FastAPI()
    app.include_router(annotation_routes.router)
    app.add_exception_handler(RequestValidationError, main.validation_error_handler)
    app.add_exception_handler(404, main.not_found_handler)

    async def fake_user(request: Request):
        header = request.headers.get("authorization", "")
        if not header.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="Sign-in required")
        uid, _, role = header[7:].partition(":")
        return FirebaseUser(uid=uid, is_admin=role == "admin")

    app.dependency_overrides[get_firebase_user] = fake_user
    app.dependency_overrides[get_annotation_service] = lambda: service
    aliases = PeopleAliasService(client["reaction"])
    asyncio.run(aliases.ensure_indexes())
    app.dependency_overrides[get_people_alias_service] = lambda: aliases
    annotation_rate_limiter.reset()
    yield TestClient(app), service, client
    annotation_rate_limiter.reset()


def auth(uid, admin=True):
    return {"Authorization": f"Bearer {uid}{':admin' if admin else ''}", "X-Annotation-Schema-Version": "2"}


def fields(**overrides):
    base = {"title": "Baslik", "content": "", "people": [], "tags": [],
            "program": "", "music": "", "animal": "", "sport": ""}
    base.update(overrides)
    return base


def col(client, name):
    return client["reaction"][name]


# --------------------------------------------------------------------------- parsing / normalization

@pytest.mark.parametrize("value", [
    KNOWN, f" {KNOWN} ", f"https://x.com/someone/status/{KNOWN}",
    f"https://twitter.com/some_one/status/{KNOWN}?s=20&t=abc", f"http://mobile.twitter.com/a/statuses/{KNOWN}/",
    f"x.com/i/status/{KNOWN}", f"https://x.com/i/web/status/{KNOWN}", f"https://www.x.com/u/status/{KNOWN}/video/1",
    f"https://x.com/u/status/{KNOWN}#frag", f"0{KNOWN}",
])
def test_parse_valid_inputs(value):
    assert parse_tweet_input(value) == KNOWN


@pytest.mark.parametrize("value", [
    "", "abc", "https://x.com.evil.com/u/status/1", "https://evil.com/x.com/u/status/1",
    "https://user:pw@x.com/u/status/1", "https://x.com:8443/u/status/1", "ftp://x.com/u/status/1",
    "javascript:alert(1)", "https://x.com/u/likes", "https://x.com/u/status/12a",
    "99999999999999999999", "https://t.co/abc", "https://x.com/u/status/1/../../admin",
    "http://127.0.0.1/status/1", "https://x.com/u/status/1/photo/9", "0", "x" * 600,
])
def test_parse_rejects_invalid_inputs(value):
    with pytest.raises(ValueError):
        parse_tweet_input(value)


def test_validate_tweet_id():
    assert validate_tweet_id("0042") == "42"
    with pytest.raises(ValueError):
        validate_tweet_id("12a")


def test_normalize_legacy_annotation():
    result = normalize_fields({
        "title": " T ", "description": "legacy", "people": "Ali", "tags": ["a", "A", "-", ""],
        "program": ["P1", "-", "P2"], "music": "-", "animal": None, "sport": ["Futbol"],
    })
    assert result == {"title": "T", "content": "legacy", "people": ["Ali"], "tags": ["a"],
                      "program": ["P1", "P2"], "music": [], "animal": [], "sport": ["Futbol"], "art": []}
    assert normalize_fields(None) is None


def test_fields_model_cleans_and_validates():
    model = AnnotationFields(**fields(title="  a  b ", people=[" X ", "x", "-"], program="-"))
    assert model.title == "a b" and model.people == ["X"] and model.program == []
    with pytest.raises(Exception):
        AnnotationFields(**fields(title="t" * 201))
    with pytest.raises(Exception):
        AnnotationFields(**fields(extra="no"))

# --------------------------------------------------------------------------- resolver

def _x_payload(media_type="video", variants=None, errors=None):
    if errors is not None:
        return {"errors": errors}
    return {
        "data": {"id": NEW, "created_at": "2023-11-14T22:13:20.000Z", "possibly_sensitive": False,
                 "attachments": {"media_keys": ["7_1"]}},
        "includes": {"media": [{
            "media_key": "7_1", "type": media_type, "duration_ms": 12500,
            "public_metrics": {"view_count": 10},
            "variants": variants if variants is not None else [
                {"content_type": "application/x-mpegURL", "url": "https://video.twimg.com/a.m3u8"},
                {"content_type": "video/mp4", "bit_rate": 256000, "url": "https://video.twimg.com/low.mp4"},
                {"content_type": "video/mp4", "bit_rate": 2176000, "url": "https://video.twimg.com/new.mp4"},
                {"content_type": "video/mp4", "bit_rate": 9999999, "url": "https://evil.example/x.mp4"},
            ],
        }]},
    }


def test_extract_video_metadata():
    assert extract_video_metadata(NEW, _x_payload()) == METADATA
    for payload, code in [
        (_x_payload(media_type="photo"), 422),
        (_x_payload(variants=[]), 422),
        (_x_payload(errors=[{"title": "Not Found Error"}]), 404),
        (_x_payload(errors=[{"title": "Authorization Error"}]), 404),
    ]:
        with pytest.raises(TweetResolutionError) as exc:
            extract_video_metadata(NEW, payload)
        assert exc.value.status_code == code


@pytest.mark.parametrize("status_code,expected", [(404, 404), (400, 404), (401, 503), (403, 503), (429, 503), (500, 503)])
def test_resolver_http_status_mapping(status_code, expected):
    import asyncio
    resolver = XApiTweetResolver("token")
    resolver._request = AsyncMock(return_value=(status_code, {}, None))
    with pytest.raises(TweetResolutionError) as exc:
        asyncio.run(resolver.resolve(NEW))
    assert exc.value.status_code == expected


def test_resolver_unconfigured_and_timeout():
    import asyncio
    with pytest.raises(ResolverNotConfigured) as exc:
        asyncio.run(XApiTweetResolver("  ").resolve(NEW))
    assert exc.value.status_code == 503 and "X_API_BEARER_TOKEN" in exc.value.detail
    resolver = XApiTweetResolver("token")
    resolver._request = AsyncMock(side_effect=asyncio.TimeoutError())
    with pytest.raises(TweetResolutionError) as exc:
        asyncio.run(resolver.resolve(NEW))
    assert exc.value.status_code == 503


def test_resolver_requests_only_official_api_by_id(monkeypatch):
    import asyncio
    from app.annotations import resolver as resolver_module
    calls = []

    class Response:
        status = 200
        headers = {}
        content_type = "application/json"

        async def json(self):
            return _x_payload()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

    class Session:
        def __init__(self, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        def get(self, url, **kwargs):
            calls.append((url, kwargs))
            return Response()

    monkeypatch.setattr(resolver_module.aiohttp, "ClientSession", Session)
    assert asyncio.run(XApiTweetResolver("tok").resolve(NEW)) == METADATA
    url, kwargs = calls[0]
    assert url == f"https://api.x.com/2/tweets/{NEW}"
    assert kwargs["allow_redirects"] is False and kwargs["headers"]["Authorization"] == "Bearer tok"


# --------------------------------------------------------------------------- firebase auth / limits

def test_firebase_unconfigured_fails_explicitly(monkeypatch):
    monkeypatch.setattr(firebase_auth, "_app", None)
    monkeypatch.setattr(settings, "firebase_project_id", None)
    with pytest.raises(HTTPException) as exc:
        firebase_auth.get_firebase_app()
    assert exc.value.status_code == 503 and "FIREBASE_PROJECT_ID" in exc.value.detail


def test_firebase_token_verification_mapping(monkeypatch):
    import asyncio
    from firebase_admin import auth as fb_auth
    monkeypatch.setattr(firebase_auth, "get_firebase_app", lambda: object())

    def verify(claims=None, error=None):
        def _verify(token, app, check_revoked):
            if error:
                raise error
            return claims
        monkeypatch.setattr(fb_auth, "verify_id_token", _verify)

    verify({"uid": "u1", "admin": True})
    assert asyncio.run(firebase_auth.verify_firebase_token("t")) == FirebaseUser("u1", True)
    verify({"uid": "u1", "admin": "true"})
    assert asyncio.run(firebase_auth.verify_firebase_token("t")).is_admin is False
    for error, code in [
        (fb_auth.ExpiredIdTokenError("expired", None), 401),
        (fb_auth.InvalidIdTokenError("bad"), 401),
        (ValueError("bad"), 401),
        (fb_auth.CertificateFetchError("down", None), 503),
    ]:
        verify(error=error)
        with pytest.raises(HTTPException) as exc:
            asyncio.run(firebase_auth.verify_firebase_token("t"))
        assert exc.value.status_code == code


def test_missing_bearer_is_401():
    import asyncio
    with pytest.raises(HTTPException) as exc:
        asyncio.run(get_firebase_user(None))
    assert exc.value.status_code == 401


def test_rate_limiter_window():
    now = [0.0]
    limiter = AccountRateLimiter(clock=lambda: now[0])
    limiter.check("save", "u", 2, 60)
    limiter.check("save", "u", 2, 60)
    limiter.check("save", "other", 2, 60)
    with pytest.raises(HTTPException) as exc:
        limiter.check("save", "u", 2, 60)
    assert exc.value.status_code == 429 and exc.value.headers["Retry-After"] == "60"
    now[0] = 60.0
    limiter.check("save", "u", 2, 60)

# --------------------------------------------------------------------------- API workflow

def test_me_and_auth_required(env):
    http, _, _ = env
    assert http.get("/api/annotations/me").status_code == 401
    assert http.get("/api/annotations/me", headers=auth("a", False)).json() == {"is_admin": False, "schema_version": 2}
    assert http.get("/api/annotations/me", headers=auth("adm", True)).json() == {"is_admin": True, "schema_version": 2}


def test_old_editor_is_blocked_before_read_save_or_publish(env):
    http, service, client = env
    before = copy.deepcopy(client.collections)
    service.submit = AsyncMock()
    for method, path, body in (
        ("GET", f"/api/annotations/editor/{KNOWN}", None),
        ("PUT", f"/api/annotations/drafts/{KNOWN}", {"fields": fields(), "revision": None}),
        ("POST", "/api/annotations/contributions/old/submit", {"revision": 1}),
    ):
        response = http.request(method, path, headers={"Authorization": "Bearer a:admin"},
                                **({"json": body} if body is not None else {}))
        assert response.status_code == 409 and "Refresh" in response.json()["detail"]
    service.submit.assert_not_awaited()
    assert {name: c.docs for name, c in client.collections.items()} == {name: c.docs for name, c in before.items()}


@pytest.mark.parametrize("method,path,body", [
    ("post", "/api/annotations/resolve", {"input": KNOWN}),
    ("get", f"/api/annotations/editor/{KNOWN}", None),
    ("get", "/api/annotations/vocabulary?field=tags", None),
    ("put", f"/api/annotations/drafts/{KNOWN}", {"fields": fields()}),
    ("post", "/api/annotations/contributions/example/submit", {"revision": 1}),
])
def test_annotation_editing_requires_admin(env, method, path, body):
    http, _, _ = env
    for headers, expected in [({}, 401), (auth("member", False), 403)]:
        response = http.request(method, path, headers=headers, **({"json": body} if body is not None else {}))
        assert response.status_code == expected
    assert http.get("/api/annotations/mine", headers=auth("member", False)).status_code == 200


def test_resolve_known_and_unknown_without_api_token(env):
    http, _, client = env
    r = http.post("/api/annotations/resolve", json={"input": f"https://x.com/u/status/{KNOWN}"}, headers=auth("a"))
    assert r.status_code == 200 and r.json() == {"tweet_id": KNOWN}
    r = http.post("/api/annotations/resolve", json={"input": NEW}, headers=auth("a"))
    assert r.status_code == 200 and r.json() == {"tweet_id": NEW}
    r = http.post("/api/annotations/resolve", json={"input": "https://evil.com/status/1"}, headers=auth("a"))
    assert r.status_code == 400 and isinstance(r.json()["detail"], str)
    assert len(col(client, "annotation_tweet_candidate").docs) == 1


def test_resolve_unknown_stores_candidate_only(env):
    http, service, client = env
    service.resolver = XApiTweetResolver("tok")
    service.resolver.resolve = AsyncMock(side_effect=AssertionError("Embed flow must not call X API"))
    assert http.post("/api/annotations/resolve", json={"input": NEW}, headers=auth("a")).json() == {"tweet_id": NEW}
    assert col(client, "annotation_tweet_candidate").docs[0]["tweet"] == {"id": NEW, "embed_only": True}
    assert all(d["id"] != NEW for d in col(client, "tweet").docs)
    http.post("/api/annotations/resolve", json={"input": NEW}, headers=auth("a"))
    service.resolver.resolve.assert_not_awaited()
    r = http.post("/api/annotations/resolve", json={"input": "1800000000000000002"}, headers=auth("a"))
    assert r.status_code == 200 and r.json() == {"tweet_id": "1800000000000000002"}
    service.resolver.resolve.assert_not_awaited()


def test_embed_only_tweet_can_be_edited_and_published_without_x_api(env):
    http, service, client = env
    service.resolver.resolve = AsyncMock(side_effect=AssertionError("No API requests allowed"))
    response = http.post("/api/annotations/resolve", json={"input": f"https://x.com/u/status/{NEW}"}, headers=auth("a"))
    assert response.status_code == 200
    assert http.get(f"/api/annotations/editor/{NEW}", headers=auth("a")).status_code == 200
    draft = http.put(f"/api/annotations/drafts/{NEW}", json={"fields": fields(title="Embed video"), "revision": None}, headers=auth("a")).json()
    assert not any(doc["id"] == NEW for doc in col(client, "tweet").docs)
    response = http.post(f"/api/annotations/contributions/{draft['id']}/submit", json={"revision": draft["revision"]}, headers=auth("a"))
    assert response.status_code == 200 and response.json()["status"] == "approved"
    tweet = next(doc for doc in col(client, "tweet").docs if doc["id"] == NEW)
    assert tweet.get("embed_only") is not True and tweet["is_deleted"] is False
    for field in ("download_link", "timestamp", "media_duration", "views", "sensitive"):
        assert tweet[field] == METADATA[field]
    assert next(doc for doc in col(client, "annotation").docs if doc["tweet_id"] == NEW)["title"] == "Embed video"
    service.resolver.resolve.assert_not_awaited()


def test_resolve_rate_limited_per_account(env, monkeypatch):
    http, _, _ = env
    monkeypatch.setattr(settings, "annotation_rate_limit_resolve", 2)
    for _ in range(2):
        assert http.post("/api/annotations/resolve", json={"input": KNOWN}, headers=auth("a")).status_code == 200
    r = http.post("/api/annotations/resolve", json={"input": KNOWN}, headers=auth("a"))
    assert r.status_code == 429 and "retry" in r.json()["detail"]
    assert http.post("/api/annotations/resolve", json={"input": KNOWN}, headers=auth("b")).status_code == 200


def test_editor_shapes(env):
    http, _, _ = env
    r = http.get(f"/api/annotations/editor/{NEW}", headers=auth("a"))
    assert r.status_code == 404 and "resolve" in r.json()["detail"]
    r = http.get(f"/api/annotations/editor/{KNOWN}", headers=auth("a")).json()
    assert r == {"tweet_id": KNOWN, "contribution": None, "is_trending": False, "published": {
        "title": "Eski", "content": "icerik", "people": ["Arda Turan"], "tags": ["spor"],
        "program": [], "music": ["Sezen Aksu", "Tarkan"], "animal": [], "sport": ["Futbol"], "art": []}}
    assert http.get("/api/annotations/editor/12a", headers=auth("a")).status_code == 400


def test_trending_toggle_requires_admin_and_reflects_in_editor(env):
    http, _, client = env
    assert http.put(f"/api/annotations/trending/{NEW}", json={"trending": True}, headers=auth("a")).status_code == 404
    assert http.put(f"/api/annotations/trending/{KNOWN}", json={"trending": True},
                    headers=auth("member", False)).status_code == 403
    marked = http.put(f"/api/annotations/trending/{KNOWN}", json={"trending": True}, headers=auth("a"))
    assert marked.status_code == 200 and marked.json() == {"tweet_id": KNOWN, "trending": True}
    editor = http.get(f"/api/annotations/editor/{KNOWN}", headers=auth("a")).json()
    assert editor["is_trending"] is True
    assert col(client, "video_trending").docs[0]["tweet_id"] == KNOWN
    marked_at = col(client, "video_trending").docs[0]["marked_at"]
    assert http.put(f"/api/annotations/trending/{KNOWN}", json={"trending": True}, headers=auth("a")).status_code == 200
    assert len(col(client, "video_trending").docs) == 1
    assert col(client, "video_trending").docs[0]["marked_at"] == marked_at

    unmarked = http.put(f"/api/annotations/trending/{KNOWN}", json={"trending": False}, headers=auth("a"))
    assert unmarked.status_code == 200 and unmarked.json() == {"tweet_id": KNOWN, "trending": False}
    editor = http.get(f"/api/annotations/editor/{KNOWN}", headers=auth("a")).json()
    assert editor["is_trending"] is False
    assert col(client, "video_trending").docs == []


def test_multivalue_draft_publishes_and_art_enters_vocabulary(env):
    http, _, client = env
    values = fields(program=["Show 1", "Show 2"], music=["Song 1", "Song 2"],
                    animal=["Cat", "Dog"], sport=["Football", "Tennis"], art=["Painting", "Dance"])
    draft = http.put(f"/api/annotations/drafts/{KNOWN}",
                     json={"fields": values, "revision": None}, headers=auth("a")).json()
    response = http.post(f"/api/annotations/contributions/{draft['id']}/submit",
                         json={"revision": draft["revision"]}, headers=auth("a"))
    assert response.status_code == 200
    published = http.get(f"/api/annotations/editor/{KNOWN}", headers=auth("a")).json()["published"]
    for name in ("program", "music", "animal", "sport", "art"):
        assert published[name] == values[name]
    col(client, "annotation").aggregate_rows = [{"_id": "Painting"}]
    vocabulary = http.get("/api/annotations/vocabulary?field=art&q=Paint", headers=auth("a"))
    assert vocabulary.status_code == 200 and vocabulary.json()["values"] == ["Painting"]


def test_alias_management_requires_admin_and_preserves_revision_conflicts(env):
    http, _, client = env
    body = {"canonical_name": "Seyfi Dursunoglu", "aliases": ["Huysuz Virjin"]}
    assert http.post("/api/annotations/aliases", json=body, headers=auth("member", False)).status_code == 403
    created = http.post("/api/annotations/aliases", json=body, headers=auth("a"))
    assert created.status_code == 200
    item = created.json()
    assert http.get("/api/annotations/aliases", headers=auth("a")).json()["items"] == [item]
    updated = http.put(f"/api/annotations/aliases/{item['id']}",
                       json={**body, "aliases": ["Huysuz Virjin", "Stage name"], "revision": 1}, headers=auth("a"))
    assert updated.status_code == 200 and updated.json()["revision"] == 2
    stale = http.put(f"/api/annotations/aliases/{item['id']}", json={**body, "revision": 1}, headers=auth("a"))
    assert stale.status_code == 409
    assert col(client, "people_alias").docs[0]["aliases"] == ["Huysuz Virjin", "Stage name"]
    assert http.post(f"/api/annotations/aliases/{item['id']}/delete",
                     json={"revision": 1}, headers=auth("a")).status_code == 409
    assert http.post(f"/api/annotations/aliases/{item['id']}/delete",
                     json={"revision": 2}, headers=auth("a")).json() == {"deleted": True}
    assert http.get("/api/annotations/aliases", headers=auth("a")).json()["items"] == []


def test_alias_overlap_and_database_errors_are_explicit(env):
    http, _, client = env
    col(client, "people_alias").fail_insert = DuplicateKeyError("overlapping alias")
    response = http.post("/api/annotations/aliases",
                         json={"canonical_name": "Real name", "aliases": ["Stage name"]}, headers=auth("a"))
    assert response.status_code == 409 and "another mapping" in response.json()["detail"]
    col(client, "people_alias").fail_insert = AutoReconnect("down")
    response = http.post("/api/annotations/aliases",
                         json={"canonical_name": "Real name", "aliases": ["Stage name"]}, headers=auth("a"))
    assert response.status_code == 503


def test_draft_revision_and_ownership(env):
    http, _, _ = env
    r = http.put(f"/api/annotations/drafts/{KNOWN}", json={"fields": fields(title=""), "revision": None}, headers=auth("a"))
    assert r.status_code == 200
    draft = r.json()
    assert draft["status"] == "draft" and draft["revision"] == 1 and draft["author_uid"] == "a"
    assert draft["base_fields"]["title"] == "Eski" and "submitted_at" not in draft and "reason" not in draft
    assert draft["created_at"].endswith("Z")
    r = http.put(f"/api/annotations/drafts/{KNOWN}", json={"fields": fields(), "revision": None}, headers=auth("a"))
    assert r.status_code == 409
    r = http.put(f"/api/annotations/drafts/{KNOWN}", json={"fields": fields(title="Yeni"), "revision": 1}, headers=auth("a"))
    assert r.json()["revision"] == 2 and r.json()["fields"]["title"] == "Yeni"
    stale = http.put(f"/api/annotations/drafts/{KNOWN}", json={"fields": fields(), "revision": 1}, headers=auth("a"))
    assert stale.status_code == 409 and "revision 2" in stale.json()["detail"]
    assert http.get(f"/api/annotations/editor/{KNOWN}", headers=auth("b")).json()["contribution"] is None
    cid = draft["id"]
    assert http.post(f"/api/annotations/contributions/{cid}/submit", json={"revision": 2}, headers=auth("b")).status_code == 404
    r = http.post("/api/annotations/contributions/nope/submit", json={"revision": 2}, headers=auth("a"))
    assert r.status_code == 404 and r.json() == {"detail": "Contribution not found"}
    mine = http.get("/api/annotations/mine", headers=auth("a")).json()
    assert [c["id"] for c in mine["items"]] == [cid] and mine["has_more"] is False
    assert http.get("/api/annotations/mine", headers=auth("b")).json() == {"items": [], "has_more": False}


def test_validation_errors_are_strings(env):
    http, _, _ = env
    r = http.put(f"/api/annotations/drafts/{KNOWN}", json={"fields": fields(bogus=1), "revision": None}, headers=auth("a"))
    assert r.status_code == 422 and isinstance(r.json()["detail"], str)
    r = http.put(f"/api/annotations/drafts/{KNOWN}", json={"fields": fields(people="x"), "revision": None}, headers=auth("a"))
    assert r.status_code == 422 and r.json()["detail"].startswith("fields.people")
    r = http.get("/api/annotations/vocabulary?field=bad", headers=auth("a"))
    assert r.status_code == 422 and isinstance(r.json()["detail"], str)


def test_publish_validates_and_updates_catalog_without_review(env):
    http, _, _ = env
    draft = http.put(f"/api/annotations/drafts/{KNOWN}", json={"fields": fields(title=""), "revision": None}, headers=auth("a")).json()
    cid = draft["id"]
    r = http.post(f"/api/annotations/contributions/{cid}/submit", json={"revision": 1}, headers=auth("a"))
    assert r.status_code == 422 and "Title" in r.json()["detail"]
    published = http.get(f"/api/annotations/editor/{KNOWN}", headers=auth("a")).json()["published"]
    http.put(f"/api/annotations/drafts/{KNOWN}", json={"fields": published, "revision": 1}, headers=auth("a"))
    r = http.post(f"/api/annotations/contributions/{cid}/submit", json={"revision": 2}, headers=auth("a"))
    assert r.status_code == 422 and "No changes" in r.json()["detail"]
    http.put(f"/api/annotations/drafts/{KNOWN}", json={"fields": fields(title="Yeni"), "revision": 2}, headers=auth("a"))
    assert http.post(f"/api/annotations/contributions/{cid}/submit", json={"revision": 1}, headers=auth("a")).status_code == 409
    r = http.post(f"/api/annotations/contributions/{cid}/submit", json={"revision": 3}, headers=auth("a"))
    assert r.status_code == 200 and r.json()["status"] == "approved" and r.json()["revision"] == 4
    assert "submitted_at" in r.json()
    assert http.get(f"/api/annotations/editor/{KNOWN}", headers=auth("a")).json()["published"]["title"] == "Yeni"
    assert http.get("/api/annotations/review", headers=auth("a")).json()["items"] == []
    again = http.post(f"/api/annotations/contributions/{cid}/submit", json={"revision": 3}, headers=auth("a"))
    assert again.status_code == 200 and again.json() == r.json()
    assert http.post(f"/api/annotations/contributions/{cid}/submit", json={"revision": 3}, headers=auth("b")).status_code == 404
    r = http.put(f"/api/annotations/drafts/{KNOWN}", json={"fields": fields(), "revision": 4}, headers=auth("a"))
    assert r.status_code == 200 and r.json()["base_fields"]["title"] == "Yeni"
    assert http.post(f"/api/annotations/contributions/{cid}/submit", json={"revision": 4}, headers=auth("a")).status_code == 409
    assert http.post(f"/api/annotations/contributions/{cid}/submit", json={"revision": 5}, headers=auth("a")).status_code == 200


def test_direct_publish_imports_matching_tweet_and_annotation_idempotently(env):
    http, service, client = env
    col(client, "annotation_tweet_candidate").docs.append({"_id": NEW, "tweet": dict(METADATA)})
    draft = http.put(f"/api/annotations/drafts/{NEW}", json={"fields": fields(title="Direct"), "revision": None}, headers=auth("a")).json()
    assert not any(doc["id"] == NEW for doc in col(client, "tweet").docs)
    service._vocabulary_cache[("tags", "")] = (0, ["old"])
    url = f"/api/annotations/contributions/{draft['id']}/submit"
    first = http.post(url, json={"revision": draft["revision"]}, headers=auth("a"))
    assert first.status_code == 200 and first.json()["status"] == "approved"
    assert not service._vocabulary_cache
    second = http.post(url, json={"revision": draft["revision"]}, headers=auth("a"))
    assert second.json() == first.json()
    tweets = [doc for doc in col(client, "tweet").docs if doc["id"] == NEW]
    annotations = [doc for doc in col(client, "annotation").docs if doc["tweet_id"] == NEW]
    assert len(tweets) == len(annotations) == 1
    assert tweets[0]["download_link"] == METADATA["download_link"] and not tweets[0]["is_deleted"]
    assert annotations[0]["title"] == "Direct"
    assert col(client, "annotation_contribution").docs[0]["publication_mode"] == "direct"


def test_direct_publish_failure_rolls_back_without_publishing_partial_catalog(env):
    http, _, client = env
    col(client, "annotation_tweet_candidate").docs.append({"_id": NEW, "tweet": dict(METADATA)})
    draft = http.put(f"/api/annotations/drafts/{NEW}", json={"fields": fields(), "revision": None}, headers=auth("a")).json()
    col(client, "tweet").fail_insert = AutoReconnect("unavailable")
    response = http.post(f"/api/annotations/contributions/{draft['id']}/submit", json={"revision": draft["revision"]}, headers=auth("a"))
    assert response.status_code == 503
    assert not any(doc["tweet_id"] == NEW for doc in col(client, "annotation").docs)
    assert col(client, "annotation_contribution").docs[0]["status"] == "draft"
    assert col(client, "annotation_publication").docs == []


def test_direct_publish_retries_transient_transaction_errors(env):
    http, service, _ = env
    draft = http.put(f"/api/annotations/drafts/{KNOWN}", json={"fields": fields(), "revision": None}, headers=auth("a")).json()
    original = service._approve_in_transaction
    calls = []

    async def flaky(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise PyMongoError("write conflict", error_labels=["TransientTransactionError"])
        return await original(*args, **kwargs)

    service._approve_in_transaction = flaky
    response = http.post(f"/api/annotations/contributions/{draft['id']}/submit", json={"revision": draft["revision"]}, headers=auth("a"))
    assert response.status_code == 200 and len(calls) == 2


def test_direct_publish_conflict_requires_explicit_rebase(env):
    http, _, client = env
    drafts = {}
    for uid in ("a", "b"):
        drafts[uid] = http.put(f"/api/annotations/drafts/{KNOWN}", json={"fields": fields(title=uid), "revision": None}, headers=auth(uid)).json()
    def publish(uid, draft):
        return http.post(f"/api/annotations/contributions/{draft['id']}/submit", json={"revision": draft["revision"]}, headers=auth(uid))
    assert publish("a", drafts["a"]).status_code == 200
    assert publish("b", drafts["b"]).status_code == 409
    assert col(client, "annotation").docs[0]["title"] == "a"
    rebased = http.put(f"/api/annotations/drafts/{KNOWN}", json={"fields": fields(title="discarded"), "revision": drafts["b"]["revision"], "rebase": True}, headers=auth("b"))
    assert rebased.status_code == 200
    assert rebased.json()["fields"]["title"] == rebased.json()["base_fields"]["title"] == "a"
    updated = http.put(f"/api/annotations/drafts/{KNOWN}", json={"fields": fields(title="b2"), "revision": rebased.json()["revision"]}, headers=auth("b")).json()
    assert publish("b", updated).status_code == 200
    assert col(client, "annotation").docs[0]["title"] == "b2"


def test_public_metadata_outage_preserves_draft_and_catalog(env, monkeypatch):
    http, _, client = env
    http.post("/api/annotations/resolve", json={"input": NEW}, headers=auth("a"))
    draft = http.put(f"/api/annotations/drafts/{NEW}", json={"fields": fields(), "revision": None}, headers=auth("a")).json()
    monkeypatch.setattr(service_module.PublicTweetResolver, "resolve",
                        AsyncMock(side_effect=TweetResolutionError(503, "Both providers unavailable")))
    response = http.post(f"/api/annotations/contributions/{draft['id']}/submit",
                         json={"revision": draft["revision"]}, headers=auth("a"))
    assert response.status_code == 503
    assert not any(doc["id"] == NEW for doc in col(client, "tweet").docs)
    assert not any(doc["tweet_id"] == NEW for doc in col(client, "annotation").docs)
    assert col(client, "annotation_contribution").docs[0]["status"] == "draft"


def test_existing_embed_only_tweet_is_enriched_without_losing_state(env):
    http, _, client = env
    tweet = col(client, "tweet").docs[0]
    tweet.update(embed_only=True, download_link=None, media_duration=None, timestamp=None,
                 is_deleted=True, inserted_at=123)
    draft = http.put(f"/api/annotations/drafts/{KNOWN}", json={"fields": fields(), "revision": None}, headers=auth("a")).json()
    response = http.post(f"/api/annotations/contributions/{draft['id']}/submit",
                         json={"revision": draft["revision"]}, headers=auth("a"))
    assert response.status_code == 200
    tweet = col(client, "tweet").docs[0]
    assert "embed_only" not in tweet
    assert tweet["download_link"] == METADATA["download_link"]
    assert tweet["media_duration"] == METADATA["media_duration"]
    assert tweet["is_deleted"] is True and tweet["inserted_at"] == 123


def test_complete_existing_tweet_does_not_request_metadata(env, monkeypatch):
    http, _, client = env
    col(client, "tweet").docs[0].update(media_duration=10, timestamp=1700000000)
    resolver = AsyncMock(side_effect=AssertionError("Must reuse complete catalog metadata"))
    monkeypatch.setattr(service_module.PublicTweetResolver, "resolve", resolver)
    draft = http.put(f"/api/annotations/drafts/{KNOWN}", json={"fields": fields(), "revision": None}, headers=auth("a")).json()
    response = http.post(f"/api/annotations/contributions/{draft['id']}/submit",
                         json={"revision": draft["revision"]}, headers=auth("a"))
    assert response.status_code == 200
    resolver.assert_not_awaited()


def test_direct_publish_retrieves_missing_metadata(env):
    http, _, client = env
    col(client, "annotation_tweet_candidate").docs.append({"_id": NEW, "tweet": dict(METADATA)})
    draft = http.put(f"/api/annotations/drafts/{NEW}", json={"fields": fields(), "revision": None}, headers=auth("a")).json()
    col(client, "annotation_tweet_candidate").docs.clear()
    col(client, "annotation_contribution").docs[0]["tweet_metadata"] = None
    response = http.post(f"/api/annotations/contributions/{draft['id']}/submit", json={"revision": draft["revision"]}, headers=auth("a"))
    assert response.status_code == 200
    assert any(doc["tweet_id"] == NEW for doc in col(client, "annotation").docs)


def test_legacy_pending_record_can_be_published_without_review(env):
    http, _, _ = env
    pending = _legacy_pending(http, "a", KNOWN, "Legacy")
    response = http.post(f"/api/annotations/contributions/{pending['id']}/submit", json={"revision": pending["revision"]}, headers=auth("a"))
    assert response.status_code == 200 and response.json()["status"] == "approved"
    assert http.get(f"/api/annotations/editor/{KNOWN}", headers=auth("a")).json()["published"]["title"] == "Legacy"


def _legacy_pending(http, uid, tweet_id, title, revision=None):
    """Seed pre-direct-publication records to exercise backwards compatibility."""
    c = http.put(f"/api/annotations/drafts/{tweet_id}", json={"fields": fields(title=title), "revision": revision}, headers=auth(uid)).json()
    service = http.app.dependency_overrides[get_annotation_service]()
    doc = next(doc for doc in service.contributions.docs if str(doc["_id"]) == c["id"])
    doc.update(status="pending", revision=c["revision"] + 1, submitted_at=service_module.utcnow())
    return service_module.serialize_contribution(doc)


def test_review_requires_admin_and_lists_pending_only(env):
    http, _, client = env
    pending = _legacy_pending(http, "a", KNOWN, "Yeni")
    http.put(f"/api/annotations/drafts/{KNOWN}", json={"fields": fields(), "revision": None}, headers=auth("b"))
    assert http.get("/api/annotations/review", headers=auth("a", False)).status_code == 403
    assert http.get(f"/api/annotations/review/{pending['id']}", headers=auth("a", False)).status_code == 403
    assert http.post(f"/api/annotations/contributions/{pending['id']}/review",
                     json={"decision": "approve", "revision": pending["revision"]}, headers=auth("a", False)).status_code == 403
    queue = http.get("/api/annotations/review", headers=auth("adm", True)).json()
    assert [c["id"] for c in queue["items"]] == [pending["id"]] and queue["has_more"] is False
    assert http.get(f"/api/annotations/review/{pending['id']}", headers=auth("adm", True)).json()["id"] == pending["id"]
    assert col(client, "annotation").docs[0]["title"] == "Eski" and len(col(client, "annotation").docs) == 1

def _approve(http, contribution, admin="adm", **extra):
    body = {"decision": "approve", "revision": contribution["revision"], **extra}
    return http.post(f"/api/annotations/contributions/{contribution['id']}/review", json=body, headers=auth(admin, True))


def test_approve_new_tweet_publishes_atomically_and_idempotently(env):
    http, _, client = env
    col(client, "annotation_tweet_candidate").docs.append({"_id": NEW, "tweet": dict(METADATA)})
    pending = _legacy_pending(http, "a", NEW, "Yeni video")
    assert all(d["id"] != NEW for d in col(client, "tweet").docs)
    r = _approve(http, pending, reason=" guzel ")
    assert r.status_code == 200
    approved = r.json()
    assert approved["status"] == "approved" and approved["revision"] == pending["revision"] + 1
    assert approved["reason"] == "guzel" and "reviewed_at" in approved
    tweet = next(d for d in col(client, "tweet").docs if d["id"] == NEW)
    assert tweet["download_link"] == METADATA["download_link"] and tweet["is_deleted"] is False
    assert tweet["source"] == "annotation_contribution"
    assert next(d for d in col(client, "annotation").docs if d["tweet_id"] == NEW)["title"] == "Yeni video"
    again = _approve(http, pending, reason=" guzel ")
    assert again.status_code == 200 and again.json()["revision"] == approved["revision"]
    assert _approve(http, pending, admin="adm2").status_code == 409
    assert len([d for d in col(client, "annotation").docs if d["tweet_id"] == NEW]) == 1
    assert len([d for d in col(client, "tweet").docs if d["id"] == NEW]) == 1
    editor = http.get(f"/api/annotations/editor/{NEW}", headers=auth("a")).json()
    assert editor["published"]["title"] == "Yeni video"
    r = http.put(f"/api/annotations/drafts/{NEW}", json={"fields": editor["published"], "revision": approved["revision"]}, headers=auth("a"))
    assert r.status_code == 200
    draft = r.json()
    assert draft["status"] == "draft" and draft["revision"] == approved["revision"] + 1
    assert draft["base_fields"]["title"] == "Yeni video" and "reason" not in draft and "reviewed_at" not in draft


def test_approval_failure_rolls_back(env):
    http, _, client = env
    col(client, "annotation_tweet_candidate").docs.append({"_id": NEW, "tweet": dict(METADATA)})
    pending = _legacy_pending(http, "a", NEW, "Yeni")
    col(client, "tweet").fail_insert = AutoReconnect("primary stepped down")
    r = _approve(http, pending)
    assert r.status_code == 503 and isinstance(r.json()["detail"], str)
    assert all(d["tweet_id"] != NEW for d in col(client, "annotation").docs)
    assert col(client, "annotation_contribution").docs[0]["status"] == "pending"


def test_transient_transaction_error_is_retried(env):
    http, service, _ = env
    pending = _legacy_pending(http, "a", KNOWN, "Yeni")
    original = service._approve_in_transaction
    calls = []

    async def flaky(*args):
        calls.append(1)
        if len(calls) == 1:
            raise PyMongoError("write conflict", error_labels=["TransientTransactionError"])
        return await original(*args)

    service._approve_in_transaction = flaky
    assert _approve(http, pending).status_code == 200 and len(calls) == 2


def test_new_tweet_without_metadata_cannot_be_drafted_or_published(env):
    http, _, client = env
    r = http.put(f"/api/annotations/drafts/{NEW}", json={"fields": fields(), "revision": None}, headers=auth("a"))
    assert r.status_code == 404
    col(client, "annotation_tweet_candidate").docs.append({"_id": NEW, "tweet": dict(METADATA)})
    pending = _legacy_pending(http, "a", NEW, "Yeni")
    col(client, "annotation_contribution").docs[0]["tweet_metadata"] = None
    col(client, "annotation_tweet_candidate").docs.clear()
    assert http.get(f"/api/annotations/editor/{NEW}", headers=auth("a")).json()["contribution"]["id"] == pending["id"]
    r = _approve(http, pending)
    assert r.status_code == 409 and "resolve" in r.json()["detail"]
    assert all(d["tweet_id"] != NEW for d in col(client, "annotation").docs)


def test_published_base_conflict_then_reject_and_rebase(env):
    http, _, client = env
    first = _legacy_pending(http, "a", KNOWN, "A versiyonu")
    second = _legacy_pending(http, "b", KNOWN, "B versiyonu")
    admin = auth("adm", True)
    assert _approve(http, first).status_code == 200
    r = _approve(http, second)
    assert r.status_code == 409 and "published annotation changed" in r.json()["detail"]
    assert col(client, "annotation").docs[0]["title"] == "A versiyonu"
    r = http.post(f"/api/annotations/contributions/{second['id']}/review",
                  json={"decision": "reject", "revision": second["revision"], "reason": "Guncel surume gore duzenleyin"},
                  headers=admin)
    rejected = r.json()
    assert rejected["status"] == "rejected" and rejected["reason"].startswith("Guncel")
    r = http.put(f"/api/annotations/drafts/{KNOWN}", json={"fields": fields(title="B2"), "revision": rejected["revision"]}, headers=auth("b"))
    rebased = r.json()
    assert rebased["status"] == "draft" and rebased["base_fields"]["title"] == "A versiyonu" and "reason" not in rebased
    resubmitted = _legacy_pending(http, "b", KNOWN, "B2", revision=rebased["revision"])
    r = _approve(http, resubmitted, fields=fields(title="Admin duzeltmesi", tags=["spor"]))
    assert r.status_code == 200 and r.json()["fields"]["title"] == "Admin duzeltmesi"
    published = col(client, "annotation").docs[0]
    assert published["title"] == "Admin duzeltmesi" and published["tags"] == ["spor"]
    assert len(col(client, "annotation").docs) == 1


def test_legacy_duplicate_annotations_use_earliest_as_canonical(env):
    http, _, client = env
    later = dict(col(client, "annotation").docs[0], _id=ObjectId(), title="Kopya")
    col(client, "annotation").docs.append(later)
    assert http.get(f"/api/annotations/editor/{KNOWN}", headers=auth("a")).json()["published"]["title"] == "Eski"
    assert _approve(http, _legacy_pending(http, "a", KNOWN, "Yeni")).status_code == 200
    assert [d["title"] for d in col(client, "annotation").docs] == ["Yeni", "Kopya"]


def test_review_stale_revision_and_missing(env):
    http, _, _ = env
    pending = _legacy_pending(http, "a", KNOWN, "Yeni")
    admin = auth("adm", True)
    r = http.post(f"/api/annotations/contributions/{pending['id']}/review",
                  json={"decision": "reject", "revision": pending["revision"] - 1, "reason": "Needs revision"}, headers=admin)
    assert r.status_code == 409
    r = http.post(f"/api/annotations/contributions/{ObjectId()}/review", json={"decision": "reject", "revision": 1, "reason": "Needs revision"}, headers=admin)
    assert r.status_code == 404 and r.json()["detail"] == "Contribution not found"
    assert _approve(http, pending, fields=fields(title="")).status_code == 422
    assert http.post(f"/api/annotations/contributions/{pending['id']}/review",
                     json={"decision": "maybe", "revision": 1}, headers=admin).status_code == 422


def test_pagination(env):
    http, _, client = env
    for tweet in ("1", "2", "3"):
        col(client, "tweet").docs.append({"_id": ObjectId(), "id": tweet})
        _legacy_pending(http, "a", tweet, f"T{tweet}")
    first = http.get("/api/annotations/review?page=1", headers=auth("adm", True)).json()
    second = http.get("/api/annotations/review?page=2", headers=auth("adm", True)).json()
    assert first["has_more"] is True and second["has_more"] is False
    assert len(first["items"]) == 2 and len(second["items"]) == 1
    assert http.get("/api/annotations/mine?page=0", headers=auth("a")).status_code == 422


@pytest.mark.parametrize("reason", [None, "", "   "])
def test_rejection_requires_reason_and_keeps_submission_pending(env, reason):
    http, _, _ = env
    pending = _legacy_pending(http, "a", KNOWN, "New title")
    response = http.post(
        f"/api/annotations/contributions/{pending['id']}/review",
        json={"decision": "reject", "revision": pending["revision"], "reason": reason},
        headers=auth("adm", True),
    )
    assert response.status_code == 422
    assert "reason" in response.json()["detail"]
    stored = http.get(f"/api/annotations/editor/{KNOWN}", headers=auth("a")).json()["contribution"]
    assert stored["status"] == "pending" and stored["revision"] == pending["revision"]


def test_vocabulary_uses_published_values(env):
    http, _, client = env
    col(client, "annotation").aggregate_rows = [{"_id": "Arda Turan"}, {"_id": "arda turan"}, {"_id": "-"}, {"_id": "Arda Guler"}]
    r = http.get("/api/annotations/vocabulary", params={"field": "people", "q": "ar.da"}, headers=auth("a"))
    assert r.json() == {"values": ["Arda Turan", "Arda Guler"]}
    pipeline = col(client, "annotation").pipelines[-1]
    assert pipeline[0] == {"$match": {"people": {"$regex": r"ar\.da", "$options": "i"}}}
    assert col(client, "annotation_contribution").pipelines == []


def test_catalog_requires_admin(env):
    http, _, _ = env
    assert http.get("/api/annotations/catalog").status_code == 401
    assert http.get("/api/annotations/catalog", headers=auth("member", False)).status_code == 403
    for query in ("page=0", "page=10001", "page=abc", "q=" + "a" * 201):
        assert http.get(f"/api/annotations/catalog?{query}", headers=auth("a")).status_code == 422


def test_catalog_paginates_all_published_annotations_including_legacy_and_missing_tweets(env):
    http, _, client = env
    for index in range(24):
        tweet_id = str(100 + index)
        col(client, "annotation").docs.append({
            "_id": ObjectId(), "tweet_id": tweet_id, "title": f"Legacy {index}",
            "people": "Person", "tags": ["tag", "-"], "music": ["Song", "Other"],
        })
        if index != 23:
            col(client, "tweet").docs.append({
                "_id": ObjectId(), "id": tweet_id, "is_deleted": index == 22, "inserted_at": 1793275200,
            })
    first = http.get("/api/annotations/catalog", headers=auth("a")).json()
    second = http.get("/api/annotations/catalog?page=2", headers=auth("a")).json()
    assert first["total"] == 25 and first["total_pages"] == 2 and first["page_size"] == 20
    assert len(first["items"]) == 20 and first["has_more"]
    assert len(second["items"]) == 5 and not second["has_more"]
    ids = [row["id"] for row in first["items"] + second["items"]]
    assert len(set(ids)) == 25 and ids == sorted(ids, reverse=True)
    assert first["items"][0]["tweet_state"] == "missing"
    assert first["items"][1]["tweet_state"] == "deleted"
    assert first["items"][2]["tweet_state"] == "active"
    assert first["items"][0]["fields"]["music"] == ["Song", "Other"]
    assert first["items"][0]["fields"]["people"] == ["Person"]
    assert first["items"][0]["updated_at"] is None
    assert first["items"][0]["inserted_at"] is None
    assert first["items"][1]["inserted_at"] == 1793275200
    assert first["items"][2]["inserted_at"] == 1793275200
    assert col(client, "annotation_contribution").docs == []
    beyond = http.get("/api/annotations/catalog?page=3", headers=auth("a")).json()
    assert beyond["items"] == [] and beyond["total"] == 25 and beyond["page"] == 3


def test_catalog_search_matches_title_or_exact_id_and_escapes_regex(env):
    http, _, client = env
    col(client, "annotation").docs.append({
        "_id": ObjectId(), "tweet_id": NEW, "title": "Literal a.b", "updated_at": service_module.utcnow(),
    })
    for query, tweet_id in [("eski", KNOWN), (NEW, NEW), (" a.b ", NEW)]:
        result = http.get("/api/annotations/catalog", params={"q": query}, headers=auth("a")).json()
        assert result["total"] == 1 and result["items"][0]["tweet_id"] == tweet_id
    assert http.get("/api/annotations/catalog", params={"q": "a.b"}, headers=auth("a")).json()["items"][0]["updated_at"]
    for query in ("a.*b", "168790"):
        result = http.get("/api/annotations/catalog", params={"q": query}, headers=auth("a")).json()
        assert result["items"] == [] and result["total_pages"] == 0


def test_catalog_database_failure_is_not_an_empty_success(env):
    http, service, _ = env
    service.annotations.count_documents = AsyncMock(side_effect=AutoReconnect("down"))
    response = http.get("/api/annotations/catalog", headers=auth("a"))
    assert response.status_code == 503


class FakeSearch:
    def __init__(self, hits=None, error=None):
        self.hits = hits or []
        self.error = error
        self.calls = []

    async def candidates(self, query, depth, exclude_tweet_id=None):
        self.calls.append((query, depth, exclude_tweet_id))
        if self.error:
            raise self.error
        return [{"tweet_id": tweet_id, "score": 1.0} for tweet_id in self.hits]


def test_suggestions_require_admin_and_valid_input(env):
    http, service, _ = env
    service.search = FakeSearch()
    body = {"tweet_id": NEW, "text": "kedi"}
    assert http.post("/api/annotations/suggestions", json=body).status_code == 401
    assert http.post("/api/annotations/suggestions", json=body, headers=auth("member", False)).status_code == 403
    for bad in ({"tweet_id": "abc", "text": "kedi"}, {"tweet_id": NEW, "text": "x" * 5201}, {**body, "extra": 1}):
        assert http.post("/api/annotations/suggestions", json=bad, headers=auth("a")).status_code in (400, 422)


def test_suggestions_rank_vocabulary_from_similar_canonical_annotations(env):
    http, service, client = env
    annotations = col(client, "annotation")
    first, second = "1900000000000000001", "1900000000000000002"
    annotations.docs += [
        {"_id": ObjectId(), "tweet_id": first, "title": "A", "tags": ["Kedi", "şaşkın"], "people": ["Ali"],
         "program": "-", "animal": "Kedi"},
        {"_id": ObjectId(), "tweet_id": second, "title": "B", "tags": ["kedi", "Komik"], "people": [],
         "sport": "Futbol"},
        {"_id": ObjectId(), "tweet_id": first, "title": "Duplicate", "tags": ["IGNORED"]},
        {"_id": ObjectId(), "tweet_id": "1900000000000000003", "title": "Deleted", "tags": ["silinmiş"], "is_deleted": True},
    ]
    service.search = FakeSearch([first, second, "1900000000000000003", "1999999999999999999"])
    response = http.post("/api/annotations/suggestions", json={"tweet_id": NEW, "text": "  şaşkın   kedi "},
                         headers=auth("a"))
    assert response.status_code == 200
    result = response.json()
    assert service.search.calls == [("şaşkın kedi", service_module.SUGGESTION_DEPTH, NEW)]
    assert result["available"] is True and result["sources"] == 2
    assert result["values"]["tags"] == ["Kedi", "şaşkın", "Komik"]
    assert result["values"]["people"] == ["Ali"]
    assert result["values"]["animal"] == ["Kedi"]
    assert result["values"]["sport"] == ["Futbol"]
    assert result["values"]["program"] == [] and result["values"]["music"] == []


def test_suggestions_skip_short_text_and_report_unavailable_search(env):
    http, service, _ = env
    service.search = FakeSearch()
    short = http.post("/api/annotations/suggestions", json={"tweet_id": NEW, "text": " a "}, headers=auth("a")).json()
    assert short["available"] is True and short["sources"] == 0 and service.search.calls == []
    assert all(values == [] for values in short["values"].values())
    service.search = FakeSearch(error=service_module.SearchUnavailable("down"))
    down = http.post("/api/annotations/suggestions", json={"tweet_id": NEW, "text": "kedi"}, headers=auth("a"))
    assert down.status_code == 200 and down.json()["available"] is False


def test_editor_prefills_legacy_catalog_and_can_save_when_tweet_is_missing(env):
    http, _, client = env
    col(client, "tweet").docs.clear()
    result = http.get(f"/api/annotations/editor/{KNOWN}", headers=auth("a")).json()
    assert result["contribution"] is None and result["published"]["title"] == "Eski"
    assert result["published"]["people"] == ["Arda Turan"]
    assert result["published"]["music"] == ["Sezen Aksu", "Tarkan"]
    draft = http.put(f"/api/annotations/drafts/{KNOWN}",
                     json={"fields": result["published"], "revision": None}, headers=auth("a"))
    assert draft.status_code == 200 and draft.json()["fields"] == result["published"]


def test_database_errors_are_503(env):
    http, service, _ = env
    service.editor = AsyncMock(side_effect=AutoReconnect("down"))
    r = http.get(f"/api/annotations/editor/{KNOWN}", headers=auth("a"))
    assert r.status_code == 503 and r.json() == {"detail": "Database is temporarily unavailable; retry later"}


def test_main_registers_annotations_router_without_admin_routes():
    paths = main.app.openapi()["paths"]
    assert "/api/annotations/me" in paths
    assert "/api/annotations/aliases" in paths
    assert "/api/annotations/trending/{tweet_id}" in paths
    assert not any(path == "/admin" or path.startswith("/admin/") for path in paths)


def test_catalog_unique_index_migration_does_not_replace_index_implicitly():
    import asyncio
    from types import SimpleNamespace

    service = object.__new__(AnnotationContributionService)
    service.annotations = SimpleNamespace(
        name="annotation",
        index_information=AsyncMock(return_value={
            "tweet_id_1_autocreated": {
                "key": [("tweet_id", 1)],
                "unique": False,
            },
        }),
        drop_index=AsyncMock(),
        create_index=AsyncMock(),
    )
    service.tweets = SimpleNamespace(
        name="tweet",
        index_information=AsyncMock(return_value={}),
        drop_index=AsyncMock(),
        create_index=AsyncMock(),
    )
    service.audit_duplicates = AsyncMock(return_value={
        "annotation_duplicate_tweet_ids": 0,
        "tweet_duplicate_ids": 0,
    })

    with pytest.raises(RuntimeError, match="--replace-non-unique"):
        asyncio.run(service.ensure_catalog_unique_indexes())

    service.annotations.drop_index.assert_not_awaited()
    service.annotations.create_index.assert_not_awaited()


def test_annotation_service_uses_configured_catalog_collection_names():
    client = FakeClient()

    service = AnnotationContributionService(
        client,
        "reaction",
        XApiTweetResolver(None),
        annotation_collection="annotation-dev",
        tweet_collection="tweet-dev",
    )

    assert service.annotations is client["reaction"]["annotation-dev"]
    assert service.tweets is client["reaction"]["tweet-dev"]


def test_catalog_unique_index_status_reports_each_collection():
    import asyncio
    from types import SimpleNamespace

    service = object.__new__(AnnotationContributionService)
    service.annotations = SimpleNamespace(
        index_information=AsyncMock(return_value={
            "tweet_id_unique": {
                "key": [("tweet_id", 1)],
                "unique": True,
            },
        }),
    )
    service.tweets = SimpleNamespace(
        index_information=AsyncMock(return_value={
            "id_1": {
                "key": [("id", 1)],
                "unique": False,
            },
        }),
    )

    assert asyncio.run(service.catalog_unique_indexes_status()) == {
        "annotation": True,
        "tweet": False,
        "enforced": False,
    }


def test_ensure_indexes_fails_when_fresh_connection_does_not_see_unique_indexes(monkeypatch, capsys):
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import Mock

    from app import annotation_admin

    migration_client = SimpleNamespace(close=Mock())
    verification_client = SimpleNamespace(
        admin=SimpleNamespace(command=AsyncMock()),
        close=Mock(),
    )
    migration_service = SimpleNamespace(
        ensure_indexes=AsyncMock(),
        ensure_catalog_unique_indexes=AsyncMock(return_value={}),
    )
    verification_service = SimpleNamespace(
        catalog_unique_indexes_status=AsyncMock(return_value={
            "annotation": True,
            "tweet": False,
            "enforced": False,
        }),
    )
    monkeypatch.setattr(
        annotation_admin, "_client", Mock(side_effect=[migration_client, verification_client]),
    )
    monkeypatch.setattr(
        annotation_admin, "_service", Mock(side_effect=[migration_service, verification_service]),
    )

    assert asyncio.run(annotation_admin._ensure_indexes()) == 1
    assert "fresh MongoDB connection" in capsys.readouterr().err
    migration_client.close.assert_called_once()
    verification_client.close.assert_called_once()