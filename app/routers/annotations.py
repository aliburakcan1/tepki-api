"""Admin-only annotation editing and direct publication using Firebase ID tokens."""
import logging
from contextlib import asynccontextmanager
from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request, status
from pydantic import BaseModel, ConfigDict, Field
from pymongo.errors import PyMongoError

from app.annotations.fields import VOCABULARY_FIELDS, AnnotationFields, validate_tweet_id
from app.annotations.rate_limit import annotation_rate_limiter
from app.annotations.service import AnnotationContributionService, get_annotation_service
from app.config import settings
from app.firebase_auth import FirebaseUser, get_firebase_user, require_admin
from app.people_aliases import AliasFields, PeopleAliasService, get_people_alias_service

logger = logging.getLogger(__name__)
SCHEMA_VERSION = "2"


async def require_schema_version(request: Request, user: FirebaseUser = Depends(get_firebase_user)):
    if request.url.path.endswith("/me"):
        return
    if request.headers.get("X-Annotation-Schema-Version") != SCHEMA_VERSION:
        logger.warning("Annotation client schema mismatch method=%s path=%s", request.method, request.url.path)
        raise HTTPException(
            status_code=409,
            detail="The annotation editor has been updated. Refresh the page before editing or publishing.",
        )


router = APIRouter(
    prefix="/api/annotations", tags=["annotations"], dependencies=[Depends(require_schema_version)],
)

VocabularyField = Literal["people", "tags", "program", "music", "animal", "sport", "art"]
assert set(VocabularyField.__args__) == set(VOCABULARY_FIELDS)


class ResolveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    input: str = Field(min_length=1, max_length=500)


class DraftRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    fields: AnnotationFields
    revision: Optional[int] = Field(default=None, ge=1)
    rebase: bool = False


class SubmitRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    revision: int = Field(ge=1)


class SuggestionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tweet_id: str = Field(max_length=20)
    text: str = Field(default="", max_length=5200)


class ReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decision: Literal["approve", "reject"]
    revision: int = Field(ge=1)
    reason: Optional[str] = Field(default=None, max_length=1000)
    fields: Optional[AnnotationFields] = None


class AliasUpdate(AliasFields):
    revision: int = Field(ge=1)


class TrendingUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    trending: bool


def _limit(action: str, user: FirebaseUser, limit: int) -> None:
    annotation_rate_limiter.check(action, user.uid, limit, settings.annotation_rate_window_seconds)


def _tweet_id(value: str) -> str:
    try:
        return validate_tweet_id(value)
    except ValueError:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Tweet ID must be numeric")


@asynccontextmanager
async def _database(operation: str):
    try:
        yield
    except PyMongoError as exc:
        logger.exception("Annotation %s failed due to a database error", operation)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database is temporarily unavailable; retry later",
        ) from exc


@router.get("/me")
async def me(user: FirebaseUser = Depends(get_firebase_user)):
    return {"is_admin": user.is_admin, "schema_version": int(SCHEMA_VERSION)}


@router.get("/aliases")
async def list_aliases(
    page: int = Query(default=1, ge=1, le=10000),
    q: str = Query(default="", max_length=100),
    user: FirebaseUser = Depends(require_admin),
    service: PeopleAliasService = Depends(get_people_alias_service),
):
    _limit("read", user, settings.annotation_rate_limit_read)
    async with _database("list aliases"):
        return await service.list(page, q)


@router.post("/aliases")
async def create_alias(
    body: AliasFields,
    user: FirebaseUser = Depends(require_admin),
    service: PeopleAliasService = Depends(get_people_alias_service),
):
    _limit("save", user, settings.annotation_rate_limit_save)
    async with _database("create alias"):
        return await service.save(user.uid, body)


@router.put("/aliases/{alias_id}")
async def update_alias(
    alias_id: str,
    body: AliasUpdate,
    user: FirebaseUser = Depends(require_admin),
    service: PeopleAliasService = Depends(get_people_alias_service),
):
    _limit("save", user, settings.annotation_rate_limit_save)
    fields = AliasFields(canonical_name=body.canonical_name, aliases=body.aliases)
    async with _database("update alias"):
        return await service.save(user.uid, fields, alias_id, body.revision)


@router.post("/aliases/{alias_id}/delete")
async def delete_alias(
    alias_id: str,
    body: SubmitRequest,
    user: FirebaseUser = Depends(require_admin),
    service: PeopleAliasService = Depends(get_people_alias_service),
):
    _limit("save", user, settings.annotation_rate_limit_save)
    async with _database("delete alias"):
        return await service.delete(user.uid, alias_id, body.revision)


@router.put("/trending/{tweet_id}")
async def set_trending(
    body: TrendingUpdate,
    tweet_id: str = Path(max_length=20),
    user: FirebaseUser = Depends(require_admin),
    service: AnnotationContributionService = Depends(get_annotation_service),
):
    _limit("save", user, settings.annotation_rate_limit_save)
    async with _database("set trending"):
        trending = await service.set_trending(user.uid, _tweet_id(tweet_id), body.trending)
    return {"tweet_id": _tweet_id(tweet_id), "trending": trending}


@router.post("/resolve")
async def resolve(
    body: ResolveRequest,
    user: FirebaseUser = Depends(require_admin),
    service: AnnotationContributionService = Depends(get_annotation_service),
):
    _limit("resolve", user, settings.annotation_rate_limit_resolve)
    async with _database("resolve"):
        return {"tweet_id": await service.resolve(user.uid, body.input)}


@router.get("/editor/{tweet_id}")
async def editor(
    tweet_id: str = Path(max_length=20),
    user: FirebaseUser = Depends(require_admin),
    service: AnnotationContributionService = Depends(get_annotation_service),
):
    _limit("read", user, settings.annotation_rate_limit_read)
    async with _database("editor"):
        return await service.editor(user.uid, _tweet_id(tweet_id))


@router.get("/vocabulary")
async def vocabulary(
    field: VocabularyField,
    q: str = Query(default="", max_length=100),
    user: FirebaseUser = Depends(require_admin),
    service: AnnotationContributionService = Depends(get_annotation_service),
):
    _limit("read", user, settings.annotation_rate_limit_read)
    async with _database("vocabulary"):
        return {"values": await service.vocabulary(field, q)}


@router.post("/suggestions")
async def suggestions(
    body: SuggestionRequest,
    user: FirebaseUser = Depends(require_admin),
    service: AnnotationContributionService = Depends(get_annotation_service),
):
    _limit("read", user, settings.annotation_rate_limit_read)
    tweet_id = _tweet_id(body.tweet_id)
    async with _database("suggestions"):
        return await service.suggestions(tweet_id, body.text)


@router.put("/drafts/{tweet_id}")
async def save_draft(
    body: DraftRequest,
    tweet_id: str = Path(max_length=20),
    user: FirebaseUser = Depends(require_admin),
    service: AnnotationContributionService = Depends(get_annotation_service),
):
    _limit("save", user, settings.annotation_rate_limit_save)
    async with _database("save"):
        return await service.save_draft(
            user.uid, _tweet_id(tweet_id), body.fields.model_dump(), body.revision, rebase=body.rebase,
        )


@router.post("/contributions/{contribution_id}/submit")
async def submit(
    contribution_id: str,
    body: SubmitRequest,
    user: FirebaseUser = Depends(require_admin),
    service: AnnotationContributionService = Depends(get_annotation_service),
):
    _limit("submit", user, settings.annotation_rate_limit_submit)
    async with _database("publish"):
        return await service.submit(user.uid, contribution_id, body.revision)


@router.get("/mine")
async def mine(
    page: int = Query(default=1, ge=1, le=10000),
    user: FirebaseUser = Depends(get_firebase_user),
    service: AnnotationContributionService = Depends(get_annotation_service),
):
    _limit("read", user, settings.annotation_rate_limit_read)
    async with _database("mine"):
        return await service.list_mine(user.uid, page)


@router.get("/catalog")
async def catalog(
    page: int = Query(default=1, ge=1, le=10000),
    q: str = Query(default="", max_length=200),
    admin: FirebaseUser = Depends(require_admin),
    service: AnnotationContributionService = Depends(get_annotation_service),
):
    _limit("read", admin, settings.annotation_rate_limit_read)
    async with _database("catalog"):
        return await service.list_catalog(page, q)


@router.get("/review")
async def review_queue(
    page: int = Query(default=1, ge=1, le=10000),
    admin: FirebaseUser = Depends(require_admin),
    service: AnnotationContributionService = Depends(get_annotation_service),
):
    _limit("read", admin, settings.annotation_rate_limit_read)
    async with _database("review queue"):
        return await service.list_review(page)


@router.get("/review/{contribution_id}")
async def review_item(
    contribution_id: str,
    admin: FirebaseUser = Depends(require_admin),
    service: AnnotationContributionService = Depends(get_annotation_service),
):
    _limit("read", admin, settings.annotation_rate_limit_read)
    async with _database("review item"):
        return await service.get_for_review(contribution_id)


@router.post("/contributions/{contribution_id}/review")
async def review(
    contribution_id: str,
    body: ReviewRequest,
    admin: FirebaseUser = Depends(require_admin),
    service: AnnotationContributionService = Depends(get_annotation_service),
):
    _limit("review", admin, settings.annotation_rate_limit_review)
    fields = body.fields.model_dump() if body.fields is not None else None
    async with _database("review"):
        return await service.review(admin.uid, contribution_id, body.decision, body.revision, body.reason, fields)