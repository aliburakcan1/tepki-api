from fastapi import APIRouter, Depends, HTTPException, status, Header, Query
from datetime import datetime, timezone
from typing import List, Optional, Dict, Any
from app.models import (
    VideoQuery, VideoResponse, SearchVideoResponse, MainVideo, LastAddedQuery,
    SuggestionResponse, PopularVideosFilter, SimilarVideosQuery
)
from app.repository import get_video_repository
from app.rate_limiting import check_rate_limit
from app.qdrant_store import SearchUnavailable
from app.search_filters import FilterField
from app.database import get_database
from pymongo.errors import PyMongoError
import logging
import re

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["videos"])


def remove_content_field(video: Dict[str, Any]) -> Dict[str, Any]:
    """Remove content field from video data"""
    return {k: v for k, v in video.items() if k != 'content'}


def remove_content_from_videos(videos: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Remove content field from list of videos"""
    return [remove_content_field(video) for video in videos]


def _session_id(value: Optional[str]) -> str:
    return (value or "-").strip() or "-"


@router.post("/videos", response_model=SearchVideoResponse)
async def search_videos(
    query: VideoQuery,
    x_session_id: Optional[str] = Header(None, alias="X-Session-Id"),
    rate_limit_check: str = Depends(check_rate_limit)
):
    """
    Search videos using optimized repository with cached data
    
    Query parameters:
    - query: Search query text
    - page: Page number for pagination
    - limit: Number of results per page
    - use_reranking: Deprecated; only false/null are accepted (no model reranker).
    - sort: relevance (90% hybrid, 5% freshness, 5% views), newest or popular.
    All modes use the same up-to-500 hybrid candidate pool, reduced for alias
    budgets. Dates prefer publication time, then insertion time. Keyword fallback
    retains its existing relevance order; newest/popular sort all keyword matches.
    """
    sid = _session_id(x_session_id)
    logger.info(
        "Session ID: %s -- Search request received query=%s page=%s limit=%s rerank=%s sort=%s",
        sid,
        query.query,
        query.page,
        query.limit,
        query.use_reranking,
        query.sort,
    )
    try:
        repo = await get_video_repository()
        
        search_results = await repo.search_videos(
            query.query,
            page=query.page,
            limit=query.limit,
            use_reranking=query.use_reranking,
            session_id=sid,
            sort=query.sort,
            **({"filters": query.filters} if query.filters and query.filters.active() else {}),
        )
        
        # Convert search results to response format and remove content field
        videos = []
        for video_data in remove_content_from_videos(search_results['videos']):
            video = MainVideo(
                tweet_id=video_data['tweet_id'],
                title=video_data.get('title', ''),
                url=video_data['url'],
                download_link=video_data.get('download_link'),
                author_username=video_data.get('author_username'),
                people=video_data.get("people", []),
                program=video_data.get("program", []),
                sport=video_data.get("sport", []),
            )
            videos.append(video)
        
        response = SearchVideoResponse(
            videos=videos,
            candidate_limit=search_results.get("candidate_limit"),
            **{key: search_results[key] for key in (
                "total", "has_more", "total_is_exact", "search_backend", "fallback_used",
            )}
        )
        logger.info(
            "Session ID: %s -- Search request completed total=%s returned=%s",
            sid,
            response.total,
            len(response.videos),
        )
        return response
    except (SearchUnavailable, PyMongoError) as e:
        logger.error("Session ID: %s -- Search providers unavailable: %s", sid, type(e).__name__)
        raise HTTPException(status_code=503, detail="Search providers unavailable") from e
    except Exception as e:
        logger.error("Session ID: %s -- Error searching videos: %s", sid, e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error searching videos"
        )


@router.get("/filter-vocabulary")
async def filter_vocabulary(
    field: FilterField,
    q: str = Query(default="", max_length=100),
    page: int = Query(default=1, ge=1),
    limit: int = Query(default=20, ge=1, le=50),
    rate_limit_check: str = Depends(check_rate_limit),
):
    try:
        repo = await get_video_repository()
        return await repo.get_filter_vocabulary(field, q, page, limit)
    except (SearchUnavailable, PyMongoError) as exc:
        logger.error("Filter vocabulary unavailable: %s", type(exc).__name__)
        raise HTTPException(503, "Filter vocabulary unavailable") from exc


@router.post("/one_reaction")
async def get_reaction_video(
    params: Dict[str, Any],
    x_session_id: Optional[str] = Header(None, alias="X-Session-Id"),
    rate_limit_check: str = Depends(check_rate_limit)
):
    """Get a specific reaction video by tweet_id from cached data"""
    sid = _session_id(x_session_id)
    tweet_id = params.get("tweet_id")
    logger.info("Session ID: %s -- Fetching reaction video tweet_id=%s", sid, tweet_id)
    try:
        if not tweet_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="tweet_id is required"
            )
        
        repo = await get_video_repository()
        video = await repo.get_video_by_id(tweet_id)
        
        if not video:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Video not found"
            )

        response = remove_content_field(video)
        logger.info("Session ID: %s -- Reaction video fetched tweet_id=%s", sid, tweet_id)
        return response
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Session ID: %s -- Error getting reaction video tweet_id=%s: %s", sid, tweet_id, e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error retrieving video"
        )


@router.post("/get_video_by_slug")
async def get_video_by_slug(
    params: Dict[str, str],
    x_session_id: Optional[str] = Header(None, alias="X-Session-Id"),
    rate_limit_check: str = Depends(check_rate_limit)
):
    """Get video details by URL slug (O(1) lookup)"""
    sid = _session_id(x_session_id)
    slug = params.get("slug")
    logger.info("Session ID: %s -- Video by slug requested slug=%s", sid, slug)
    try:
        if not slug:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="slug is required"
            )
        
        repo = await get_video_repository()
        video = await repo.get_video_by_slug(slug)
        
        if not video:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Video not found"
            )

        response = remove_content_field(video)
        logger.info("Session ID: %s -- Video by slug found slug=%s tweet_id=%s", sid, slug, response.get("tweet_id"))
        return response
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Session ID: %s -- Error getting video by slug=%s: %s", sid, slug, e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error retrieving video"
        )


@router.post("/get_download_link")
async def get_download_link(
    params: Dict[str, Any],
    x_session_id: Optional[str] = Header(None, alias="X-Session-Id"),
    rate_limit_check: str = Depends(check_rate_limit)
):
    """Get download link for a video from cached data"""
    sid = _session_id(x_session_id)
    tweet_id = params.get("tweet_id")
    logger.info("Session ID: %s -- Download link requested tweet_id=%s", sid, tweet_id)
    try:
        if not tweet_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="tweet_id is required"
            )
        
        repo = await get_video_repository()
        video = await repo.get_video_by_id(tweet_id)
        
        if not video:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Video not found"
            )
        
        # Return the video download_link as download link
        download_link = video["download_link"]
        logger.info("Session ID: %s -- Download link generated tweet_id=%s", sid, tweet_id)
        return {"download_link": download_link}
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Session ID: %s -- Error getting download link tweet_id=%s: %s", sid, tweet_id, e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error getting download link"
        )


@router.get("/get_random_reaction")
async def get_random_reaction(
    exclude_ids: Optional[List[str]] = Query(None, max_length=50),
    x_session_id: Optional[str] = Header(None, alias="X-Session-Id"),
    rate_limit_check: str = Depends(check_rate_limit)
):
    """Weighted annotation discovery; optional oldest-first session exclusions."""
    sid = _session_id(x_session_id)
    logger.info("Session ID: %s -- Random reaction video requested", sid)
    if exclude_ids and any(not re.fullmatch(r"[0-9]{1,20}", value) for value in exclude_ids):
        raise HTTPException(status_code=422, detail="exclude_ids must contain numeric tweet IDs")
    try:
        repo = await get_video_repository()
        video = await repo.get_random_video(exclude_ids=exclude_ids)
        
        if not video:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="No videos found"
            )
        
        response = remove_content_field(video)
        logger.info(
            "Session ID: %s -- Random reaction video returned tweet_id=%s",
            sid,
            response.get("tweet_id"),
        )
        return response
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Session ID: %s -- Error getting random reaction: %s", sid, e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error getting random video"
        )


@router.post("/suggestions", response_model=SuggestionResponse)
async def get_suggestions(
    x_session_id: Optional[str] = Header(None, alias="X-Session-Id"),
    rate_limit_check: str = Depends(check_rate_limit)
):
    """Get suggestions for search autocomplete from cached data"""
    sid = _session_id(x_session_id)
    logger.info("Session ID: %s -- Suggestions requested", sid)
    try:
        repo = await get_video_repository()
        suggestions = await repo.get_suggestions()
        
        response = SuggestionResponse(**suggestions)
        counts = {key: len(value) for key, value in response.model_dump().items()}
        logger.info(
            "Session ID: %s -- Suggestions returned counts=%s",
            sid,
            counts,
        )
        return response
    except Exception as e:
        logger.error("Session ID: %s -- Error getting suggestions: %s", sid, e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error getting suggestions"
        )


@router.post("/get_video_details")
async def get_video_details(
    tweet_data: Dict[str, str],
    x_session_id: Optional[str] = Header(None, alias="X-Session-Id"),
    rate_limit_check: str = Depends(check_rate_limit)
):
    """Get detailed information about a video from cached data"""
    sid = _session_id(x_session_id)
    tweet_id = tweet_data.get("tweet_id")
    logger.info("Session ID: %s -- Video details requested tweet_id=%s", sid, tweet_id)
    try:
        if not tweet_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="tweet_id is required"
            )
        
        repo = await get_video_repository()
        video = await repo.get_video_by_id(tweet_id)
        
        if not video:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Video not found"
            )
        
        response = remove_content_field(video)
        logger.info("Session ID: %s -- Video details returned tweet_id=%s", sid, tweet_id)
        return response
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Session ID: %s -- Error getting video details tweet_id=%s: %s", sid, tweet_id, e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error getting video details"
        )


@router.get("/trending")
async def get_trending(
    limit: int = Query(default=36, ge=1, le=100),
):
    db = await get_database()
    cursor = db["video_trending"].find({}, {"_id": 0, "tweet_id": 1}).sort(
        [("marked_at", -1), ("_id", -1)],
    )
    repo = await get_video_repository()
    curated = []
    while len(curated) < limit:
        docs = await cursor.to_list(length=limit)
        if not docs:
            break
        curated.extend(await repo.get_videos_by_ids([doc["tweet_id"] for doc in docs]))
    return {"videos": remove_content_from_videos(curated[:limit]), "source": "curated", "ends_at": None}


@router.post("/get_popular_videos")
async def get_popular_videos(
    range_filter: Dict[str, Any],
    x_session_id: Optional[str] = Header(None, alias="X-Session-Id"),
    rate_limit_check: str = Depends(check_rate_limit)
):
    """Get popular videos within a time range from cached data"""
    sid = _session_id(x_session_id)
    days = range_filter.get("days", 7)
    limit = range_filter.get("limit", 20)
    period = range_filter.get("period")
    if period not in (None, "year"):
        raise HTTPException(status_code=422, detail="Invalid popular videos period")
    logger.info(
        "Session ID: %s -- Popular videos requested days=%s period=%s limit=%s",
        sid,
        days,
        period,
        limit,
    )
    try:
        repo = await get_video_repository()
        if period == "year":
            year = datetime.now(timezone.utc).year
            since = int(datetime(year, 1, 1, tzinfo=timezone.utc).timestamp())
            videos = await repo.get_popular_videos(days=days, limit=limit, since=since)
        else:
            videos = await repo.get_popular_videos(days=days, limit=limit)
        
        response = {"videos": remove_content_from_videos(videos)}
        logger.info(
            "Session ID: %s -- Popular videos returned count=%s",
            sid,
            len(response["videos"]),
        )
        return response
    except Exception as e:
        logger.error("Session ID: %s -- Error getting popular videos: %s", sid, e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error getting popular videos"
        )


@router.post("/new_videos")
async def get_latest_videos(
    query: LastAddedQuery,
    x_session_id: Optional[str] = Header(None, alias="X-Session-Id"),
    rate_limit_check: str = Depends(check_rate_limit)
):
    """Get latest added videos from cached data"""
    sid = _session_id(x_session_id)
    try:
        # Ensure page and limit are valid positive integers
        page = max(1, query.page)  # Ensure page is at least 1
        limit = max(1, min(query.limit, 1000))  # Ensure limit is between 1 and 1000
        skip = (page - 1) * limit  # This will now always be >= 0
        logger.info(
            "Session ID: %s -- Latest videos requested page=%s limit=%s",
            sid,
            page,
            limit,
        )
        
        repo = await get_video_repository()
        videos = await repo.get_latest_videos(skip=skip, limit=limit + 1)
        
        response = {
            "videos": remove_content_from_videos(videos[:limit]),
            "has_more": len(videos) > limit,
        }
        logger.info(
            "Session ID: %s -- Latest videos returned count=%s page=%s limit=%s",
            sid,
            len(response["videos"]),
            page,
            limit,
        )
        return response
    except PyMongoError as e:
        logger.exception("Session ID: %s -- Latest videos database unavailable", sid)
        raise HTTPException(status_code=503, detail="Video catalog unavailable") from e
    except Exception as e:
        logger.error("Session ID: %s -- Error getting latest videos: %s", sid, e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error getting latest videos"
        )


@router.get("/stats/public")
async def get_public_stats(
    rate_limit_check: str = Depends(check_rate_limit),
):
    """Return the count of non-deleted annotations with a non-deleted tweet."""
    try:
        repo = await get_video_repository()
        return {"video_count": await repo.get_public_video_count()}
    except PyMongoError as e:
        logger.exception("Public video count query failed")
        raise HTTPException(status_code=503, detail="Video catalog unavailable") from e


@router.get("/sitemap/videos")
async def get_sitemap_videos(
    rate_limit_check: str = Depends(check_rate_limit),
):
    """Return a random sample of up to 1,000 active video titles for the sitemap."""
    try:
        repo = await get_video_repository()
        videos = await repo.get_sitemap_videos()
        return {"videos": videos}
    except PyMongoError as e:
        logger.exception("Sitemap video query failed")
        raise HTTPException(status_code=503, detail="Video catalog unavailable") from e
    except Exception as e:
        logger.exception("Sitemap video query failed")
        raise HTTPException(status_code=500, detail="Sitemap generation failed") from e


@router.post("/similar_videos", response_model=SearchVideoResponse)
async def get_similar_videos(
    query: SimilarVideosQuery,
    x_session_id: Optional[str] = Header(None, alias="X-Session-Id"),
    rate_limit_check: str = Depends(check_rate_limit)
):
    """
    Find and return videos similar to the one specified by tweet_id.
    """
    sid = _session_id(x_session_id)
    logger.info(
        "Session ID: %s -- Similar videos requested tweet_id=%s limit=%s rerank=%s",
        sid,
        query.tweet_id,
        query.limit,
        query.use_reranking,
    )
    try:
        repo = await get_video_repository()
        
        search_results = await repo.find_similar_videos(
            tweet_id=query.tweet_id,
            limit=query.limit,
            use_reranking=query.use_reranking,
            session_id=sid
        )
        
        videos = [
            MainVideo(
                tweet_id=video_data['tweet_id'],
                title=video_data.get('title', ''),
                url=video_data['url'],
                download_link=video_data.get('download_link'),
                author_username=video_data.get('author_username'),
                people=video_data.get("people", []),
                program=video_data.get("program", []),
                sport=video_data.get("sport", []),
            )
            for video_data in remove_content_from_videos(search_results['videos'])
        ]
        
        response = SearchVideoResponse(
            videos=videos,
            **{key: search_results[key] for key in (
                "total", "has_more", "total_is_exact", "search_backend", "fallback_used",
            )}
        )
        logger.info(
            "Session ID: %s -- Similar videos returned total=%s returned=%s",
            sid,
            response.total,
            len(response.videos),
        )
        return response
    except (SearchUnavailable, PyMongoError) as e:
        logger.error("Session ID: %s -- Similarity providers unavailable: %s", sid, type(e).__name__)
        raise HTTPException(status_code=503, detail="Search providers unavailable") from e
    except Exception as e:
        logger.error("Session ID: %s -- Error finding similar videos tweet_id=%s: %s", sid, query.tweet_id, e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error finding similar videos"
        )
