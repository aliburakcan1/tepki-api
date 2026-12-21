from pydantic import BaseModel, Field, model_validator
from typing import List, Literal, Optional
from app.search_filters import SearchFilters

SearchSort = Literal["relevance", "newest", "popular"]


class VideoQuery(BaseModel):
    query: str = ""
    page: int = Field(ge=1)
    limit: int = Field(ge=1)
    use_reranking: Optional[Literal[False]] = None
    sort: SearchSort = "relevance"
    filters: Optional[SearchFilters] = None

    @model_validator(mode="after")
    def require_query_or_filters(self):
        if not self.query.strip() and not (self.filters and self.filters.active()):
            raise ValueError("A search query or at least one filter is required")
        return self


class LastAddedQuery(BaseModel):
    page: int
    limit: int


class MainVideo(BaseModel):
    tweet_id: str
    title: str
    url: str
    download_link: Optional[str] = None
    author_username: Optional[str] = None
    people: List[str] = Field(default_factory=list)
    program: List[str] = Field(default_factory=list)
    sport: List[str] = Field(default_factory=list)


class VideoResponse(BaseModel):
    videos: List[MainVideo]
    total: int


class SearchVideoResponse(VideoResponse):
    has_more: bool
    total_is_exact: bool
    search_backend: Literal["qdrant", "mongodb"]
    fallback_used: bool
    candidate_limit: Optional[int] = Field(default=None, ge=1)


class SuggestionResponse(BaseModel):
    people: List[str]
    tags: List[str]
    program: List[str]
    music: List[str]
    animal: List[str]
    sport: List[str]
    art: List[str] = []


class PopularVideosFilter(BaseModel):
    days: int = 7
    limit: int = 20


class SimilarVideosQuery(BaseModel):
    tweet_id: str
    limit: int = Field(default=10, ge=1)
    use_reranking: Optional[Literal[False]] = None


class ClickEventLog(BaseModel):
    event_type: str  # e.g., "video_click", "search_click", "tag_click", etc.
    tweet_id: Optional[str] = None
    session_id: Optional[str] = None
    page: Optional[str] = None
    query: Optional[str] = None
    metadata: Optional[dict] = None  # Additional custom data
