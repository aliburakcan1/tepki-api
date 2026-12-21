import asyncio
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.routers import videos


class TrendingCollection:
    def __init__(self, tweet_ids):
        self.tweet_ids = tweet_ids

    def find(self, _match, _projection=None):
        docs = [{"tweet_id": tweet_id} for tweet_id in self.tweet_ids]
        async def next_page(length):
            page = docs[:length]
            del docs[:length]
            return page
        return SimpleNamespace(
            sort=lambda *_args, **_kwargs: SimpleNamespace(to_list=next_page),
        )


def test_trending_curated_preserves_order_and_empty_is_empty(monkeypatch):
    db = {"video_trending": TrendingCollection(["2", "1"])}
    repo = SimpleNamespace(
        get_videos_by_ids=lambda ids: asyncio.sleep(0, result=[{"tweet_id": id} for id in ids if id != "3"]),
    )
    monkeypatch.setattr(videos, "get_database", lambda: asyncio.sleep(0, result=db))
    monkeypatch.setattr(videos, "get_video_repository", lambda: asyncio.sleep(0, result=repo))

    app = FastAPI()
    app.include_router(videos.router)
    db["video_trending"] = TrendingCollection([str(id) for id in range(40)])
    response = TestClient(app).get("/api/trending")
    assert response.status_code == 200
    assert len(response.json()["videos"]) == 36

    db["video_trending"] = TrendingCollection(["2", "1"])

    async def run():
        result = await videos.get_trending(limit=12)
        assert result["source"] == "curated"
        assert [video["tweet_id"] for video in result["videos"]] == ["2", "1"]

        db["video_trending"] = TrendingCollection(["3", "2", "1"])
        result = await videos.get_trending(limit=2)
        assert [video["tweet_id"] for video in result["videos"]] == ["2", "1"]

        db["video_trending"] = TrendingCollection([])
        result = await videos.get_trending(limit=12)
        assert result["source"] == "curated"
        assert result["videos"] == []

    asyncio.run(run())
