import asyncio
from unittest.mock import AsyncMock, Mock

from app.config import settings
from app.repository import VideoRepository


def test_sitemap_video_query_samples_at_most_1000_active_videos():
    async def run():
        videos = [{"title": f"Video {index}"} for index in range(1000)]
        cursor = Mock()
        cursor.to_list = AsyncMock(return_value=videos)
        collection = Mock()
        collection.aggregate.return_value = cursor
        repo = VideoRepository()
        repo._get_db = AsyncMock(return_value={settings.mongo_annotation_collection: collection})

        assert await repo.get_sitemap_videos() == videos
        pipeline = collection.aggregate.call_args.args[0]
        assert pipeline[-2] == {"$sample": {"size": 1000}}
        assert pipeline[-1] == {"$project": {"_id": 0, "title": 1}}
        cursor.to_list.assert_awaited_once_with(length=1000)

    asyncio.run(run())
