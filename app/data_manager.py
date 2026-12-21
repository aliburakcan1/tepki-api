import asyncio
import logging
from typing import Dict, Any, Optional
from app.database import get_database
import time
import json
from pathlib import Path
from bson import ObjectId

logger = logging.getLogger(__name__)


class MongoJSONEncoder(json.JSONEncoder):
    """Custom JSON encoder for MongoDB objects"""
    def default(self, obj):
        if isinstance(obj, ObjectId):
            return str(obj)
        from datetime import datetime
        if isinstance(obj, datetime):
            return obj.isoformat()
        return super().default(obj)


class DataManager:
    """
    Data manager for auxiliary tasks and maintaining global service state
    """
    
    def __init__(self):
        self.is_loaded = False
        self.db: Optional[Any] = None
        self._qdrant_sync = None
        
    async def initialize(self, database: Any):
        """Initialize the data manager with database connection"""
        self.db = database
        logger.info("Data manager initialized")
        
        from app.qdrant_sync import qdrant_sync_service
        self._qdrant_sync = qdrant_sync_service
        self._qdrant_sync.db = database
        try:
            await self._qdrant_sync.initialize(database)
        except Exception as e:
            logger.exception("Could not initialize Qdrant sync; keyword fallback active: %s", type(e).__name__)
        
        self.is_loaded = True
        
    @staticmethod
    def slugify_title(text: str) -> str:
        """Convert title to URL-friendly slug (matches frontend's Turkish character mapping)"""
        turkish_char_map = {
            'ç': 'c', 'Ç': 'C',
            'ğ': 'g', 'Ğ': 'G',
            'ı': 'i', 'İ': 'I',
            'ö': 'o', 'Ö': 'O',
            'ş': 's', 'Ş': 'S',
            'ü': 'u', 'Ü': 'U',
            'â': 'a', 'Â': 'A',
            'î': 'i', 'Î': 'I',
            'û': 'u', 'Û': 'U',
        }
        
        import re
        
        result = ''.join(turkish_char_map.get(c, c) for c in text)
        result = result.lower().strip()
        result = re.sub(r'[^\w\s-]', '', result)
        result = re.sub(r'[\s_-]+', '-', result)
        result = re.sub(r'^-+|-+$', '', result)
        
        return result
        
    def get_stats(self) -> Dict[str, Any]:
        """Get data statistics"""
        qdrant_stats = self._qdrant_sync.get_stats() if self._qdrant_sync else {}

        # Instead of returning cached counts, we can fetch real counts from DB if needed, 
        # but for performance of the frequent /stats & /health calls, we return basic info
        return {
            "is_loaded": self.is_loaded
        } | qdrant_stats

# Global data manager instance
data_manager = DataManager()

async def get_data_manager() -> DataManager:
    """Get the global data manager instance"""
    return data_manager
