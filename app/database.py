import motor.motor_asyncio
from app.config import settings
import logging

logger = logging.getLogger(__name__)


class Database:
    def __init__(self):
        self.client = None
        self.database = None


database = Database()


async def get_database():
    """Get database instance"""
    return database.database


async def connect_to_mongo():
    """Create database connection"""
    try:
        database.client = motor.motor_asyncio.AsyncIOMotorClient(settings.mongodb_url)
        database.database = database.client[settings.atlas_database]
        logger.info("Session ID: 0 -- Connected to MongoDB Atlas")
    except Exception as e:
        logger.error(f"Session ID: 0 -- Could not connect to MongoDB Atlas: {e}")
        raise


async def close_mongo_connection():
    """Close database connection"""
    if database.client:
        database.client.close()
        logger.info("Session ID: 0 -- Disconnected from MongoDB Atlas")
