from fastapi import FastAPI, Request, HTTPException
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import logging
from contextlib import asynccontextmanager
import os
import time
import asyncio

from app.config import settings
from app.database import connect_to_mongo, close_mongo_connection, get_database
from app.search import search_service
from app.rate_limiting import rate_limit_service
from app.routers import videos, event_logging, annotations
from app.annotations.service import get_annotation_service
from app.data_manager import get_data_manager
from app.tweet_deletion_checker import get_tweet_deletion_checker
from app.qdrant_sync import qdrant_sync_service
from app.qdrant_store import SearchUnavailable, qdrant_store

# Configure logging
log_level_str = os.getenv("LOG_LEVEL", "INFO").upper()
log_level = getattr(logging, log_level_str, logging.INFO)

logging.basicConfig(
    level=log_level,
    format=f"%(asctime)s | app_env={settings.app_env} | %(name)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

newrelic_agent = None
if settings.new_relic_license_key:
    try:
        import newrelic.agent as _newrelic_agent
        newrelic_agent = _newrelic_agent
    except ImportError:
        logger.warning("Session ID: 0 -- newrelic package not installed, monitoring disabled")
    except Exception as e:
        logger.error(f"Session ID: 0 -- Failed to load New Relic agent: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info(
        "Session ID: 0 -- Starting up Tepki Service app_env=%s database=%s qdrant_alias=%s qdrant_writer=%s deletion_checker=%s",
        settings.app_env, settings.atlas_database, settings.qdrant_collection,
        settings.qdrant_sync_enabled, settings.tweet_deletion_checker_enabled,
    )
    startup_tasks = []
    
    try:
        # Connect to MongoDB Atlas
        await connect_to_mongo()
        
        # Initialize data manager
        data_manager = await get_data_manager()
        database = await get_database()
        await data_manager.initialize(database)
        
        # Writers consume the change stream; readers only refresh alias readiness.
        qdrant_sync_service.start()
        
        async def initialize_and_start_deletion_checker():
            checker = await get_tweet_deletion_checker()
            await checker.initialize(database)
            await checker.start_check_task()

        annotation_service = get_annotation_service()
        await annotation_service.ensure_indexes()
        await annotation_service.ensure_catalog_unique_indexes()
        from app.people_aliases import get_people_alias_service
        await get_people_alias_service().ensure_indexes()

        async def run_startup(operation):
            try:
                await operation()
            except Exception:
                logger.exception("Background service initialization failed")

        if settings.tweet_deletion_checker_enabled:
            startup_tasks.append(asyncio.create_task(run_startup(initialize_and_start_deletion_checker)))
        else:
            logger.info("Session ID: 0 -- Tweet deletion checker disabled for app_env=%s", settings.app_env)
        
        logger.info("Session ID: 0 -- Tepki Service started successfully")
    except Exception as e:
        logger.error(f"Session ID: 0 -- Failed to start service: {e}")
        raise
    
    yield
    
    # Shutdown
    logger.info("Session ID: 0 -- Shutting down Tepki Service...")
    for task in startup_tasks:
        task.cancel()
    await asyncio.gather(*startup_tasks, return_exceptions=True)
    
    # Stop tweet deletion checker
    try:
        tweet_deletion_checker = await get_tweet_deletion_checker()
        await tweet_deletion_checker.stop_check_task()
        await tweet_deletion_checker.close()
    except Exception as e:
        logger.error(f"Session ID: 0 -- Error stopping tweet deletion checker: {e}")
    
    await qdrant_sync_service.close()
    await close_mongo_connection()
    logger.info("Session ID: 0 -- Tepki Service shut down successfully")


# Create FastAPI app
app = FastAPI(
    title="Tepki Video Service",
    description="A video reaction service with search and admin capabilities",
    version="1.0.0",
    lifespan=lifespan
)

if newrelic_agent:
    @app.middleware("http")
    async def add_session_to_newrelic(request: Request, call_next):
        """Attach environment labels and the x_session_id header to New Relic traces"""
        x_session_id = request.headers.get("X-Session-Id")
        try:
            newrelic_agent.add_custom_attribute("app_env", settings.app_env)
            newrelic_agent.add_custom_attribute("db_name", settings.atlas_database)
        except Exception as exc:
            logger.info(f"Session ID: 0 -- New Relic environment attribute capture failed: {exc}")
        if x_session_id:
            try:
                if hasattr(newrelic_agent, "add_custom_attribute"):
                    newrelic_agent.add_custom_attribute("x_session_id", x_session_id)
                elif hasattr(newrelic_agent, "add_custom_parameter"):
                    newrelic_agent.add_custom_parameter("x_session_id", x_session_id)
                if hasattr(newrelic_agent, "add_custom_span_attribute"):
                    newrelic_agent.add_custom_span_attribute("x_session_id", x_session_id)
            except Exception as exc:
                logger.info(f"Session ID: {x_session_id} -- New Relic session attribute capture failed: {exc}")
        response = await call_next(request)
        return response

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure this properly for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(videos.router)
app.include_router(event_logging.router)
app.include_router(annotations.router)


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Welcome to Tepki Video Service",
        "version": "1.0.0",
        "status": "active"
    }


@app.get("/stats")
async def get_stats():
    """Get data manager statistics"""
    try:
        data_manager = await get_data_manager()
        data_stats = data_manager.get_stats()
        db = await get_database()

        pipeline = [
            {
                "$lookup": {
                    "from": settings.mongo_tweet_collection,
                    "localField": "tweet_id",
                    "foreignField": "id",
                    "as": "tweet"
                }
            },
            {"$unwind": "$tweet"},
            {
                "$group": {
                    "_id": None,
                    "total_videos": {"$sum": 1},
                    "active_videos": {
                        "$sum": {
                            "$cond": [{"$ne": ["$tweet.is_deleted", True]}, 1, 0]
                        }
                    },
                    "deleted_videos": {
                        "$sum": {
                            "$cond": [{"$eq": ["$tweet.is_deleted", True]}, 1, 0]
                        }
                    }
                }
            }
        ]

        aggregate_result = await db[settings.mongo_annotation_collection].aggregate(pipeline).to_list(length=1)
        counts = aggregate_result[0] if aggregate_result else {
            "total_videos": 0,
            "active_videos": 0,
            "deleted_videos": 0,
        }

        return {
            "total_videos": int(counts.get("total_videos", 0)),
            "active_videos": int(counts.get("active_videos", 0)),
            "deleted_videos": int(counts.get("deleted_videos", 0)),
            "last_sync": int(time.time()),
            "is_loaded": data_stats.get("is_loaded", False),
        }
    except Exception as e:
        logger.error(f"Session ID: 0 -- Error getting stats: {e}")
        return {"error": str(e)}


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    try:
        stats = await get_stats()
        if "error" in stats:
            raise RuntimeError(stats["error"])
        if settings.qdrant_cluster_endpoint or settings.qdrant_api_key:
            if not await asyncio.wait_for(qdrant_store.refresh_ready(), timeout=5):
                raise SearchUnavailable("Configured Qdrant index is not ready")
        return {
            "status": "healthy", 
            "service": "tepki-svc",
            "app_env": settings.app_env,
            "database": settings.atlas_database,
            "qdrant_search_enabled": search_service.enabled,
            "search_backend": "qdrant" if search_service.enabled else "mongodb",
            **qdrant_sync_service.get_stats(),
            "qdrant_writer": bool(settings.qdrant_sync_enabled),
            "deletion_checker": (await get_tweet_deletion_checker()).get_stats(),
            "data_loaded": stats.get("is_loaded", False),
            "active_videos": stats.get("active_videos", 0),
            "last_sync": stats.get("last_sync", 0)
        }
    except Exception:
        logger.exception("Service dependency health check failed")
        return JSONResponse(status_code=503, content={
            "status": "unhealthy",
            "service": "tepki-svc", 
            "app_env": settings.app_env,
            "error": "Service dependencies unavailable",
            "qdrant_search_enabled": search_service.enabled
        })


ANNOTATIONS_PREFIX = annotations.router.prefix


def _is_annotation_request(request: Request) -> bool:
    return request.url.path.startswith(ANNOTATIONS_PREFIX)


# Error handlers
@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    if not _is_annotation_request(request):
        return await request_validation_exception_handler(request, exc)
    errors = exc.errors()
    first = errors[0] if errors else {}
    location = ".".join(str(part) for part in first.get("loc", ()) if part != "body")
    message = first.get("msg", "Invalid request")
    return JSONResponse(
        status_code=422,
        content={"detail": f"{location}: {message}" if location else message},
    )


@app.exception_handler(404)
async def not_found_handler(request: Request, exc: HTTPException):
    if _is_annotation_request(request) and isinstance(getattr(exc, "detail", None), str):
        return JSONResponse(status_code=404, content={"detail": exc.detail})
    return JSONResponse(
        status_code=404,
        content={
            "error": "Not Found",
            "detail": "The requested resource was not found",
            "status_code": 404
        }
    )


@app.exception_handler(500)
async def internal_error_handler(request: Request, exc: Exception):
    logger.error(f"Session ID: 0 -- Internal server error: {exc}")
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal Server Error",
            "detail": "An unexpected error occurred",
            "status_code": 500
        }
    )

if newrelic_agent:
    try:
        app = newrelic_agent.ASGIApplicationWrapper(app)
        logger.info(f"Session ID: 0 -- New Relic ASGI middleware added - Environment: {settings.new_relic_environment}")
    except Exception as e:
        logger.error(f"Session ID: 0 -- Failed to initialize New Relic: {e}")
