from fastapi import APIRouter, Request
import logging

from app.models import ClickEventLog
from app.user_agent import is_bot_user_agent

try:
    import newrelic.agent as newrelic_agent
except ImportError:
    newrelic_agent = None

router = APIRouter(prefix="/log", tags=["logging"])

logger = logging.getLogger(__name__)


@router.post("/click")
async def log_click_event(event: ClickEventLog, request: Request):
    """
    Log user click activity for tracking through New Relic.
    
    This endpoint accepts click event data and logs it with structured information
    that will be captured by New Relic APM for monitoring and analytics.
    
    Args:
        event: The click event data containing event_type, tweet_id, session_id, etc.
        request: The FastAPI request object (to extract session headers)
    
    Returns:
        A simple success response
    """
    # Extract session ID from header if available
    x_session_id = request.headers.get("X-Session-Id", event.session_id or "unknown")
    client_user_agent = request.headers.get("X-Client-User-Agent")
    if client_user_agent:
        client_user_agent = client_user_agent.strip()[:512] or None

    metadata = dict(event.metadata or {})
    metadata.pop("user_agent", None)
    metadata.pop("is_bot", None)
    if client_user_agent:
        is_bot = is_bot_user_agent(client_user_agent)
        metadata["user_agent"] = client_user_agent
        metadata["is_bot"] = is_bot
        if newrelic_agent is not None:
            try:
                newrelic_agent.add_custom_attribute("is_bot", is_bot)
            except Exception as exc:
                logger.info(
                    "Session ID: %s -- New Relic user-agent attribute capture failed: %s",
                    x_session_id,
                    type(exc).__name__,
                )
    
    # Build log message with structured data
    log_data = {
        "event_type": event.event_type,
        "session_id": x_session_id,
        "tweet_id": event.tweet_id,
        "page": event.page,
        "query": event.query,
        "metadata": metadata
    }
    
    # Log the click event - New Relic will capture this
    logger.info(
        f"Session ID: {x_session_id} -- User Activity: {event.event_type} | "
        f"Tweet: {event.tweet_id} | Page: {event.page} | Query: {event.query} | "
        f"Metadata: {log_data['metadata']}"
    )
    
    return {
        "status": "logged",
        "event_type": event.event_type,
        "session_id": x_session_id
    }
