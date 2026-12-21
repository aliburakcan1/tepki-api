import re


_BOT_USER_AGENT_PATTERN = re.compile(
    r"(?:bot|crawler|spider|slurp|headless|curl(?:/|\b)|wget(?:/|\b)|"
    r"python[-_ ]requests|scrapy|httpx|facebookexternalhit)",
    re.IGNORECASE,
)


def is_bot_user_agent(user_agent: str) -> bool:
    """Best-effort bot classification; user-agent values are not trustworthy."""
    return bool(_BOT_USER_AGENT_PATTERN.search(user_agent))
