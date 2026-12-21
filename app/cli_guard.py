"""Shared guardrails for operator CLIs."""

import json
import sys

from app.config import settings


def print_banner():
    print(f"[tepki] target: {json.dumps(settings.describe())}", file=sys.stderr)


def add_confirm_prod(parser):
    parser.add_argument(
        "--confirm-prod", action="store_true",
        help="Required for write or migration commands when APP_ENV=prod",
    )


def require_prod_confirmation(confirmed: bool, action: str):
    if settings.app_env == "prod" and not confirmed:
        raise SystemExit(
            f"Refusing to {action} against APP_ENV=prod (database '{settings.atlas_database}') "
            "without --confirm-prod"
        )
