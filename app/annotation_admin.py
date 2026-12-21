"""Operator CLI for the annotation contribution workflow (targets the APP_ENV database).

python -m app.annotation_admin audit            # report duplicate catalog IDs in the active database
python -m app.annotation_admin ensure-indexes   # create safe indexes; refuses to replace non-unique catalog indexes
python -m app.annotation_admin ensure-indexes --replace-non-unique  # rebuild catalog indexes during maintenance
python -m app.annotation_admin set-admin UID [--revoke]   # Firebase custom claim admin=true (needs ADC)
python -m app.annotation_admin list-users [--admins-only] # read-only Firebase user directory (needs ADC)
python -m app.annotation_admin migrate-list-fields        # read-only scalar-to-list dry-run
python -m app.annotation_admin migrate-list-fields --apply # compare-and-set migration of catalog and drafts

ensure-indexes and deduplicate-catalog need --confirm-prod when APP_ENV=prod.
migrate-list-fields --apply also needs --confirm-prod. Deploy the v2 service and
web editor before production migration; do not roll back to scalar service code
after list writes. Existing lists and unrelated document metadata are preserved.
"""
import argparse
import asyncio
import json
import sys
from datetime import datetime, timezone

import motor.motor_asyncio

from app.cli_guard import add_confirm_prod, print_banner, require_prod_confirmation
from app.config import settings


def _service(client):
    from app.annotations.resolver import XApiTweetResolver
    from app.annotations.service import AnnotationContributionService
    from app.config import settings

    return AnnotationContributionService(
        client, settings.atlas_database, XApiTweetResolver(None),
        annotation_collection=settings.mongo_annotation_collection,
        tweet_collection=settings.mongo_tweet_collection,
    )


def _client():
    url = (
        f"mongodb+srv://{settings.atlas_username}:{settings.atlas_password}@"
        f"{settings.atlas_cluster_address}/?retryWrites=true&w=majority"
    )
    return motor.motor_asyncio.AsyncIOMotorClient(url)


async def _audit() -> int:
    client = _client()
    try:
        result = await _service(client).audit_duplicates()
    finally:
        client.close()
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 1 if result["annotation_duplicate_tweet_ids"] or result["tweet_duplicate_ids"] else 0


async def _migrate_list_fields(apply: bool) -> int:
    from app.annotations.migration import migrate_list_fields

    client = _client()
    try:
        result = await migrate_list_fields(
            client[settings.atlas_database], settings.mongo_annotation_collection, apply=apply,
        )
    finally:
        client.close()
    print(json.dumps(result, indent=2))
    return 1 if any(row["invalid"] or row["conflicts"] for row in result["collections"].values()) else 0


async def _ensure_indexes(replace_non_unique: bool = False) -> int:
    client = _client()
    try:
        service = _service(client)
        await service.ensure_indexes()
        try:
            await service.ensure_catalog_unique_indexes(
                replace_non_unique=replace_non_unique,
            )
        except RuntimeError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
    finally:
        client.close()

    verification_client = _client()
    try:
        await verification_client.admin.command("ping")
        status = await _service(verification_client).catalog_unique_indexes_status()
    finally:
        verification_client.close()
    if not status["enforced"]:
        print(
            "ERROR: Unique catalog indexes are not visible from a fresh MongoDB connection "
            f"(annotation={status['annotation']}, tweet={status['tweet']}); "
            "no documents were changed",
            file=sys.stderr,
        )
        return 1

    print("Contribution indexes and unique catalog tweet ID indexes are in place")
    return 0


async def _deduplicate_catalog() -> int:
    client = _client()
    archive_name = f"catalog_duplicate_archive_{datetime.now(timezone.utc):%Y%m%d}"
    try:
        await client.admin.command("ping")
        result = await _service(client).archive_and_deduplicate_catalog(archive_name)
    finally:
        client.close()

    verification_client = _client()
    try:
        await verification_client.admin.command("ping")
        index_status = await _service(verification_client).catalog_unique_indexes_status()
    finally:
        verification_client.close()
    result["unique_indexes_verified_from_fresh_connection"] = index_status["enforced"]
    if not index_status["enforced"]:
        print(
            "ERROR: Cleanup completed, but unique indexes are not visible from a fresh connection "
            f"(annotation={index_status['annotation']}, tweet={index_status['tweet']}). "
            f"Archived records remain in {archive_name}",
            file=sys.stderr,
        )
        print(json.dumps(result, indent=2, default=str), file=sys.stderr)
        return 1

    print(json.dumps(result, indent=2, default=str))
    return 0


def _firebase_cli_app():
    import firebase_admin
    from firebase_admin import credentials
    from app.firebase_auth import service_account_credential

    if not settings.firebase_project_id:
        raise ValueError("FIREBASE_PROJECT_ID is not configured")
    return firebase_admin.initialize_app(
        service_account_credential() or credentials.ApplicationDefault(),
        options={"projectId": settings.firebase_project_id},
        name="tepki-annotation-admin-cli",
    )


def _list_users(admins_only: bool) -> int:
    import firebase_admin
    from firebase_admin import auth
    from firebase_admin.exceptions import FirebaseError
    from google.auth.exceptions import GoogleAuthError

    app = None
    try:
        app = _firebase_cli_app()
        users = []
        total = admin_count = 0
        for user in auth.list_users(max_results=1000, app=app).iterate_all():
            total += 1
            is_admin = (user.custom_claims or {}).get("admin") is True
            admin_count += int(is_admin)
            if not admins_only or is_admin:
                users.append({
                    "uid": user.uid, "email": user.email, "display_name": user.display_name,
                    "disabled": user.disabled, "is_admin": is_admin,
                })
        print(json.dumps({
            "project_id": settings.firebase_project_id, "total_users": total,
            "admin_users": admin_count, "users": users,
        }, indent=2, ensure_ascii=False))
        return 0
    except (GoogleAuthError, FirebaseError, ValueError) as exc:
        print(
            f"ERROR: Cannot list Firebase users ({type(exc).__name__}). Check FIREBASE_PROJECT_ID, "
            "FIREBASE_CLIENT_EMAIL / FIREBASE_PRIVATE_KEY or "
            "Application Default Credentials / GOOGLE_APPLICATION_CREDENTIALS and "
            "Firebase Authentication user-list permissions.",
            file=sys.stderr,
        )
        return 1
    finally:
        if app is not None:
            firebase_admin.delete_app(app)


def _set_admin(uid: str, revoke: bool) -> int:
    from firebase_admin import auth

    if not settings.firebase_project_id:
        print("ERROR: FIREBASE_PROJECT_ID is not configured", file=sys.stderr)
        return 1
    app = _firebase_cli_app()
    user = auth.get_user(uid, app=app)
    claims = dict(user.custom_claims or {})
    if revoke:
        claims.pop("admin", None)
    else:
        claims["admin"] = True
    auth.set_custom_user_claims(uid, claims or None, app=app)
    print(f"admin claim {'removed from' if revoke else 'granted to'} {uid}; the user must refresh their ID token")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m app.annotation_admin")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("audit")
    migrate = commands.add_parser("migrate-list-fields", help="Wrap legacy scalar fields; dry-run unless --apply")
    migrate.add_argument("--apply", action="store_true", help="Apply compare-and-set updates")
    add_confirm_prod(migrate)
    ensure_indexes = commands.add_parser("ensure-indexes")
    ensure_indexes.add_argument(
        "--replace-non-unique", action="store_true",
        help="Replace existing non-unique catalog indexes; run during a maintenance window",
    )
    add_confirm_prod(ensure_indexes)
    deduplicate = commands.add_parser(
        "deduplicate-catalog",
        help="Archive duplicate catalog rows, keep canonical rows, and enforce unique indexes",
    )
    add_confirm_prod(deduplicate)
    admin = commands.add_parser("set-admin")
    admin.add_argument("uid")
    admin.add_argument("--revoke", action="store_true")
    users = commands.add_parser("list-users", help="Read Firebase users and their verified admin claims")
    users.add_argument("--admins-only", action="store_true", help="Show only users with admin=true")
    args = parser.parse_args()
    print_banner()
    if args.command == "audit":
        return asyncio.run(_audit())
    if args.command == "migrate-list-fields":
        if args.apply:
            require_prod_confirmation(args.confirm_prod, "migrate annotation list fields")
        return asyncio.run(_migrate_list_fields(args.apply))
    if args.command == "ensure-indexes":
        require_prod_confirmation(args.confirm_prod, "change catalog indexes")
        return asyncio.run(_ensure_indexes(args.replace_non_unique))
    if args.command == "deduplicate-catalog":
        require_prod_confirmation(args.confirm_prod, "deduplicate the catalog")
        return asyncio.run(_deduplicate_catalog())
    if args.command == "list-users":
        return _list_users(args.admins_only)
    return _set_admin(args.uid, args.revoke)


if __name__ == "__main__":
    sys.exit(main())