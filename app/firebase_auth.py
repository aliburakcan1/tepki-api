"""Firebase ID-token authentication for the annotation API (independent of the legacy admin JWT)."""
import logging
import threading
from dataclasses import dataclass
from typing import Optional

from fastapi import Depends, HTTPException, status
from fastapi.concurrency import run_in_threadpool
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config import settings

logger = logging.getLogger(__name__)

_bearer = HTTPBearer(auto_error=False)
_APP_NAME = "tepki-annotations"
_lock = threading.Lock()
_app = None


@dataclass(frozen=True)
class FirebaseUser:
    uid: str
    is_admin: bool


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


def service_account_credential():
    """Build an explicit environment credential, or leave ADC selection to the caller."""
    from firebase_admin import credentials

    email = (settings.firebase_client_email or "").strip()
    key = settings.firebase_private_key.get_secret_value() if settings.firebase_private_key else ""
    if not email and not key:
        return None
    project = (settings.firebase_project_id or "").strip()
    if not email or not key or not project:
        raise ValueError(
            "FIREBASE_PROJECT_ID, FIREBASE_CLIENT_EMAIL and FIREBASE_PRIVATE_KEY must be configured together"
        )
    try:
        return credentials.Certificate({
            "type": "service_account",
            "project_id": project,
            "client_email": email,
            "private_key": key.replace("\\n", "\n"),
            "token_uri": "https://oauth2.googleapis.com/token",
        })
    except ValueError:
        raise ValueError("FIREBASE_PRIVATE_KEY is not a valid service-account private key") from None


def _build_credential():
    """Return Application Default Credentials when available.

    ID-token verification only needs Google's public certificates, so without ADC an
    anonymous credential is used and that mode is logged. Revocation checks need ADC.
    """
    import google.auth
    from google.auth.credentials import AnonymousCredentials
    from google.auth.exceptions import DefaultCredentialsError
    from firebase_admin import credentials

    explicit = service_account_credential()
    if explicit is not None:
        logger.info("Firebase auth: using environment service-account credentials")
        return explicit

    try:
        google.auth.default()
        logger.info("Firebase auth: using Application Default Credentials")
        return credentials.ApplicationDefault()
    except DefaultCredentialsError:
        if settings.firebase_check_revoked:
            raise RuntimeError(
                "FIREBASE_CHECK_REVOKED=true requires service-account environment variables "
                "or Application Default Credentials (GOOGLE_APPLICATION_CREDENTIALS)"
            )
        logger.warning(
            "Firebase auth: no Application Default Credentials; verifying ID-token "
            "signatures with public certificates only (revocation is not checked)"
        )

        class _Anonymous(credentials.Base):
            def get_credential(self):
                return AnonymousCredentials()

        return _Anonymous()


def get_firebase_app():
    global _app
    if _app is not None:
        return _app
    project_id = (settings.firebase_project_id or "").strip()
    if not project_id:
        logger.error("Annotation API called but FIREBASE_PROJECT_ID is not configured")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Sign-in is not configured on the server (FIREBASE_PROJECT_ID is missing)",
        )
    with _lock:
        if _app is None:
            import firebase_admin
            try:
                _app = firebase_admin.initialize_app(
                    _build_credential(), options={"projectId": project_id}, name=_APP_NAME,
                )
            except Exception as exc:
                logger.exception("Firebase Admin initialization failed")
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Sign-in verification is not available on the server",
                ) from exc
    return _app



async def verify_firebase_token(token: str) -> FirebaseUser:
    from firebase_admin import auth
    from firebase_admin.exceptions import FirebaseError

    app = get_firebase_app()
    try:
        claims = await run_in_threadpool(
            auth.verify_id_token, token, app, settings.firebase_check_revoked,
        )
    except auth.ExpiredIdTokenError:
        raise _unauthorized("Sign-in has expired; sign in again")
    except auth.RevokedIdTokenError:
        raise _unauthorized("Sign-in was revoked; sign in again")
    except auth.UserDisabledError:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="This account is disabled")
    except auth.UserNotFoundError:
        raise _unauthorized("This account no longer exists")
    except auth.CertificateFetchError as exc:
        logger.error("Firebase certificate fetch failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Sign-in verification is temporarily unavailable",
        ) from exc
    except (auth.InvalidIdTokenError, ValueError) as exc:
        logger.info("Rejected Firebase ID token: %s", type(exc).__name__)
        raise _unauthorized("Invalid sign-in token")
    except FirebaseError as exc:
        logger.exception("Firebase account verification failed")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Sign-in verification is temporarily unavailable",
        ) from exc
    uid = claims.get("uid") or claims.get("sub")
    if not isinstance(uid, str) or not uid:
        raise _unauthorized("Invalid sign-in token")
    return FirebaseUser(uid=uid, is_admin=claims.get("admin") is True)


async def get_firebase_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer),
) -> FirebaseUser:
    if credentials is None or credentials.scheme.lower() != "bearer" or not credentials.credentials:
        raise _unauthorized("Sign-in required")
    return await verify_firebase_token(credentials.credentials)


async def require_admin(user: FirebaseUser = Depends(get_firebase_user)) -> FirebaseUser:
    if not user.is_admin:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Administrator access required")
    return user