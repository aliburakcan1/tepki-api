from typing import ClassVar, Dict, Literal, Optional

from pydantic import ConfigDict, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings

AppEnv = Literal["prod", "dev"]


class Settings(BaseSettings):
    model_config = ConfigDict(env_file=".env", extra="ignore")

    # The database name is the only isolation boundary between environments.
    ENV_DATABASES: ClassVar[Dict[str, str]] = {"prod": "reaction", "dev": "reaction-dev"}

    # Required: a missing APP_ENV must fail instead of silently picking an environment.
    app_env: AppEnv

    # Database - MongoDB Atlas
    atlas_username: str
    atlas_password: str
    atlas_database: Optional[str] = None
    atlas_cluster_address: str

    # MongoDB Collections (identical names in every environment)
    mongo_tweet_collection: str = "tweet"
    mongo_annotation_collection: str = "annotation"
    mongo_overview_collection: str = "overview"

    # Qdrant Cloud Inference. Each environment owns its own served alias
    # (tepki-videos-<env>) and keeps it in sync with its own database.
    qdrant_api_key: Optional[str] = None
    qdrant_cluster_endpoint: Optional[str] = None
    qdrant_collection: Optional[str] = None
    qdrant_schema_version: int = Field(default=1, ge=1)
    qdrant_timeout_seconds: int = Field(default=60, ge=1)
    qdrant_batch_size: int = Field(default=64, ge=1)
    qdrant_sync_enabled: bool = True
    qdrant_sync_mode: Literal["change_stream", "poll"] = "change_stream"
    qdrant_sync_interval_seconds: int = Field(default=60, ge=1)
    qdrant_full_reconcile_interval_seconds: int = Field(default=86400, ge=60)
    search_max_candidates: int = Field(default=10000, ge=1)
    random_recent_probability: float = Field(default=0.7, ge=0, le=1)
    random_recent_days: int = Field(default=30, ge=1, le=3650)

    # Tweet deletion checker
    tweet_deletion_checker_enabled: Optional[bool] = None
    deletion_check_interval_seconds: float = Field(default=3.0, gt=0)
    deletion_check_new_tweet_seconds: int = Field(default=7 * 86400, ge=0)
    deletion_check_new_interval_seconds: int = Field(default=86400, ge=60)
    deletion_check_visible_interval_seconds: int = Field(default=7 * 86400, ge=60)
    deletion_check_hidden_interval_seconds: int = Field(default=30 * 86400, ge=60)
    deletion_check_deleted_interval_seconds: int = Field(default=30 * 86400, ge=60)
    deletion_check_candidate_interval_seconds: int = Field(default=3600, ge=60)
    deletion_check_error_base_seconds: int = Field(default=3600, ge=60)
    deletion_check_error_max_seconds: int = Field(default=86400, ge=60)
    deletion_check_rate_limit_pause_seconds: int = Field(default=900, ge=1)

    # Rate limiting (in-memory)
    rate_limit_calls: int = Field(default=100, ge=1)
    rate_limit_period: int = Field(default=60, ge=1)
    visitor_identity_secret: Optional[SecretStr] = Field(default=None, min_length=32)
    # Only verified ingress IPs/CIDRs may supply X-Forwarded-For.
    # Authenticated web visitor headers do not require trusting web egress.
    forwarded_allow_ips: str = "127.0.0.1"

    # New Relic
    new_relic_license_key: Optional[str] = None
    new_relic_environment: Optional[str] = None
    new_relic_app_name: Optional[str] = "Tepki SVC"

    # Annotation contributions (Firebase-authenticated)
    firebase_project_id: Optional[str] = None
    firebase_client_email: Optional[str] = None
    firebase_private_key: Optional[SecretStr] = None
    firebase_check_revoked: bool = True
    x_api_bearer_token: Optional[str] = None
    x_api_timeout_seconds: float = Field(default=10.0, gt=0, le=25)
    annotation_rate_window_seconds: int = Field(default=60, ge=1)
    annotation_rate_limit_resolve: int = Field(default=10, ge=1)
    annotation_rate_limit_save: int = Field(default=30, ge=1)
    annotation_rate_limit_submit: int = Field(default=10, ge=1)
    annotation_rate_limit_review: int = Field(default=60, ge=1)
    annotation_rate_limit_read: int = Field(default=120, ge=1)
    annotation_page_size: int = Field(default=20, ge=1, le=100)

    # Operator-only, read-only credential for `python -m app.dev_snapshot` / `app.env_report`.
    snapshot_source_mongodb_uri: Optional[str] = None

    @model_validator(mode="after")
    def _apply_environment(self):
        env = self.app_env
        expected_db = self.ENV_DATABASES[env]
        configured_db = (self.atlas_database or "").strip()
        if configured_db and configured_db != expected_db:
            raise ValueError(
                f"APP_ENV={env} must use database '{expected_db}', but ATLAS_DATABASE='{configured_db}'"
            )
        self.atlas_database = expected_db
        if env == "prod" and not self.firebase_check_revoked:
            raise ValueError("FIREBASE_CHECK_REVOKED must be true for APP_ENV=prod")

        alias = (self.qdrant_collection or "").strip() or f"tepki-videos-{env}"
        # An alias owned by another environment would let this env overwrite its index.
        if not alias.endswith(f"-{env}"):
            raise ValueError(
                f"APP_ENV={env} must use a Qdrant alias ending in '-{env}', but QDRANT_COLLECTION='{alias}'"
            )
        self.qdrant_collection = alias

        if self.tweet_deletion_checker_enabled is None:
            self.tweet_deletion_checker_enabled = env == "prod"

        self.new_relic_app_name = self.app_name_for_env(self.new_relic_app_name or "Tepki SVC", env)
        self.new_relic_environment = env
        return self

    @staticmethod
    def app_name_for_env(name: str, env: str) -> str:
        base = (name or "").strip()
        if base.endswith(")") and "(" in base:
            base = base[: base.rfind("(")].rstrip()
        return f"{base} ({env})"

    @property
    def qdrant_versioned_collection(self) -> str:
        return f"{self.qdrant_collection}-v{self.qdrant_schema_version}"

    @property
    def mongodb_url(self) -> str:
        """Generate MongoDB Atlas connection string"""
        return f"mongodb+srv://{self.atlas_username}:{self.atlas_password}@{self.atlas_cluster_address}/{self.atlas_database}?retryWrites=true&w=majority"

    def describe(self) -> Dict[str, object]:
        """Non-secret summary printed by operator CLIs and reported by /health."""
        return {
            "app_env": self.app_env,
            "database": self.atlas_database,
            "qdrant_alias": self.qdrant_collection,
            "qdrant_collection": self.qdrant_versioned_collection,
            "qdrant_writer": bool(self.qdrant_sync_enabled),
        }


settings = Settings()
