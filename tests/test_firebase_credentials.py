from unittest.mock import Mock

import google.auth
import pytest
from firebase_admin import credentials
from google.auth.exceptions import DefaultCredentialsError
from pydantic import SecretStr

from app.config import settings
from app.firebase_auth import _build_credential, service_account_credential


@pytest.fixture(autouse=True)
def isolate_credentials(monkeypatch):
    monkeypatch.setattr(settings, "firebase_project_id", "test-project")
    monkeypatch.setattr(settings, "firebase_client_email", None)
    monkeypatch.setattr(settings, "firebase_private_key", None)


@pytest.mark.parametrize("key", ["line1\\nline2\\n", "line1\nline2\n"])
def test_environment_credentials_normalize_newlines_and_take_precedence(monkeypatch, key):
    monkeypatch.setattr(settings, "firebase_client_email", "account@test-project.iam.gserviceaccount.com")
    monkeypatch.setattr(settings, "firebase_private_key", SecretStr(key))
    certificate = Mock(return_value=object())
    adc = Mock(side_effect=AssertionError("ADC must not be used"))
    monkeypatch.setattr(credentials, "Certificate", certificate)
    monkeypatch.setattr(google.auth, "default", adc)
    assert _build_credential() is certificate.return_value
    info = certificate.call_args.args[0]
    assert info["private_key"] == "line1\nline2\n"
    assert info["project_id"] == "test-project"
    assert info["token_uri"] == "https://oauth2.googleapis.com/token"
    adc.assert_not_called()


@pytest.mark.parametrize("missing", ["firebase_project_id", "firebase_client_email", "firebase_private_key"])
def test_partial_configuration_fails_explicitly(monkeypatch, missing):
    monkeypatch.setattr(settings, "firebase_client_email", "account@example.test")
    monkeypatch.setattr(settings, "firebase_private_key", SecretStr("invalid"))
    monkeypatch.setattr(settings, missing, None)
    with pytest.raises(ValueError, match="must be configured together"):
        service_account_credential()


def test_invalid_private_key_does_not_expose_secret(monkeypatch):
    monkeypatch.setattr(settings, "firebase_client_email", "account@example.test")
    monkeypatch.setattr(settings, "firebase_private_key", SecretStr("sensitive-invalid-value"))
    with pytest.raises(ValueError) as exc:
        service_account_credential()
    assert "sensitive-invalid-value" not in str(exc.value)
    assert "not a valid" in str(exc.value)


def test_adc_remains_supported(monkeypatch):
    monkeypatch.setattr(google.auth, "default", Mock(return_value=(object(), "test-project")))
    adc = Mock(return_value=object())
    monkeypatch.setattr(credentials, "ApplicationDefault", adc)
    assert _build_credential() is adc.return_value


def test_missing_credentials_do_not_disable_revocation(monkeypatch):
    monkeypatch.setattr(settings, "firebase_check_revoked", True)
    monkeypatch.setattr(google.auth, "default", Mock(side_effect=DefaultCredentialsError("Missing")))
    with pytest.raises(RuntimeError, match="FIREBASE_CHECK_REVOKED=true"):
        _build_credential()
