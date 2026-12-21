import json
from types import SimpleNamespace
from unittest.mock import Mock

import firebase_admin
import pytest
from firebase_admin import auth
from google.auth.exceptions import DefaultCredentialsError

from app import annotation_admin


@pytest.mark.parametrize("admins_only,expected", [(False, ["member", "admin", "string"]), (True, ["admin"])])
def test_list_users_reads_all_pages_and_only_exposes_directory_fields(monkeypatch, capsys, admins_only, expected):
    app = object()
    monkeypatch.setattr(annotation_admin, "_firebase_cli_app", lambda: app)
    pages = [
        [SimpleNamespace(uid="member", email="member@example.test", display_name=None, disabled=False, custom_claims={})],
        [SimpleNamespace(uid="admin", email="admin@example.test", display_name="Admin", disabled=True, custom_claims={"admin": True}),
         SimpleNamespace(uid="string", email=None, display_name=None, disabled=False, custom_claims={"admin": "true"})],
    ]
    page = SimpleNamespace(iterate_all=lambda: (user for batch in pages for user in batch))
    listing = Mock(return_value=page)
    cleanup = Mock()
    monkeypatch.setattr(auth, "list_users", listing)
    monkeypatch.setattr(firebase_admin, "delete_app", cleanup)
    assert annotation_admin._list_users(admins_only) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["total_users"] == 3 and result["admin_users"] == 1
    assert [user["uid"] for user in result["users"]] == expected
    assert all(set(user) == {"uid", "email", "display_name", "disabled", "is_admin"} for user in result["users"])
    listing.assert_called_once_with(max_results=1000, app=app)
    cleanup.assert_called_once_with(app)


def test_list_users_reports_missing_credentials_without_a_success_response(monkeypatch, capsys):
    def missing():
        raise DefaultCredentialsError("Missing credentials")

    monkeypatch.setattr(annotation_admin, "_firebase_cli_app", missing)
    assert annotation_admin._list_users(False) == 1
    output = capsys.readouterr()
    assert not output.out
    assert "GOOGLE_APPLICATION_CREDENTIALS" in output.err


def test_list_users_cleans_up_and_reports_permission_errors(monkeypatch, capsys):
    app = object()
    monkeypatch.setattr(annotation_admin, "_firebase_cli_app", lambda: app)
    monkeypatch.setattr(auth, "list_users", Mock(side_effect=auth.InsufficientPermissionError("Permission denied", None, None)))
    cleanup = Mock()
    monkeypatch.setattr(firebase_admin, "delete_app", cleanup)
    assert annotation_admin._list_users(False) == 1
    output = capsys.readouterr()
    assert not output.out and "permissions" in output.err
    cleanup.assert_called_once_with(app)
