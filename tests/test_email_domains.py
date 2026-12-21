"""tests/test_email_domains.py - a deployment can limit accounts to its own email domains."""
import uuid

import pytest

from file_processor import auth_manager as am

DOMAINS = "sunandsun.com.tr, sundanismanlik.net"


def _name() -> str:
    return f"dm_{uuid.uuid4().hex[:8]}"


@pytest.fixture
def limited(monkeypatch):
    monkeypatch.setenv("ALLOWED_EMAIL_DOMAINS", DOMAINS)


@pytest.mark.parametrize("domain", ["sunandsun.com.tr", "sundanismanlik.net", "SunAndSun.com.tr"])
def test_company_addresses_can_have_an_account_and_sign_in(limited, domain):
    name = _name()
    user, err = am.create_staff_user(name, "pass1234", f"{name}@{domain}")
    assert err is None and user
    assert am.login_user(f"{name}@{domain}", "pass1234")[1] is None


def test_a_username_alone_cannot_sign_in(limited):
    name = _name()
    am.create_staff_user(name, "pass1234", f"{name}@sunandsun.com.tr")
    user, err = am.login_user(name, "pass1234")
    assert user is None and "full company email" in err


@pytest.mark.parametrize("email", [
    "", "x@gmail.com", "x@sunandsun.com.tr.evil.com", "x@evilsunandsun.com.tr", "sunandsun.com.tr",
])
def test_other_addresses_cannot_be_given_an_account(limited, email):
    user, err = am.create_staff_user(_name(), "pass1234", email and f"{_name()}{email}" if "@" in email else email)
    assert user is None and "company email" in err


def test_an_older_account_outside_the_domains_cannot_sign_in(monkeypatch):
    monkeypatch.delenv("ALLOWED_EMAIL_DOMAINS", raising=False)
    name = _name()
    am.create_staff_user(name, "pass1234", f"{name}@gmail.com")
    monkeypatch.setenv("ALLOWED_EMAIL_DOMAINS", DOMAINS)
    user, err = am.login_user(f"{name}@gmail.com", "pass1234")
    assert user is None and "company email" in err


def test_google_sign_in_follows_the_same_rule(limited):
    assert am.get_or_create_google_user("g-out", "out@gmail.com", "Out") is None


def test_without_the_setting_any_address_is_accepted(monkeypatch):
    monkeypatch.delenv("ALLOWED_EMAIL_DOMAINS", raising=False)
    name = _name()
    assert am.create_staff_user(name, "pass1234", f"{name}@gmail.com")[1] is None
