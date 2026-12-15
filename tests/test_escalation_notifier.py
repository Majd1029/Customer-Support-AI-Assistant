"""tests/test_escalation_notifier.py — escalation email to the support team."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

from file_preparation.escalation.handler import EscalationDecision
from file_preparation.escalation.notifier import notify_escalation

ENV = {
    "SUPPORT_ESCALATION_EMAIL": "support@sunandsun.test",
    "SMTP_HOST": "smtp.test", "SMTP_PORT": "587",
    "SMTP_USER": "bot@sunandsun.test", "SMTP_PASSWORD": "pw",
}
DECISION = EscalationDecision(True, "no_answer", "msg", "post_generation")


def _send(question="Where is order 42?", env=ENV):
    smtp = MagicMock()
    with patch("smtplib.SMTP") as cls:
        cls.return_value.__enter__.return_value = smtp
        ok = notify_escalation(DECISION, question, env=env)
    return ok, smtp, cls


def test_sends_email_to_configured_address():
    ok, smtp, _ = _send()
    assert ok is True
    smtp.send_message.assert_called_once()
    assert smtp.send_message.call_args[0][0]["To"] == "support@sunandsun.test"


def test_subject_and_body_include_reason_and_question():
    _, smtp, _ = _send()
    msg = smtp.send_message.call_args[0][0]
    assert "no_answer" in msg["Subject"]
    assert "Where is order 42?" in msg.get_content()


def test_turkish_text_is_utf8():
    _, smtp, _ = _send("Müşteri şikayeti: ığ")
    assert "Müşteri şikayeti: ığ" in smtp.send_message.call_args[0][0].get_content()


def test_missing_config_returns_false_without_raising():
    ok, _, cls = _send(env={})
    assert ok is False
    cls.assert_not_called()


def test_smtp_error_returns_false():
    with patch("smtplib.SMTP", side_effect=OSError("down")):
        assert notify_escalation(DECISION, "q", env=ENV) is False
