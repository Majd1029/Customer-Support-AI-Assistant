"""
escalation/notifier.py — email the support team when a conversation is escalated.

Never raises: a failed email must not break the chat stream.
"""
from __future__ import annotations

import os
import smtplib
from email.message import EmailMessage
from typing import Mapping, Optional

from loguru import logger

_REQUIRED = ("SUPPORT_ESCALATION_EMAIL", "SMTP_HOST", "SMTP_PORT", "SMTP_USER", "SMTP_PASSWORD")


def notify_escalation(
    decision,
    question: str,
    user: Optional[str] = None,
    env: Mapping[str, str] | None = None,
) -> bool:
    env = os.environ if env is None else env
    cfg = {k: (env.get(k) or "").strip() for k in _REQUIRED}
    if not all(cfg.values()):
        logger.warning("[ESCALATION] email not sent: SMTP/support address not configured")
        return False
    try:
        msg = EmailMessage()
        msg["Subject"] = f"[Support escalation] {decision.reason}"
        msg["From"] = cfg["SMTP_USER"]
        msg["To"] = cfg["SUPPORT_ESCALATION_EMAIL"]
        msg.set_content(
            f"Reason: {decision.reason}\nTrigger: {decision.trigger}\n"
            f"User: {user or 'unknown'}\n\nQuestion:\n{question}\n",
            charset="utf-8",
        )
        with smtplib.SMTP(cfg["SMTP_HOST"], int(cfg["SMTP_PORT"]), timeout=15) as smtp:
            smtp.starttls()
            smtp.login(cfg["SMTP_USER"], cfg["SMTP_PASSWORD"])
            smtp.send_message(msg)
        return True
    except Exception as exc:
        logger.warning(f"[ESCALATION] email failed: {type(exc).__name__}")
        return False
