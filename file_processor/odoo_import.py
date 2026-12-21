"""
odoo_import.py — turn chosen Odoo records into documents for the knowledge base.

Read-only by construction: only the record types and fields listed in SOURCES are
requested, and only the calls in _READ_METHODS can be made. Every signed-in user
can ask about what is imported, so HR, accounting, bank and user records are not
listed, and secrets typed into free text are removed.
"""
from __future__ import annotations

import re
import xmlrpc.client
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Callable

# (model, method, args, kwargs) -> result
Execute = Callable[[str, str, list, dict], object]

_READ_METHODS = frozenset({"fields_get", "search_count", "search_read"})
_PAGE_SIZE = 200          # records per request, and per document
_FILE_PREFIX = "Odoo - "


class OdooError(RuntimeError):
    """Odoo could not be reached, or refused a read."""


class ModelMissing(OdooError):
    """The record type's module is not installed."""


@dataclass(frozen=True)
class Source:
    title: str
    model: str
    fields: tuple[tuple[str, str], ...]   # (Odoo field, label); "name" is the heading


SOURCES = (
    Source("Products", "product.template", (
        ("categ_id", "Category"), ("list_price", "Sales price"), ("description_sale", "Description"))),
    Source("Sales orders", "sale.order", (
        ("partner_id", "Customer"), ("date_order", "Date"), ("state", "Status"),
        ("amount_total", "Total"), ("currency_id", "Currency"), ("user_id", "Salesperson"))),
    Source("Contacts", "res.partner", (
        ("is_company", "Company"), ("parent_id", "Works at"), ("function", "Job title"),
        ("email", "Email"), ("phone", "Phone"), ("city", "City"), ("country_id", "Country"))),
    Source("Projects", "project.project", (
        ("partner_id", "Customer"), ("user_id", "Manager"), ("description", "Description"))),
    Source("Tasks", "project.task", (
        ("project_id", "Project"), ("stage_id", "Stage"), ("date_deadline", "Deadline"),
        ("description", "Description"))),
    Source("Helpdesk tickets", "helpdesk.ticket", (
        ("partner_id", "Customer"), ("stage_id", "Stage"), ("user_id", "Assigned to"),
        ("description", "Description"))),
)


# ── Free text ────────────────────────────────────────────────────────────────
_SECRETS = (
    re.compile(r"(?i)\b(?:password|passwd|pwd|parola|şifre|sifre|api[ _-]?key|token)\b\s*[:=]\s*\S+"),
    re.compile(r"\bTR\d{2}(?: ?\d){22}\b"),                 # IBAN
    re.compile(r"\b(?:\d[ -]?){15}\d\b"),                   # payment card
    re.compile(r"(?<!\d)[1-9]\d{10}(?!\d)"),                # Turkish ID number; phones start with 0
)


class _Text(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


def clean_text(value: str) -> str:
    """Plain, single-line text with anything that looks like a secret removed."""
    reader = _Text()
    reader.feed(value)
    reader.close()
    text = " ".join(" ".join(reader.parts).split())
    for pattern in _SECRETS:
        text = pattern.sub("[removed]", text)
    return text


# ── Reading ──────────────────────────────────────────────────────────────────
def require_read_only(method: str) -> None:
    if method not in _READ_METHODS:
        raise OdooError(f"'{method}' is not a read method")


def connect(url: str, database: str, user: str, api_key: str) -> Execute:
    """Sign in over Odoo's external API and return a read-only call function."""
    if not url.lower().startswith("https://"):
        raise OdooError("ODOO_URL must start with https://, or the key would travel unencrypted")
    base = url.rstrip("/")
    try:
        uid = xmlrpc.client.ServerProxy(f"{base}/xmlrpc/2/common").authenticate(database, user, api_key, {})
    except (OSError, xmlrpc.client.Error) as exc:
        raise OdooError(f"could not reach Odoo: {type(exc).__name__}") from exc
    if not uid:
        raise OdooError("Odoo refused the sign-in: check the database name, user and API key")
    models = xmlrpc.client.ServerProxy(f"{base}/xmlrpc/2/object")

    def execute(model: str, method: str, args: list, kwargs: dict) -> object:
        require_read_only(method)
        try:
            return models.execute_kw(database, uid, api_key, model, method, args, kwargs)
        except xmlrpc.client.Fault as fault:
            reason = fault.faultString.strip().splitlines()[-1]
            if "doesn't exist" in reason or "does not exist" in reason:
                raise ModelMissing(model) from fault
            raise OdooError(f"{model}: {reason}") from fault
        except (OSError, xmlrpc.client.Error) as exc:
            raise OdooError(f"{model}: {type(exc).__name__}") from exc

    return execute


def count_records(execute: Execute) -> dict[str, int]:
    """How many records each installed source holds; reads no record."""
    counts = {}
    for source in SOURCES:
        try:
            counts[source.title] = int(execute(source.model, "search_count", [[]], {}))
        except ModelMissing:
            continue
    return counts


def _records(execute: Execute, source: Source):
    # Versions differ, so ask only for the listed fields this Odoo actually has.
    existing = execute(source.model, "fields_get", [], {"attributes": ["type"]})
    wanted = ["name", *(field for field, _ in source.fields if field in existing)]
    offset = 0
    while True:
        page = execute(source.model, "search_read", [[]],
                       {"fields": wanted, "offset": offset, "limit": _PAGE_SIZE, "order": "id"})
        if page:
            yield page
        if len(page) < _PAGE_SIZE:
            return
        offset += _PAGE_SIZE


def _format(value: object) -> str:
    if value is None or value is False or value == "":
        return ""
    if value is True:
        return "yes"
    if isinstance(value, (list, tuple)):          # a linked record arrives as [id, name]
        return clean_text(str(value[1])) if len(value) == 2 else ""
    return clean_text(value) if isinstance(value, str) else str(value)


def _section(source: Source, record: dict) -> str:
    lines = [f"## {_format(record.get('name')) or 'Unnamed'}", f"Odoo record type: {source.title}"]
    for field, label in source.fields:
        value = _format(record.get(field))
        if value:
            lines.append(f"- {label}: {value}")
    return "\n".join(lines)


def build_documents(execute: Execute) -> dict[str, str]:
    """File name → text. Any refused read raises, so a partial result is never loaded."""
    documents = {}
    for source in SOURCES:
        try:
            for number, page in enumerate(_records(execute, source), start=1):
                body = "\n\n".join(_section(source, record) for record in page)
                documents[f"{_FILE_PREFIX}{source.title} {number:03d}.md"] = f"# Odoo: {source.title}\n\n{body}\n"
        except ModelMissing:
            continue
    return documents


def write_documents(folder: Path, documents: dict[str, str]) -> None:
    """Replace the previous run's files; other files in the folder are left alone."""
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob(f"{_FILE_PREFIX}*.md"):
        old.unlink()
    for name, text in documents.items():
        (folder / name).write_text(text, encoding="utf-8")
