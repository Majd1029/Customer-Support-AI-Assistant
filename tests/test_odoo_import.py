"""tests/test_odoo_import.py - Odoo records become documents; only listed, harmless fields are ever read."""
import pytest

from file_processor import odoo_import as oi


class FakeOdoo:
    """Answers the three read calls the importer is allowed to make."""

    def __init__(self, tables: dict, broken: str = ""):
        self.tables, self.broken, self.calls = tables, broken, []

    def __call__(self, model, method, args, kwargs):
        self.calls.append((model, method, kwargs))
        if model == self.broken:
            raise oi.OdooError("Access denied")
        if model not in self.tables:
            raise oi.ModelMissing(model)
        rows = self.tables[model]
        if method == "fields_get":
            return {key: {} for row in rows for key in row}
        if method == "search_count":
            return len(rows)
        page = rows[kwargs["offset"]: kwargs["offset"] + kwargs["limit"]]
        return [{k: row.get(k, False) for k in ["id", *kwargs["fields"]]} for row in page]


CONTACT = {"id": 1, "name": "Acme Tarım", "is_company": True, "city": "Konya", "parent_id": False,
           "country_id": [224, "Turkey"], "email": "info@acme.test", "vat": "1234567890"}


def test_a_record_becomes_readable_text_with_names_instead_of_ids():
    documents = oi.build_documents(FakeOdoo({"res.partner": [CONTACT]}))
    text = documents["Odoo - Contacts 001.md"]
    assert "## Acme Tarım" in text
    assert "- City: Konya" in text and "- Country: Turkey" in text
    assert "224" not in text and "False" not in text


def test_fields_that_are_not_listed_are_never_requested():
    odoo = FakeOdoo({"res.partner": [CONTACT]})
    oi.build_documents(odoo)
    requested = {f for _, method, kw in odoo.calls if method == "search_read" for f in kw["fields"]}
    assert "vat" not in requested
    assert "1234567890" not in "".join(oi.build_documents(odoo).values())


def test_no_record_type_holds_hr_bank_or_user_data():
    for source in oi.SOURCES:
        assert not source.model.startswith(("hr.", "res.users", "res.partner.bank", "account.", "ir."))


@pytest.mark.parametrize("secret", [
    "password: Abc12345!", "Şifre = gizli99", "parola: x1y2z3", "TR33 0006 1005 1978 6457 8413 26",
    "TC 10000000146", "4111 1111 1111 1111",
])
def test_secrets_typed_into_free_text_are_removed(secret):
    cleaned = oi.clean_text(f"<p>Not: {secret} tamam</p>")
    assert secret.split()[-1] not in cleaned and "[removed]" in cleaned and "tamam" in cleaned


def test_phone_numbers_and_html_are_handled():
    assert oi.clean_text("<p>Ara: <b>05321234567</b></p>") == "Ara: 05321234567"


def test_long_tables_are_paged_and_split_into_several_documents():
    rows = [{"id": i, "name": f"Product {i}"} for i in range(1, 451)]
    documents = oi.build_documents(FakeOdoo({"product.template": rows}))
    assert sorted(documents) == [f"Odoo - Products 00{n}.md" for n in (1, 2, 3)]
    assert "## Product 450" in documents["Odoo - Products 003.md"]


def test_modules_that_are_not_installed_are_skipped():
    assert list(oi.build_documents(FakeOdoo({"res.partner": [CONTACT]}))) == ["Odoo - Contacts 001.md"]


def test_a_refused_read_stops_the_whole_run():
    """Otherwise the missing documents would look deleted and be removed from the assistant."""
    with pytest.raises(oi.OdooError):
        oi.build_documents(FakeOdoo({"res.partner": [CONTACT]}, broken="sale.order"))


def test_counting_reads_no_records():
    odoo = FakeOdoo({"res.partner": [CONTACT]})
    assert oi.count_records(odoo) == {"Contacts": 1}
    assert {method for _, method, _ in odoo.calls} == {"search_count"}


def test_only_read_methods_and_an_encrypted_address_are_accepted():
    with pytest.raises(oi.OdooError, match="https"):
        oi.connect("http://odoo.test", "db", "user", "key")
    with pytest.raises(oi.OdooError, match="read"):
        oi.require_read_only("write")


def test_writing_replaces_only_earlier_odoo_files(tmp_path):
    (tmp_path / "Odoo - Contacts 002.md").write_text("old", encoding="utf-8")
    (tmp_path / "keep.md").write_text("mine", encoding="utf-8")
    oi.write_documents(tmp_path, {"Odoo - Contacts 001.md": "new"})
    assert sorted(p.name for p in tmp_path.iterdir()) == ["Odoo - Contacts 001.md", "keep.md"]
