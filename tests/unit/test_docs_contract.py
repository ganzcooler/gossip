"""The docs must describe the non-blocking Faktenprüfung contract."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def _entry(text: str, term: str) -> str:
    start = text.index(f"**{term}**:")
    end = text.find("\n\n", start)
    return text[start:end]


def test_readme_documents_the_correction_loop_and_warning_recheck():
    readme = _read("README.md")
    lowered = readme.lower()

    assert "hard gate" not in lowered
    assert "one-repair" not in lowered
    assert "correction loop" in lowered
    assert "at most two" in lowered
    assert "Zitat: ... | Befund: ... | Korrektur: ..." in readme
    assert "review_required" in readme
    assert "fact_check_json" in readme
    assert "FACT_CHECK_PROTOCOL_CHAR_LIMIT" in readme
    assert "200000" in readme
    assert "cached draft" in lowered
    assert "all Beiträge `ready`" in readme
    assert "no `failed`" in lowered


def test_glossary_keeps_faktenpruefung_corrective_and_freigabe_reserved():
    glossary = _read("GLOSSARY.md")

    faktenpruefung = _entry(glossary, "Faktenprüfung")
    assert "corrective" in faktenpruefung.lower()
    assert "without blocking" in faktenpruefung.lower()
    assert "gate" not in faktenpruefung.lower()
    assert "_Avoid_: Fact Check, QA" in faktenpruefung

    freigabe = _entry(glossary, "Freigabe")
    assert "Artefaktprüfung" in freigabe
    assert "Faktenprüfung" in freigabe


def test_glossary_defines_pruefbefund_as_list_and_single_entry():
    glossary = _read("GLOSSARY.md")

    pruefbefund = _entry(glossary, "Prüfbefund")
    assert "list of objections" in pruefbefund
    assert "single entry" in pruefbefund
    assert "Zitat: ... | Befund: ... | Korrektur: ..." in pruefbefund
    assert "empty list means the artifact passed" in pruefbefund


def test_readme_allows_german_domain_terms_and_names_warning_detail():
    readme = _read("README.md")
    normalised = " ".join(readme.split())

    assert "Prompt instructions are English" in normalised
    assert (
        "German domain terms and reader-facing values are allowed"
        in normalised
    )
    assert "Every prompt in the pipeline is English" not in normalised
    assert (
        "German warning prefix plus the underlying error detail" in normalised
    )
    assert "Prüfbefund entries use the exact form" in normalised
