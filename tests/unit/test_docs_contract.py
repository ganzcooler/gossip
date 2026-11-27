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
