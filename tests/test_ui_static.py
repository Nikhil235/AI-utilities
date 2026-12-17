import re
from pathlib import Path

from app.main import app

STATIC_DIR = Path(__file__).resolve().parent.parent / "app" / "static"


def _registered_paths() -> set[str]:
    schema = app.openapi()
    return {str(path) for path in schema.get("paths", {})}


def test_ui_references_only_registered_api_endpoints() -> None:
    js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    referenced = set(re.findall(r"(?:path|fetchUrl)\s*[:=]\s*'([^']+)'", js))
    referenced.update(re.findall(r"fetch\('(/[^']*)'", js))
    assert referenced, "Expected the UI to reference API endpoints"
    missing = referenced - _registered_paths()
    assert not missing, f"UI references unregistered endpoints: {sorted(missing)}"


def test_ui_dom_ids_used_by_script_exist_in_markup() -> None:
    js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    referenced_ids = set(re.findall(r"\$\('([A-Za-z0-9_-]+)'\)", js))
    html_ids = set(re.findall(r'id="([A-Za-z0-9_-]+)"', html))
    assert referenced_ids
    missing = referenced_ids - html_ids
    assert not missing, f"app.js references missing element ids: {sorted(missing)}"


def test_ui_sends_api_key_header_and_avoids_inline_handlers() -> None:
    js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    assert "Authorization" in js
    assert 'id="apiKeyInput"' in html
    assert not re.search(r"\son(?:click|change|input|submit)=", html)


def test_ui_escapes_dynamic_values_in_rendered_html() -> None:
    js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    assert "function esc(" in js
    assert "esc(data.summary)" in js
    assert "esc(data.translated_text)" in js
