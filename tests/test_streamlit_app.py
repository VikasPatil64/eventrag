from unittest.mock import MagicMock

import requests
from streamlit.testing.v1 import AppTest


def test_streamlit_app_renders_cleanly(monkeypatch):
    def fake_get(url, *args, **kwargs):
        resp = MagicMock()
        resp.ok = True
        resp.raise_for_status.return_value = None
        if url.endswith("/cache/stats"):
            resp.json.return_value = {
                "enabled": True,
                "backend": "memory",
                "hit_rate": 0.5,
                "corpus_version": 2,
            }
        else:
            resp.json.return_value = {"documents": [{"source_id": "demo.pdf", "chunk_count": 4}]}
        return resp

    monkeypatch.setattr(requests, "get", fake_get)

    at = AppTest.from_file("streamlit_app.py")
    at.run(timeout=10)

    assert not at.exception
    assert any("Document QA" in t.value for t in at.title)
    assert len(at.multiselect) == 1
    assert at.multiselect[0].options == ["demo.pdf"]


def test_delete_document_url_encodes_source_id(monkeypatch):
    import streamlit_app

    captured = {}

    def fake_delete(url, timeout):
        captured["url"] = url
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        return resp

    monkeypatch.setattr(requests, "delete", fake_delete)
    streamlit_app._delete_document("my report #1.pdf")
    assert captured["url"].endswith("/documents/my%20report%20%231.pdf")
