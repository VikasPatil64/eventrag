from unittest.mock import MagicMock

import requests
from streamlit.testing.v1 import AppTest


def test_streamlit_app_renders_cleanly(monkeypatch):
    fake_resp = MagicMock()
    fake_resp.ok = True
    fake_resp.json.return_value = {"documents": [{"source_id": "demo.pdf", "chunk_count": 4}]}
    fake_resp.raise_for_status.return_value = None
    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: fake_resp)

    at = AppTest.from_file("streamlit_app.py")
    at.run(timeout=10)

    assert not at.exception
    assert any("Document QA" in t.value for t in at.title)
    assert len(at.multiselect) == 1
    assert at.multiselect[0].options == ["demo.pdf"]
