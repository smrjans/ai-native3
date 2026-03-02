from __future__ import annotations


def test_streamlit_module_imports() -> None:
    import src.ui.streamlit_app as app

    assert hasattr(app, 'main')
