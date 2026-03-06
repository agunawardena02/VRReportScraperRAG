import os
from typing import Optional


def get_api_key() -> Optional[str]:
    """
    Return Gemini/Google API key from:
    1) Environment variables (local dev, CI)
    2) Streamlit Secrets (Streamlit Community Cloud)
    """
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if api_key:
        return api_key

    try:
        import streamlit as st  # type: ignore

        api_key = st.secrets.get("GEMINI_API_KEY") or st.secrets.get("GOOGLE_API_KEY")
        if api_key:
            # Some libs only read env vars; make this work seamlessly.
            os.environ.setdefault("GEMINI_API_KEY", api_key)
            return api_key
    except Exception:
        pass

    return None


def require_api_key() -> str:
    api_key = get_api_key()
    if not api_key:
        raise RuntimeError(
            "Missing API key. Set GEMINI_API_KEY (or GOOGLE_API_KEY). "
            "If hosted on Streamlit Cloud: App settings → Secrets."
        )
    return api_key

