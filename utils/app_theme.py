"""
The Theme setting in the sidebar of the home page.

Each theme is a full set of Streamlit theme options (base, primary colour, background,
secondary background, text, font).  Changing them at run time re-themes the page
(immediately on Streamlit 1.35; newer releases apply them on the next page load, so the
page is reloaded once).  The choice is written to ``.streamlit/config.toml`` next to the
main script, so it survives a restart.  Every theme sets every option, so switching
never leaves a colour behind from the previous one.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict

import streamlit as st

_CONFIG = Path(__file__).resolve().parent / ".streamlit" / "config.toml"

#: name -> (base, primaryColor, backgroundColor, secondaryBackgroundColor, textColor, font)
THEMES: Dict[str, tuple] = {
    "Light":            ("light", "#FF4B4B", "#FFFFFF", "#F0F2F6", "#31333F", "serif"),
    "Dark":             ("dark",  "#FF4B4B", "#0E1117", "#262730", "#FAFAFA", "serif"),
    "Ocean (dark blue)": ("dark", "#22C1DC", "#0B1A2B", "#132A40", "#E6F1F8", "serif"),
    "Desert (warm)":    ("light", "#C2571A", "#FBF6EE", "#F1E6D3", "#3B2F25", "serif"),
    "Forest (green)":   ("light", "#2E7D4F", "#F6FAF6", "#E3EFE5", "#1F2D24", "serif"),
    "Slate (grey)":     ("dark",  "#7AA2F7", "#1E222A", "#2A2F3A", "#D8DEE9", "serif"),
    "Solarized light":  ("light", "#268BD2", "#FDF6E3", "#EEE8D5", "#586E75", "serif"),
    "High contrast":    ("dark",  "#FFD400", "#000000", "#1A1A1A", "#FFFFFF", "serif"),
    "Paper (print)":    ("light", "#1F4E79", "#FFFFFF", "#F2F2F2", "#000000", "serif"),
}
_KEYS = ("base", "primaryColor", "backgroundColor", "secondaryBackgroundColor",
         "textColor", "font")


def _current_name() -> str:
    """Which named theme the running options correspond to (Light if none matches)."""
    now = tuple(str(st.get_option(f"theme.{k}") or "").lower() for k in _KEYS)
    for name, values in THEMES.items():
        if tuple(v.lower() for v in values) == now:
            return name
    base = str(st.get_option("theme.base") or "light").lower()
    return "Dark" if base == "dark" else "Light"


def _save(values: tuple) -> None:
    """Replace the [theme] section of config.toml, keeping every other section."""
    try:
        text = _CONFIG.read_text(encoding="utf-8") if _CONFIG.exists() else ""
    except OSError:
        return
    text = re.sub(r"^\[theme\][^\[]*", "", text, flags=re.M).rstrip("\n")
    block = "[theme]\n" + "".join(f'{k} = "{v}"\n' for k, v in zip(_KEYS, values))
    text = (text + "\n\n" if text else "") + block
    try:
        _CONFIG.parent.mkdir(parents=True, exist_ok=True)
        _CONFIG.write_text(text, encoding="utf-8")
    except OSError:
        pass


def _apply() -> None:
    values = THEMES[st.session_state["app_theme"]]
    for k, v in zip(_KEYS, values):
        st._config.set_option(f"theme.{k}", v)
    _save(values)
    st.session_state["_app_theme_reload"] = True


def _swatch(values: tuple) -> str:
    _b, primary, bg, sec, text, _f = values
    cells = "".join(f'<span style="display:inline-block;width:22px;height:14px;'
                    f'background:{c};border:1px solid rgba(128,128,128,.5);'
                    f'margin-right:3px;border-radius:3px"></span>'
                    for c in (bg, sec, primary, text))
    return f'<div style="margin:-6px 0 6px 0">{cells}</div>'


def theme_selector() -> None:
    if "app_theme" not in st.session_state or st.session_state["app_theme"] not in THEMES:
        st.session_state["app_theme"] = _current_name()
    st.selectbox("Theme", list(THEMES), key="app_theme", on_change=_apply,
                 help="Applies to the whole application and is remembered after a "
                      "restart. (If you once picked a theme in the ⋮ menu → Settings, "
                      "set that to 'Use system setting' so this choice takes effect.)")
    st.markdown(_swatch(THEMES[st.session_state["app_theme"]]), unsafe_allow_html=True)
    if st.session_state.pop("_app_theme_reload", False):
        import streamlit.components.v1 as components

        components.html("<script>window.parent.location.reload();</script>", height=0)
