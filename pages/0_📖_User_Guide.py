"""
User Guide page.

Renders ``docs/USER_GUIDE.md``. The guide is kept as markdown rather than as Python
strings so that there is exactly one copy of it: the same file is read here, published as
a shareable page, and read in a text editor by anyone who never opens the application.

Numbered ``0_`` so the guide sorts to the top of the page list, where somebody looking
for help will actually find it.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import streamlit as st

_ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

GUIDE_PATH = _ROOT / "docs" / "USER_GUIDE.md"

st.set_page_config(page_title="User Guide", page_icon="📖", layout="wide")


def _sections(markdown: str) -> list[tuple[str, str]]:
    """Split on top-level headings so the guide can be navigated, not only scrolled."""
    parts = re.split(r"^## ", markdown, flags=re.MULTILINE)
    sections: list[tuple[str, str]] = []
    if parts and not markdown.lstrip().startswith("## "):
        sections.append(("Overview", parts.pop(0)))
    for part in parts:
        title, _, body = part.partition("\n")
        sections.append((title.strip(), body))
    return sections


def main() -> None:
    st.title("📖 User Guide")

    if not GUIDE_PATH.exists():
        st.error(f"The guide is missing. It should be at {GUIDE_PATH}.")
        return

    markdown = GUIDE_PATH.read_text(encoding="utf-8")
    sections = _sections(markdown)

    with st.sidebar:
        st.markdown("### Contents")
        titles = [title for title, _body in sections]
        chosen = st.radio("Jump to", titles, label_visibility="collapsed")
        st.divider()
        st.download_button(
            "Download the guide (Markdown)", data=markdown,
            file_name="SEISMOLOGY_PLATFORM_USER_GUIDE.md", mime="text/markdown",
        )
        st.caption("The same text is in `docs/USER_GUIDE.md`.")

    show_all = st.toggle("Show the whole guide on one page", value=False,
                         help="Useful for printing or for searching with Ctrl-F.")
    if show_all:
        st.markdown(markdown)
        return

    for title, body in sections:
        if title == chosen:
            if title != "Overview":
                st.markdown(f"## {title}")
            st.markdown(body)
            return


main()
