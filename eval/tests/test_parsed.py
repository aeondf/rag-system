from pathlib import Path

from rag_eval.parsed import load_pages, save_pages
from rag_eval.parsers import Page


def test_footnote_markup_is_removed_and_the_rest_survives(tmp_path: Path) -> None:
    text = '<small><span class="note" style="color:#6b7280"><sup>5</sup>Text</span></small>'
    save_pages(tmp_path / "doc.json", [Page(number=3, text=text)])

    assert load_pages(tmp_path / "doc.json") == [Page(number=3, text="<sup>5</sup>Text")]
