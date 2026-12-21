from rag_eval.chunker import (
    Chunk,
    _split_long_tables,
    chunk_by_paragraphs,
    chunk_by_semantics,
    chunk_by_size,
)
from rag_eval.parsers import Page


def test_chunks_overlap_and_do_not_repeat_the_tail() -> None:
    pages = [Page(number=1, text="abcdefghij")]

    chunks = chunk_by_size(pages, size=6, overlap=2)

    assert [chunk.text for chunk in chunks] == ["abcdef", "efghij"]


def test_chunks_keep_page_number_and_skip_blank_pages() -> None:
    pages = [Page(number=1, text="first"), Page(number=2, text=" \n"), Page(number=3, text="third")]

    assert chunk_by_size(pages) == [Chunk("first", 1), Chunk("third", 3)]


def test_paragraphs_are_packed_whole_and_the_last_short_one_repeats() -> None:
    pages = [Page(number=1, text="aaaaaa\n\nbb\n \ncccccc")]

    chunks = chunk_by_paragraphs(pages, size=12, overlap=3)

    assert [chunk.text for chunk in chunks] == ["aaaaaa\n\nbb", "bb\n\ncccccc"]


def test_long_paragraph_stays_whole_with_its_heading() -> None:
    pages = [Page(number=1, text="# T\n\n" + "x" * 50), Page(number=2, text=" \n")]

    chunks = chunk_by_paragraphs(pages, size=10, overlap=3)

    assert chunks == [Chunk("# T\n\n" + "x" * 50, 1)]


def embed_by_topic(texts: list[str]) -> list[list[float]]:
    return [[1.0, 0.0] if "cat" in text else [0.0, 1.0] for text in texts]


def test_semantics_cuts_where_the_topic_changes_and_repeats_the_last_sentence() -> None:
    pages = [Page(number=1, text="A cat sat. The cat ran. Tax is due. Pay the tax.")]

    chunks = chunk_by_semantics(pages, size=30, overlap=13, min_size=5, embed=embed_by_topic)

    assert chunks == [
        Chunk("A cat sat. The cat ran.", 1),
        Chunk("The cat ran. Tax is due. Pay the tax.", 1),
    ]


def test_semantics_keeps_a_table_whole() -> None:
    table = "<table><tr><td>A cat. The cat.</td></tr></table>"
    pages = [Page(number=1, text=f"Tax is due.\n\n{table}\n\nPay the tax."), Page(2, " ")]

    chunks = chunk_by_semantics(pages, size=20, overlap=0, min_size=5, embed=embed_by_topic)

    assert [chunk.text for chunk in chunks] == ["Tax is due.", table, "Pay the tax."]


def test_long_table_is_split_by_rows_with_the_header_repeated() -> None:
    text = "<table><tr><td>H</td></tr><tr><td>1</td></tr><tr><td>2</td></tr></table>"

    assert _split_long_tables(text, limit=40) == (
        "<table><tr><td>H</td></tr><tr><td>1</td></tr></table>\n\n"
        "<table><tr><td>H</td></tr><tr><td>2</td></tr></table>"
    )
