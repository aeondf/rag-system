import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from rag_eval.corpus import load_corpus

ATTENTION = {
    "slug": "1706.03762",
    "title": "Attention Is All You Need",
    "language": "en",
    "path": "raw/arxiv/1706.03762v7.pdf",
    "source_url": "https://arxiv.org/abs/1706.03762v7",
}


def write_manifest(tmp_path: Path, *documents: dict[str, str]) -> Path:
    manifest = tmp_path / "corpus.json"
    manifest.write_text(json.dumps(documents), encoding="utf-8")
    return manifest


def test_document_ids_are_stable_and_unique(tmp_path: Path) -> None:
    manifest = write_manifest(tmp_path, ATTENTION, ATTENTION | {"slug": "1810.04805"})

    first = [document.document_id for document in load_corpus(manifest)]
    second = [document.document_id for document in load_corpus(manifest)]

    assert first == second
    assert first[0] != first[1]


def test_unknown_language_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        load_corpus(write_manifest(tmp_path, ATTENTION | {"language": "fr"}))
