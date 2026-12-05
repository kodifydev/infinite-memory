from __future__ import annotations

import json
from pathlib import Path

import pytest

from infinite_memory.cli import main
from infinite_memory.config import load_config
from infinite_memory.db import MemoryDB
from infinite_memory.embeddings import (
    EmbeddingConfigError,
    LexicalOnlyProvider,
    build_embedding_provider,
)
from infinite_memory.indexer import MemoryIndexer

AZURE_ENV = ("IM_TEST_AZURE_ENDPOINT", "IM_TEST_AZURE_KEY")


def write_config(tmp_path: Path, notes: Path, embedding: list[str]) -> Path:
    cfg = tmp_path / "memory.toml"
    cfg.write_text(
        "\n".join(
            [
                "[watch]",
                f'paths = ["{notes}"]',
                f"db_path = \"{tmp_path / 'index.sqlite'}\"",
                "",
                "[chunking]",
                'strategy = "markdown_blocks"',
                "tokens = 80",
                "overlap = 16",
                "",
                "[embedding]",
                *embedding,
                "",
                "[search]",
                "min_score = 0.0",
            ]
        ),
        encoding="utf-8",
    )
    return cfg


def azure_with_fallback() -> list[str]:
    return [
        'provider = "azure_openai"',
        'deployment = "text-embedding-3-large"',
        f'azure_endpoint_env = "{AZURE_ENV[0]}"',
        f'azure_api_key_env = "{AZURE_ENV[1]}"',
        'fallback = "lexical"',
    ]


def make_notes(tmp_path: Path) -> Path:
    notes = tmp_path / "notes"
    (notes / "wiki").mkdir(parents=True)
    (notes / "wiki" / "coche.md").write_text(
        "# Coche\n\nEl usuario tiene una furgoneta camper de color azul petróleo.\n"
        "La compró en Valencia en primavera.\n",
        encoding="utf-8",
    )
    (notes / "wiki" / "cocina.md").write_text(
        "# Cocina\n\nLe gusta el arroz al horno y el café sin azúcar.\n", encoding="utf-8"
    )
    return notes


def build(cfg: Path) -> tuple[MemoryIndexer, MemoryDB]:
    config = load_config(cfg)
    db = MemoryDB(config.watch.db_path)
    return MemoryIndexer(config, db, build_embedding_provider(config.embedding)), db


def test_provider_none_indexes_and_finds_with_any_word(tmp_path: Path) -> None:
    notes = make_notes(tmp_path)
    indexer, db = build(write_config(tmp_path, notes, ['provider = "none"']))
    try:
        assert indexer.lexical_only and indexer.mode == "lexical"
        stats = indexer.index_all()
        assert stats.indexed == 2 and stats.chunks >= 2
        assert stats.embedded == 0
        assert db.count_vector_rows() == 0
        # Natural-language question: most words are not in the note, and "petroleo" has no accent.
        hits = indexer.search("¿de qué color es la furgoneta del usuario? azul petroleo", max_results=3)
        assert hits, "keyword-only search must match on any word"
        assert hits[0].path.endswith("coche.md")
        assert 0.0 < hits[0].score <= 1.0
    finally:
        db.close()


def test_missing_credentials_fall_back_to_lexical(tmp_path: Path, monkeypatch) -> None:
    for name in AZURE_ENV:
        monkeypatch.delenv(name, raising=False)
    notes = make_notes(tmp_path)
    cfg = write_config(tmp_path, notes, azure_with_fallback())
    provider = build_embedding_provider(load_config(cfg).embedding)
    assert isinstance(provider, LexicalOnlyProvider)
    assert AZURE_ENV[0] in provider.reason and AZURE_ENV[1] in provider.reason

    indexer, db = build(cfg)
    try:
        indexer.index_all()
        hits = indexer.search("arroz al horno", max_results=2)
        assert hits and hits[0].path.endswith("cocina.md")
    finally:
        db.close()


def test_without_fallback_missing_credentials_still_fail(tmp_path: Path, monkeypatch) -> None:
    for name in AZURE_ENV:
        monkeypatch.delenv(name, raising=False)
    notes = make_notes(tmp_path)
    embedding = [line for line in azure_with_fallback() if not line.startswith("fallback")]
    cfg = write_config(tmp_path, notes, embedding)
    with pytest.raises(EmbeddingConfigError):
        build_embedding_provider(load_config(cfg).embedding)


def test_unknown_provider_is_not_hidden_by_the_fallback(tmp_path: Path) -> None:
    notes = make_notes(tmp_path)
    cfg = write_config(tmp_path, notes, ['provider = "azure_opneai"', 'fallback = "lexical"'])
    with pytest.raises(EmbeddingConfigError, match="Unsupported"):
        build_embedding_provider(load_config(cfg).embedding)


def test_invalid_fallback_value_is_rejected(tmp_path: Path) -> None:
    notes = make_notes(tmp_path)
    cfg = write_config(tmp_path, notes, ['provider = "none"', 'fallback = "maybe"'])
    with pytest.raises(ValueError, match="fallback"):
        load_config(cfg)


def test_credentials_arriving_later_embed_everything(tmp_path: Path, monkeypatch) -> None:
    """Lexical index first; once the env vars exist, the next index computes every vector."""
    for name in AZURE_ENV:
        monkeypatch.delenv(name, raising=False)
    notes = make_notes(tmp_path)
    cfg = write_config(tmp_path, notes, azure_with_fallback())
    indexer, db = build(cfg)
    try:
        indexer.index_all()
        assert db.count_vector_rows() == 0
    finally:
        db.close()

    calls: list[int] = []

    def fake_embed(self, texts: list[str]) -> list[list[float]]:
        calls.append(len(texts))
        # Deterministic, distinct unit-ish vectors; the content does not matter here.
        return [[1.0 if i == (len(t) % 8) else 0.0 for i in range(8)] for t in texts]

    monkeypatch.setenv(AZURE_ENV[0], "https://example.invalid")
    monkeypatch.setenv(AZURE_ENV[1], "test-key")
    monkeypatch.setattr(
        "infinite_memory.embeddings.AzureOpenAIEmbeddingProvider.embed", fake_embed
    )
    indexer, db = build(cfg)
    try:
        assert indexer.mode == "hybrid"
        stats = indexer.index_all()
        assert stats.indexed == 2, "a new signature must re-index every file"
        assert stats.embedded == stats.chunks > 0
        assert sum(calls) == stats.chunks
        assert db.count_chunks() == stats.chunks
        # Hybrid search still works (the vector side uses the fake model).
        hits = indexer.search("furgoneta azul", max_results=2)
        assert hits and hits[0].path.endswith("coche.md")
    finally:
        db.close()

    # Credentials removed again: back to keyword-only, vectors dropped, still searchable.
    monkeypatch.delenv(AZURE_ENV[0])
    indexer, db = build(cfg)
    try:
        stats = indexer.index_all()
        assert indexer.mode == "lexical" and stats.indexed == 2
        assert stats.embedded == 0
        assert indexer.search("café azúcar", max_results=1)[0].path.endswith("cocina.md")
    finally:
        db.close()


def test_cli_reports_mode(tmp_path: Path, capsys, monkeypatch) -> None:
    for name in AZURE_ENV:
        monkeypatch.delenv(name, raising=False)
    notes = make_notes(tmp_path)
    cfg = write_config(tmp_path, notes, azure_with_fallback())

    assert main(["--config", str(cfg), "index"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["mode"] == "lexical" and AZURE_ENV[1] in out["lexical_reason"]

    assert main(["--config", str(cfg), "search", "furgoneta camper", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["mode"] == "lexical"
    assert out["results"][0]["path"].endswith("coche.md")

    assert main(["--config", str(cfg), "status"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["mode"] == "lexical" and out["vector_rows"] == 0


def test_status_without_fallback_reports_unavailable(tmp_path: Path, capsys, monkeypatch) -> None:
    for name in AZURE_ENV:
        monkeypatch.delenv(name, raising=False)
    notes = make_notes(tmp_path)
    embedding = [line for line in azure_with_fallback() if not line.startswith("fallback")]
    cfg = write_config(tmp_path, notes, embedding)
    assert main(["--config", str(cfg), "status"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["mode"] == "unavailable"


def test_hybrid_keyword_side_still_requires_every_word(tmp_path: Path) -> None:
    """Backwards compatible: only the keyword-only mode switches to OR."""
    from infinite_memory.db import _build_fts_query

    assert _build_fts_query("azul petroleo") == '"azul" AND "petroleo"'
    assert _build_fts_query("azul petroleo azul", match="any") == '"azul" OR "petroleo"'


def test_keyword_only_scores_survive_words_that_are_everywhere(tmp_path: Path) -> None:
    """A small memory about one topic: the topic word is in most chunks, so its BM25 IDF is ~0.
    The keyword-only score must still rank and score the chunks that contain the words."""
    notes = tmp_path / "notes"
    notes.mkdir()
    lines = [f"- La furgoneta tiene el detalle número {i}." for i in range(8)]
    lines.append("- La furgoneta se llama Tortuga y es azul petróleo.")
    (notes / "furgoneta.md").write_text("# Furgoneta\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
    indexer, db = build(write_config(tmp_path, notes, ['provider = "none"']))
    try:
        indexer.index_all()
        hits = indexer.search("furgoneta Tortuga", max_results=3)
        assert hits and "Tortuga" in hits[0].snippet
        assert hits[0].score >= 0.9, hits[0].score
        # Half of the words: at most half of the score.
        assert all(h.score <= 0.5 for h in hits if "Tortuga" not in h.snippet)
        assert indexer.search("haiku montaña", max_results=3) == []
    finally:
        db.close()
