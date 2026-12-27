import io
import sys
from pathlib import Path
from typing import Any

import pytest

from llguidance import cli, gbnf_to_lark


@pytest.fixture(autouse=True)
def cp1252_files(monkeypatch: pytest.MonkeyPatch) -> None:
    """Open files as cp1252 by default, as Windows does before Python 3.15."""

    def legacy_open(file: Any, mode: str = "r", encoding: str = "cp1252") -> Any:
        return open(file, mode, encoding=encoding)

    monkeypatch.setattr(cli, "open", legacy_open, raising=False)
    monkeypatch.setattr(gbnf_to_lark, "open", legacy_open, raising=False)


def test_cli_with_a_legacy_encoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    grammar = tmp_path / "grammar.lark"
    grammar.write_text('start: "café"', encoding="utf-8")
    text = tmp_path / "text.txt"
    text.write_text("café", encoding="utf-8")
    tokenizer = "unsloth/Meta-Llama-3.1-8B-Instruct"
    args = ["--tokenizer", tokenizer, "--lark", str(grammar), "--text", str(text)]
    output = io.BytesIO()
    monkeypatch.setattr(sys, "argv", ["cli.py", *args])
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(output, encoding="cp1252"))

    cli.main()

    sys.stdout.flush()
    printed = output.getvalue().decode("utf-8")
    assert "é⟧" in printed
    assert "Token not in mask" not in printed


def test_gbnf_to_lark_with_a_legacy_encoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    grammar = tmp_path / "grammar.gbnf"
    grammar.write_text('root ::= "あ"', encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["gbnf_to_lark.py", str(grammar)])

    gbnf_to_lark.main()

    assert "あ" in grammar.with_suffix(".lark").read_text(encoding="utf-8")
