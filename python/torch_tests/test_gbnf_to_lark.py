import pytest
from llguidance import grammar_from
from llguidance.gbnf_to_lark import GbnfToLarkError, gbnf_to_lark


@pytest.mark.parametrize("prefix", ['root ::= "text', "root ::= [a-z"])
def test_incomplete_escape_reports_source_position(prefix: str) -> None:
    grammar = prefix + "\\"
    with pytest.raises(GbnfToLarkError, match="Incomplete escape sequence") as exc_info:
        gbnf_to_lark(grammar)
    assert exc_info.value.pos.pos == len(grammar) - 1


@pytest.mark.parametrize("prefix", ['root ::= "text', "root ::= [a-z"])
def test_grammar_from_reports_incomplete_escape(prefix: str) -> None:
    with pytest.raises(ValueError, match="Incomplete escape sequence.*line 1"):
        grammar_from("gbnf", prefix + "\\")
