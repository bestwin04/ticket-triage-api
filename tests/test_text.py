import pytest
from triage.text import clean_text, detect_priority


def test_lowercases_and_collapses_ws():
    assert clean_text("  Hello    WORLD \n") == "hello world"

def test_strips_url_email_numbers():
    out = clean_text("see https://x.io/a mail me a@b.com order 123456789 ok")
    assert "http" not in out and "@" not in out and "123456789" not in out

def test_keeps_short_numbers():
    assert "500" in clean_text("error 500")

def test_empty_string():
    assert clean_text("") == ""

def test_non_string_raises():
    with pytest.raises(TypeError):
        clean_text(None)

@pytest.mark.parametrize("t,p", [("URGENT my site is down", "high"), ("please fix ASAP", "high"),
                                  ("a normal question", "normal"), ("breakdown of fees", "normal")])
def test_priority(t, p):
    assert detect_priority(t) == p
