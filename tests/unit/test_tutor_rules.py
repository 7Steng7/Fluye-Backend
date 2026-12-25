import pytest

from app.modules.tutor.rules import check_reply, split_sentences


def test_good_reply_passes_every_rule():
    result = check_reply("Oh, you went to the mountains! What was the best part?", r"\bwent\b")
    assert result == {"english": True, "length": True, "recast": True, "question": True}


@pytest.mark.parametrize(
    ("reply", "rule"),
    [
        ("Muy bien, you went there? ¿Qué hiciste?", "english"),
        ("You went. Nice. Great. Really good. Why?", "length"),
        ("You go there? Why?", "recast"),
        ("You went there. Nice.", "question"),
    ],
)
def test_broken_rule_is_reported(reply, rule):
    assert check_reply(reply, r"\bwent\b")[rule] is False


def test_empty_reply_fails_length():
    assert check_reply("", r"x")["length"] is False


def test_spanish_name_or_city_is_not_spanish_reply():
    assert check_reply("You went to Bogotá with José? How was it?", r"went")["english"] is True


def test_split_keeps_decimals_and_titles_together():
    assert split_sentences("Dr. Smith paid 3.5 dollars. Did you?") == [
        "Dr. Smith paid 3.5 dollars.",
        "Did you?",
    ]
