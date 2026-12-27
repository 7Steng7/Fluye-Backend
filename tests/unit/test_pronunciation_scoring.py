import pytest

from app.modules.pronunciation.scoring import Heard, score_words


def heard(phones, confidence=0.95):
    """Phonemes as the recognizer gives them, 100 ms each."""
    return [Heard(p, i * 100, i * 100 + 80, {p: confidence}) for i, p in enumerate(phones.split())]


THINK = [("I", ["aɪ"]), ("think", ["θ", "ɪ", "ŋ", "k"]), ("so", ["s", "oʊ"])]


def test_perfect_phrase_scores_high():
    assert [w.score for w in score_words(THINK, heard("aɪ θ ɪ ŋ k s oʊ"))] == [100, 100, 100]


def test_typical_error_lowers_only_its_word():
    first, think, last = score_words(THINK, heard("aɪ t ɪ ŋ k s oʊ"))
    assert think.score < 55
    assert (first.score, last.score) == (100, 100)
    assert (think.expected, think.heard) == ("θɪŋk", "tɪŋk")
    assert think.error == ("θ", "t")


def test_doubtful_error_is_judged_more_gently():
    sure = score_words(THINK, heard("aɪ t ɪ ŋ k s oʊ"))[1].score
    phones = heard("aɪ t ɪ ŋ k s oʊ")
    phones[1] = Heard("t", 100, 180, {"t": 0.5, "θ": 0.45})
    assert score_words(THINK, phones)[1].score > sure + 15


@pytest.mark.parametrize(
    ("expected", "said"),
    [("b ɛ t ɚ", "b ɛ ɾ ɚ"), ("k ɔ f i", "k ɑː f iː"), ("ɐ b aʊ t", "ʌ b aʊ t"), ("m ɔːɹ", "m oːɹ")],
)
def test_normal_variants_are_not_errors(expected, said):
    assert score_words([("word", expected.split())], heard(said))[0].score == 100


def test_extra_vowel_before_s_cluster_is_an_error():
    word = score_words([("school", ["s", "k", "uː", "l"])], heard("ɛ s k uː l"))[0]
    assert word.score < 60
    assert word.error == ("", "ɛ")


def test_sound_lost_by_the_recognizer_is_a_minor_problem():
    assert score_words([("don't", ["d", "oʊ", "n", "t"])], heard("d oʊ t"))[0].score > 60


def test_long_word_does_not_hide_its_error():
    word = score_words([("vacation", ["v", "eɪ", "k", "eɪ", "ʃ", "ə", "n"])], heard("b eɪ k eɪ ʃ ə n"))[0]
    assert word.score < 60


def test_words_carry_their_times():
    think = score_words(THINK, heard("aɪ θ ɪ ŋ k s oʊ"))[1]
    assert (think.start_ms, think.end_ms) == (100, 480)


def test_silence_gives_no_judgement():
    assert [w.score for w in score_words(THINK, [])] == [None, None, None]


@pytest.mark.parametrize(("expected", "said"), [("w ɜː k t", "w ɜː k ɛ d"), ("w ɔː k t", "w ɔː k ɪ t")])
def test_extra_vowel_in_the_ed_ending_is_an_error(expected, said):
    word = score_words([("worked", expected.split())], heard(said))[0]
    assert word.score < 60
    assert word.error[0] == ""


def test_unusual_difference_alone_is_not_enough_to_flag():
    """Precision first: only the errors that Spanish speakers make should go under the threshold."""
    assert score_words([("mantel", ["m", "æ", "n", "t", "əl"])], heard("m ɛ n t əl"))[0].score >= 60
    assert score_words([("voice", ["v", "ɔɪ", "s"])], heard("v oː ɹ s"))[0].score >= 60
