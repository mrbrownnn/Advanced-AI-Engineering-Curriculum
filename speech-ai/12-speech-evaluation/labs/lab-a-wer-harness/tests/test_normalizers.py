"""The normalizers against the rows of Lesson 12.2 (recorded from the pinned Whisper commit)."""
import pytest

from normalizers import default_style, remove_symbols_and_diacritics, standardize_style, whisper_style

ROWS = {
    "it's 5 pm.": "it is 5 pm", "It's 5 PM.": "it is 5 pm", "it is five p m": "it is 5 p m",
    "it's five p.m.": "it is 5 p m", "um I paid $20 [noise]": "i paid $20",
    "I paid twenty dollars": "i paid $20", "zero": "0", "o k": "0 k", "two thousand and five": "2005",
    "mr smith": "mister smith", "colour": "color",
    "set the timer for ten minute please": "set the timer for 10 minute please",
}
HINDI = {"कम": "कम", "काम": "क म", "दिन": "द न", "नमस्ते दुनिया": "नमसत दन य"}


@pytest.mark.parametrize("text", ROWS)
def test_recorded_rows(text):
    got = whisper_style(text)
    assert got == ROWS[text], f"{text!r} gave {got!r}. HINT: print the text after each of the eight steps."


@pytest.mark.parametrize("text", HINDI)
def test_recorded_hindi_rows(text):
    got = whisper_style(text)
    assert got == HINDI[text], f"{text!r} gave {got!r}. HINT: vowel signs are category Mn or Mc, and they differ."


def test_two_different_words_collide():
    assert whisper_style("दिन") == whisper_style("दान"), "HINT: Lesson 12.2 derives this collision from the Mc rule."


def test_symbol_rule():
    assert remove_symbols_and_diacritics("café") == "cafe", "HINT: decompose first, then look at categories."
    assert remove_symbols_and_diacritics("a-b+c") == "a b c", "HINT: P and S become a space, not nothing."
    assert remove_symbols_and_diacritics("$5-", keep="$") == "$5 ", "HINT: `keep` wins over the category."


def test_commas_periods_and_orphan_symbols():
    assert whisper_style("Pay 1,250 now, (laughs) ok.") == "pay 1250 now ok", "HINT: step 5 comes before step 6."
    assert whisper_style("version 2.5.") == "version 2.5", "HINT: only a period before a digit survives."
    assert whisper_style("a $ sign") == "a sign", "HINT: step 8 removes a symbol without a digit."


def test_default_changes_only_spaces():
    assert default_style("  It's  5 PM. ") == "It's 5 PM.", "HINT: jiwer's default is not a normalizer for case."


def test_standardize_keeps_punctuation_and_words():
    assert standardize_style("Can't  pay [noise] five.") == "can not pay five.", \
        "HINT: lowercase, contractions, bracketed spans, spaces. Not numbers, not the full stop."
