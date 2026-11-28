from joe.shortcut_text import prepare_shortcut_phrases
from joe.text_normalization import normalize_text_for_tts


def test_shortcut_phrase_labels_keep_original_text_and_prepare_tts_copy():
    source = (
        "O Dr. Silva usa GPU. "
        "Em 28/11/2026, o total é R$ 123,45."
    )

    display, speech = prepare_shortcut_phrases(
        source,
        max_chars=280,
        language="portuguese",
        prepare_for_speech=lambda text: normalize_text_for_tts(
            text, language="portuguese"
        ),
    )

    assert display == [
        "O Dr. Silva usa GPU.",
        "Em 28/11/2026, o total é R$ 123,45.",
    ]
    assert "Dr." in display[0]
    assert "GPU" in display[0]
    assert "28/11/2026" in display[1]
    assert "R$ 123,45" in display[1]
    assert "doutor" in speech[0].casefold()
    assert "gê pê u" in speech[0].casefold()
    assert "reais" in speech[1].casefold()
    assert "centavos" in speech[1].casefold()


def test_shortcut_phrase_splitting_measures_normalized_text_but_keeps_source():
    source = "O valor é 25% e a taxa final é 50%."

    display, speech = prepare_shortcut_phrases(
        source,
        max_chars=40,
        language="portuguese",
        prepare_for_speech=lambda text: normalize_text_for_tts(
            text, language="portuguese"
        ),
    )

    assert len(display) == len(speech)
    assert len(display) > 1
    assert "25%" in " ".join(display)
    assert "50%" in " ".join(display)
    assert all(len(chunk) <= 40 for chunk in speech)
    assert all(
        prepared == normalize_text_for_tts(source_chunk, language="portuguese")
        for source_chunk, prepared in zip(display, speech)
    )


def test_shortcut_chunking_does_not_separate_currency_marker_from_amount():
    source = "O total é R$ 1.234,50 e será cobrado agora."

    display, speech = prepare_shortcut_phrases(
        source,
        max_chars=40,
        language="portuguese",
        prepare_for_speech=lambda text: normalize_text_for_tts(
            text, language="portuguese"
        ),
    )

    paired = list(zip(display, speech))
    assert any("R$ 1.234,50" in original for original, _prepared in paired)
    money_phrase = next(
        prepared for original, prepared in paired if "R$ 1.234,50" in original
    )
    assert "reais" in money_phrase.casefold()
    assert "centavos" in money_phrase.casefold()
