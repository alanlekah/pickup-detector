import pytest

from pickup_detector.clips import CHUNK_S, Clip, ClipBuilder, Label

SILENCE, MUSIC, SPEECH = Label.SILENCE, Label.MUSIC, Label.SPEECH


def chunks(seconds):
    return round(seconds / CHUNK_S)


def build(*runs):
    """Feed (label, seconds) runs and return the clips that closed."""
    builder = ClipBuilder()
    return [clip for label, seconds in runs for _ in range(chunks(seconds)) if (clip := builder.add(label))]


def test_a_pause_ends_a_clip():
    (clip,) = build((MUSIC, 3.2), (SPEECH, 1.6), (SILENCE, 3.2))
    assert clip.start_s == 3.2
    assert clip.duration_s == pytest.approx(1.6 + 0.48)


def test_a_shorter_pause_does_not():
    assert build((SPEECH, 1.6), (SILENCE, 14 * CHUNK_S), (SPEECH, 1.6)) == []


def test_bursts_over_hold_music_become_one_clip():
    (clip,) = build((SPEECH, 0.8), (MUSIC, 0.8), (SPEECH, 0.8), (MUSIC, 6.4), (SPEECH, 0.8), (MUSIC, 0.48))
    assert clip.start_s == 0
    assert clip.duration_s == pytest.approx(10.08)


def test_eight_seconds_of_music_end_a_fragment():
    assert build((SPEECH, 0.8), (MUSIC, 249 * CHUNK_S)) == []
    assert len(build((SPEECH, 0.8), (MUSIC, 250 * CHUNK_S))) == 1


def test_a_full_sentence_does_not_wait_for_more_over_music():
    (clip,) = build((SPEECH, 3.2), (MUSIC, 3.2))
    assert clip.duration_s == pytest.approx(3.2 + 0.48)


def test_a_fragment_closes_once_the_music_stops():
    """The silence after the music is where a person may start, so it must not join the old fragment."""
    clips = build((SPEECH, 0.8), (MUSIC, 3.2), (SILENCE, 3.2), (SPEECH, 1.6), (SILENCE, 0.48))
    assert len(clips) == 2
    assert clips[0].end_s == pytest.approx(0.8 + 3.2 + 47 * CHUNK_S)
    assert clips[1].start_s == pytest.approx(0.8 + 3.2 + 3.2)


def test_silence_before_speech_is_measured():
    (clip,) = build((MUSIC, 5.12), (SILENCE, 1.92), (SPEECH, 1.6), (SILENCE, 0.48))
    assert clip.silence_before_s == pytest.approx(1.92)


def test_a_click_does_not_cancel_the_silence():
    runs = [(MUSIC, 5.12), (SILENCE, 3.2), (MUSIC, 15 * CHUNK_S), (SILENCE, 1.6), (MUSIC, 2 * CHUNK_S)]
    (clip,) = build(*runs, (SPEECH, 1.6), (SILENCE, 0.48))
    assert clip.silence_before_s == pytest.approx(4.8)


def test_music_cancels_the_silence():
    (clip,) = build((SILENCE, 3.2), (MUSIC, 16 * CHUNK_S), (SPEECH, 1.6), (SILENCE, 0.48))
    assert clip.silence_before_s == 0


def test_silence_is_counted_afresh_after_each_clip():
    clips = build((SILENCE, 3.2), (SPEECH, 1.6), (SILENCE, 0.48), (SPEECH, 1.6), (SILENCE, 0.48))
    assert [clip.silence_before_s for clip in clips] == [3.2, 0]


def test_finish_closes_the_open_clip_once():
    builder = ClipBuilder()
    assert builder.finish() is None
    for _ in range(50):
        builder.add(SPEECH)
    assert builder.finish() == Clip(0.0, 1.6)
    assert builder.finish() is None
