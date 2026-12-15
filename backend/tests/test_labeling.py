from trickfinder.ingest.cc_youtube import is_cc_by
from trickfinder.labeling.autolabel import parse_vtt
from trickfinder.taxonomy import compose_name, parse_call

VTT = """WEBVTT

00:00:01.000 --> 00:00:02.500
<c>okay</c> next one

00:00:02.500 --> 00:00:04.000
okay next one
switch dub ten japan

00:01:05.200 --> 00:01:06.000
japan three
"""


def test_parse_vtt_dedupes_rolling_captions_and_times():
    cues = parse_vtt(VTT)
    assert [c["text"] for c in cues] == ["okay next one", "switch dub ten japan", "japan three"]
    assert cues[2]["start"] == 65.2


def test_calls_from_captions():
    names = [compose_name(c) for c in (parse_call(x["text"]) for x in parse_vtt(VTT)) if c]
    assert names == ["Switch Double Cork 10 Japan", "Japan 3"]


def test_license_gate():
    assert is_cc_by({"license": "Creative Commons Attribution license (reuse allowed)"})
    assert not is_cc_by({"license": None})
    assert not is_cc_by({})
