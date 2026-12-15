import pytest

from trickfinder.taxonomy import (
    TrickComponents, compose_name, parse_call,
)


@pytest.mark.parametrize("call,name", [
    ("three", "360"),
    ("japan three", "Japan 3"),
    ("japan 3", "Japan 3"),
    ("switch japan three", "Switch Japan 3"),
    ("japan five", "Japan 5 Switch"),           # 540 lands backwards
    ("switch nine safety", "Switch Safety 9"),  # 900 from switch lands forward
    ("dub ten japan", "Double Cork 10 Japan"),
    ("switch double cork 1080 mute", "Switch Double Cork 10 Mute"),
    ("triple cork fourteen", "Triple Cork 1440"),
    ("cork seven tail", "Cork 7 Tail"),
    ("japan backflip", "Japan Backflip"),
    ("double back flip", "Double Backflip"),
    ("misty nine", "Misty 900 Switch"),
    ("truck driver", "Truck Driver"),
    ("left seven twenty", "720"),
])
def test_parse_then_compose(call, name):
    c = parse_call(call)
    assert c is not None
    assert compose_name(c) == name


def test_user_example_japan_3_switch_is_flagged():
    # "Japan 3 Switch": a 360 that lands backwards. Spin parity says it should
    # land forward, so the call is kept but flagged for review.
    c = parse_call("japan three to switch")
    assert compose_name(c) == "Japan 3 Switch"
    assert "landing_mismatch" in c.flags


def test_no_trick_in_text():
    assert parse_call("okay here we go") is None


def test_direction_option():
    c = parse_call("left japan three")
    assert compose_name(c, {"include_direction": True}) == "Left Japan 3"


def test_numbers_in_ordinary_speech_are_not_calls():
    assert parse_call("usually the top 12 men and eight women") is None
    assert parse_call("nine") is not None


def test_unsure_prediction_is_called_jump_with_a_guess():
    from trickfinder.inference.types import UNSURE_NAME, Prediction
    c = parse_call("japan three")
    sure = Prediction(c, {}, confidence=0.9, unsure_below=0.7)
    unsure = Prediction(c, {}, confidence=0.4, unsure_below=0.7)
    assert sure.name == "Japan 3" and sure.to_dict()["certain"]
    d = unsure.to_dict()
    assert d["name"] == UNSURE_NAME and d["guess"] == "Japan 3" and not d["certain"]
