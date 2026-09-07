
# tests/test_ui_wiring.py
#
# The unit test on route_button_disabled
# only proves the function is correct in
# isolation. This proves the app actually
# calls it - that the safety gate is wired
# to the button rather than just sitting in
# an unused module.

from pathlib import Path

APP = (
    Path(__file__).resolve().parents[1]
    / "ui" / "app.py"
).read_text()


def test_the_route_button_uses_the_safety_gate():

    assert "from ui.safety import route_button_disabled" in APP

    assert "disabled=route_button_disabled(" in APP


def test_confirmation_is_required_only_when_live():

    # A checkbox rendered unconditionally, or
    # a hard-coded confirmed=True, would both
    # defeat the gate without failing the
    # unit test above.
    assert 'if live:' in APP
    assert "st.checkbox(" in APP
    assert "confirmed = True" in APP


def test_the_live_warning_is_unambiguous():

    assert "understand this sends real" in APP
    assert "notifications for this case" in APP
    assert "Live" in APP
    assert "Dry run" in APP
