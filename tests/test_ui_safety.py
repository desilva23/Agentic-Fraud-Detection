
# tests/test_ui_safety.py
#
# The "Route this case" button sits below a
# custom row-selection grid that Streamlit's
# own AppTest harness cannot drive, so this
# is the only thing that actually exercises
# the logic deciding whether that click is
# allowed through. The truth table is small
# enough to cover exactly, rather than by
# reading the code and trusting it.

from ui.safety import route_button_disabled


def test_dry_run_never_blocks_the_button():

    # Nothing can send in dry run, so there
    # is nothing to confirm - the caller
    # always passes confirmed=True here, but
    # the function must not block even if it
    # somehow received False.
    assert route_button_disabled(
        live=False, confirmed=False
    ) is False

    assert route_button_disabled(
        live=False, confirmed=True
    ) is False


def test_live_and_unconfirmed_blocks_the_button():

    # The one case that actually matters: a
    # live app, box not yet ticked.
    assert route_button_disabled(
        live=True, confirmed=False
    ) is True


def test_live_and_confirmed_allows_the_button():

    assert route_button_disabled(
        live=True, confirmed=True
    ) is False


def test_the_full_truth_table():

    expected = {
        (False, False): False,
        (False, True): False,
        (True, False): True,
        (True, True): False,
    }

    for (live, confirmed), want in expected.items():
        got = route_button_disabled(live, confirmed)
        assert got == want, (live, confirmed)
