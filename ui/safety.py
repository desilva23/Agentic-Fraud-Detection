
# ui/safety.py
#
# The one piece of arithmetic standing
# between a click and a real Slack message,
# Jira ticket or email. Pulled out of the
# Streamlit callback and into a plain
# function so it can be unit tested directly
# - the row-selection grid the button lives
# beneath cannot be driven through
# Streamlit's own AppTest harness, so this
# is what actually gets exercised by tests
# rather than only being checked by reading
# the code.


def route_button_disabled(live, confirmed):

    """True when this click must not go
    through: the app is live AND the operator
    has not ticked the confirmation box.

    In dry run, `confirmed` is always passed
    as True by the caller and this returns
    False unconditionally - there is nothing
    to confirm when nothing can send.
    """

    return live and not confirmed
