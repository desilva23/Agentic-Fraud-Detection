
# tests/test_markdown.py
#
# The case note is written by an LLM in
# markdown, for the Streamlit UI's renderer.
# Email and Jira do not speak markdown, so
# the same text was reaching them as literal
# asterisks and hash marks.

from integrations.markdown import (
    strip_markdown,
    markdown_to_adf,
    to_slack_mrkdwn
)


# ---------- strip_markdown (email) ----------

def test_headers_become_plain_capitalised_lines():

    out = strip_markdown("## Case Note: RF00183")

    assert out == "CASE NOTE: RF00183"
    assert "#" not in out


def test_bold_markers_are_removed_not_the_text():

    out = strip_markdown(
        "**Amount vs. Average Spend:** is high"
    )

    assert out == "Amount vs. Average Spend: is high"
    assert "*" not in out


def test_bullets_become_dashes():

    out = strip_markdown(
        "* **Time Gap:** 21.4 hours elapsed"
    )

    assert out == "  - Time Gap: 21.4 hours elapsed"


def test_plain_text_is_returned_unchanged():

    assert strip_markdown("Case note body.") == (
        "Case note body."
    )


def test_empty_text_does_not_error():

    assert strip_markdown("") == ""
    assert strip_markdown(None) is None


def test_the_reported_case_note_is_fully_clean():

    # The exact shape of note that triggered
    # this fix.
    note = (
        "## Case Note: RF00183\n\n"
        "**1. Executive Summary:**\n\n"
        "Transaction RF00183 presents a "
        "high level of risk.\n\n"
        "**2. Key Risk Indicators:**\n\n"
        "* **Amount vs. Average Spend:** "
        "5.48 times the customer's average.\n"
        "* **Time Gap:** 21.4 hours elapsed."
    )

    out = strip_markdown(note)

    assert "#" not in out
    assert "**" not in out
    assert "CASE NOTE: RF00183" in out
    assert "Amount vs. Average Spend:" in out
    assert "  - " in out


# ---------- markdown_to_adf (jira) ----------

def test_header_becomes_a_real_heading_node():

    doc = markdown_to_adf("## Case Note: RF00183")

    heading = doc["content"][0]

    assert heading["type"] == "heading"
    assert heading["attrs"]["level"] == 2
    assert heading["content"][0]["text"] == (
        "Case Note: RF00183"
    )


def test_heading_level_is_capped_at_six():

    doc = markdown_to_adf("######## Too many hashes")

    assert doc["content"][0]["attrs"]["level"] == 6


def test_bold_becomes_a_strong_mark_not_asterisks():

    doc = markdown_to_adf("**Executive Summary:** text")

    paragraph = doc["content"][0]

    bold_node = paragraph["content"][0]
    plain_node = paragraph["content"][1]

    assert bold_node["text"] == "Executive Summary:"
    assert bold_node["marks"] == [{"type": "strong"}]
    assert "*" not in bold_node["text"]

    assert plain_node["text"] == " text"
    assert "marks" not in plain_node


def test_bullets_become_a_real_bullet_list():

    doc = markdown_to_adf(
        "* First point\n* Second point"
    )

    node = doc["content"][0]

    assert node["type"] == "bulletList"
    assert len(node["content"]) == 2
    assert node["content"][0]["type"] == "listItem"

    text = (
        node["content"][0]["content"][0]
        ["content"][0]["text"]
    )
    assert text == "First point"


def test_bullet_with_bold_lead_keeps_both(): 

    doc = markdown_to_adf(
        "* **Time Gap:** 21.4 hours elapsed"
    )

    item = doc["content"][0]["content"][0]
    inline = item["content"][0]["content"]

    assert inline[0]["text"] == "Time Gap:"
    assert inline[0]["marks"] == [{"type": "strong"}]
    assert inline[1]["text"] == " 21.4 hours elapsed"


def test_plain_paragraphs_stay_paragraphs():

    doc = markdown_to_adf("Just a plain sentence.")

    assert doc["content"][0]["type"] == "paragraph"
    assert doc["content"][0]["content"][0]["text"] == (
        "Just a plain sentence."
    )


def test_empty_text_produces_a_valid_document():

    doc = markdown_to_adf("")

    assert doc["type"] == "doc"
    assert doc["version"] == 1
    assert doc["content"]


def test_no_literal_markdown_symbols_survive():

    note = (
        "## Case Note: RF00183\n\n"
        "**1. Executive Summary:**\n\n"
        "* **Amount vs. Average Spend:** high\n"
        "* **Time Gap:** long"
    )

    doc = markdown_to_adf(note)

    def all_text(node):
        if "text" in node:
            yield node["text"]
        for child in node.get("content", []):
            yield from all_text(child)

    flattened = "".join(all_text(doc))

    assert "#" not in flattened
    assert "*" not in flattened


# ---------- to_slack_mrkdwn (slack) ----------

def test_header_becomes_bold_slack_line():

    out = to_slack_mrkdwn("## Case Note: RF00183")

    assert out == "*Case Note: RF00183*"
    assert "#" not in out


def test_double_asterisk_bold_becomes_single():

    out = to_slack_mrkdwn(
        "**Amount vs. Average Spend:** is high"
    )

    # Slack mrkdwn bold is one asterisk, not two
    assert out == "*Amount vs. Average Spend:* is high"
    assert "**" not in out


def test_bullets_become_slack_bullet_character():

    out = to_slack_mrkdwn(
        "* **Time Gap:** 21.4 hours"
    )

    assert out == "• *Time Gap:* 21.4 hours"


def test_slack_conversion_handles_empty_text():

    assert to_slack_mrkdwn("") == ""
    assert to_slack_mrkdwn(None) is None


def test_the_reported_case_note_has_no_raw_ghfm_bold():

    note = (
        "## Case Note: RF00183\n\n"
        "**1. Executive Summary:**\n\n"
        "* **Amount vs. Average Spend:** high\n"
        "* **Time Gap:** long"
    )

    out = to_slack_mrkdwn(note)

    assert "**" not in out
    assert "#" not in out
    assert "*Case Note: RF00183*" in out
    assert "• *Amount vs. Average Spend:*" in out
