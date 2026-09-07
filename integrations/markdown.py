
# integrations/markdown.py
#
# The case note comes from an LLM that
# writes in markdown - ## headers, **bold**,
# * bullets - because that renders correctly
# in the Streamlit UI's st.markdown(). Email
# and Jira do not speak markdown, so that
# same text was reaching them as literal
# asterisks and hash marks instead of
# formatting.
#
# Each channel gets its own converter here
# rather than growing its own ad hoc regex.

import re

_HEADER_RE = re.compile(r"^(#{1,6})\s*(.+)$", re.MULTILINE)

_BULLET_RE = re.compile(r"^([ \t]*)[*-]\s+", re.MULTILINE)

_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")


def strip_markdown(text):

    """Markdown -> clean plain text, for email.

    Plain SMTP cannot render bold or headings
    at all, so there is nothing to convert to -
    the syntax itself is just noise and comes
    out instead as a heading in capitals and a
    plain dash bullet.
    """

    if not text:
        return text

    text = _HEADER_RE.sub(
        lambda m: m.group(2).strip().upper(), text
    )

    text = _BULLET_RE.sub(r"\1  - ", text)

    text = _BOLD_RE.sub(lambda m: m.group(1), text)

    return text


def to_slack_mrkdwn(text):

    """Markdown -> Slack's mrkdwn dialect.

    Slack's own formatting looks like markdown
    but is not the same language: bold is a
    single asterisk, not two, and there is no
    heading syntax at all. Passing GitHub-style
    **bold** straight into a Slack message shows
    the asterisks literally, exactly as it did
    in plain email.
    """

    if not text:
        return text

    text = _HEADER_RE.sub(
        lambda m: f"*{m.group(2).strip()}*", text
    )

    text = _BULLET_RE.sub(r"\1• ", text)

    text = _BOLD_RE.sub(
        lambda m: f"*{m.group(1)}*", text
    )

    return text


def _inline_nodes(text):

    """One line of text -> ADF text nodes,
    splitting **bold** into its own marked
    node rather than showing the asterisks."""

    nodes = []

    parts = re.split(r"\*\*(.+?)\*\*", text)

    for index, part in enumerate(parts):

        if not part:
            continue

        if index % 2 == 1:
            nodes.append(
                {
                    "type": "text",
                    "text": part,
                    "marks": [{"type": "strong"}]
                }
            )
        else:
            nodes.append({"type": "text", "text": part})

    return nodes or [{"type": "text", "text": " "}]


def markdown_to_adf(text):

    """Markdown -> Atlassian Document Format.

    Jira Cloud's v3 API refuses a plain string
    for a description field; it wants ADF. The
    previous version supplied that shape by
    wrapping each line in its own paragraph
    with no regard for what the line meant, so
    a heading and a bold label rendered as
    literal '##' and '**' inside the ticket.
    This one turns '## Heading' into a real ADF
    heading node, '* item' lines into a real
    bulletList, and **bold** into a strong mark
    rather than passing any of that through as
    text.
    """

    lines = (text or "").split("\n")

    content = []

    bullets = []

    def flush_bullets():

        nonlocal bullets

        if not bullets:
            return

        content.append(
            {
                "type": "bulletList",
                "content": [
                    {
                        "type": "listItem",
                        "content": [
                            {
                                "type": "paragraph",
                                "content": _inline_nodes(item)
                            }
                        ]
                    }
                    for item in bullets
                ]
            }
        )

        bullets = []

    for raw_line in lines:

        line = raw_line.strip()

        if not line:
            flush_bullets()
            continue

        header = re.match(r"^(#{1,6})\s*(.+)$", line)

        if header:
            flush_bullets()
            level = min(len(header.group(1)), 6)
            content.append(
                {
                    "type": "heading",
                    "attrs": {"level": level},
                    "content": _inline_nodes(
                        header.group(2).strip()
                    )
                }
            )
            continue

        bullet = re.match(r"^[*-]\s+(.+)$", line)

        if bullet:
            bullets.append(bullet.group(1).strip())
            continue

        flush_bullets()

        content.append(
            {
                "type": "paragraph",
                "content": _inline_nodes(line)
            }
        )

    flush_bullets()

    if not content:
        content = [
            {
                "type": "paragraph",
                "content": [{"type": "text", "text": " "}]
            }
        ]

    return {"type": "doc", "version": 1, "content": content}
