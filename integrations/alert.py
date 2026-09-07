
# integrations/alert.py
#
# One neutral description of a case, which
# every channel renders in its own way.
# Slack, email and Jira should never each
# grow their own idea of what a case is.

from dataclasses import dataclass, field


SEVERITY_ORDER = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]


def highest(severities):

    ranked = [
        s for s in severities
        if s in SEVERITY_ORDER
    ]

    if not ranked:
        return "LOW"

    return max(ranked, key=SEVERITY_ORDER.index)


@dataclass
class Alert:

    case_id: str
    case_type: str            # "transaction" | "return"
    customer_id: str
    severity: str
    title: str
    summary: str

    # Ordered label -> value pairs. Every
    # channel renders these the same way, so
    # an analyst sees identical evidence
    # whether they open Slack or Jira.
    evidence: dict = field(default_factory=dict)

    # Why this alert fired at all.
    reasons: list = field(default_factory=list)

    # Decisions the pipeline reached.
    actions: dict = field(default_factory=dict)

    # The investigator narrative.
    case_note: str = ""

    # "agent", "policy", "floor" or
    # "fallback". An analyst opening a ticket
    # should be able to see whether a model or
    # the standing rules put it there.
    routed_by: str = "policy"

    def as_text(self, include_note=True, note_formatter=None):

        """note_formatter transforms only the
        case note - the free-text part an LLM
        wrote in markdown. Every other field
        here is already plain key/value text
        with nothing to convert."""

        lines = [self.summary, ""]

        if self.routed_by:
            lines.append(f"Routed by: {self.routed_by}")
            lines.append("")

        if self.reasons:
            lines.append("Why this fired:")
            for reason in self.reasons:
                lines.append(f"  - {reason}")
            lines.append("")

        if self.actions:
            lines.append("Decisions:")
            for label, value in self.actions.items():
                lines.append(f"  {label}: {value}")
            lines.append("")

        if self.evidence:
            lines.append("Evidence:")
            for label, value in self.evidence.items():
                lines.append(f"  {label}: {value}")
            lines.append("")

        if include_note and self.case_note:
            lines.append("Investigator case note:")
            note = self.case_note
            if note_formatter:
                note = note_formatter(note)
            lines.append(note)

        return "\n".join(lines).strip()
