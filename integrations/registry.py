
# integrations/registry.py
#
# Builds the notifier a dispatch asks for.

from integrations.slack import SlackNotifier
from integrations.mailer import EmailNotifier
from integrations.jira import JiraNotifier


def build(dispatch):

    if dispatch.channel == "slack":
        return SlackNotifier()

    if dispatch.channel == "jira":
        return JiraNotifier(
            ticket_type=dispatch.ticket_type
            or "CARD_FRAUD"
        )

    if dispatch.channel == "email":
        return EmailNotifier(
            group=dispatch.email_group or "fraud_ops"
        )

    raise ValueError(
        f"Unknown channel: {dispatch.channel}"
    )


def channel_status():

    """What is wired up right now."""

    from integrations.base import dry_run_enabled

    channels = {
        "slack": SlackNotifier(),
        "email": EmailNotifier(),
        "jira": JiraNotifier()
    }

    return {
        "dry_run": dry_run_enabled(),
        "channels": {
            name: (
                "configured"
                if notifier.is_configured()
                else "missing: "
                     + ", ".join(notifier.missing_config())
            )
            for name, notifier in channels.items()
        }
    }
