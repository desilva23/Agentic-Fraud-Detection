
# integrations/slack.py
#
# Incoming webhook. No SDK: one POST of a
# Block Kit payload keeps the dependency
# list to what is already installed.

import os

import requests

from integrations.base import Notifier

SEVERITY_EMOJI = {
    "CRITICAL": ":rotating_light:",
    "HIGH": ":warning:",
    "MEDIUM": ":eyes:",
    "LOW": ":information_source:"
}


class SlackNotifier(Notifier):

    name = "slack"

    required = ("SLACK_WEBHOOK_URL",)

    def render(self, alert):

        emoji = SEVERITY_EMOJI.get(alert.severity, "")

        blocks = [
            {
                "type": "header",
                "text": {
                    "type": "plain_text",
                    "text": f"{emoji} {alert.title}"[:150]
                }
            },
            {
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": alert.summary
                }
            }
        ]

        if alert.actions:
            blocks.append(
                {
                    "type": "section",
                    "fields": [
                        {
                            "type": "mrkdwn",
                            "text": f"*{label}*\n{value}"
                        }
                        for label, value
                        in list(alert.actions.items())[:10]
                    ]
                }
            )

        if alert.evidence:
            evidence = "\n".join(
                f"• *{label}*: {value}"
                for label, value
                in list(alert.evidence.items())[:12]
            )
            blocks.append(
                {
                    "type": "section",
                    "text": {
                        "type": "mrkdwn",
                        "text": evidence
                    }
                }
            )

        if alert.reasons:
            blocks.append(
                {
                    "type": "context",
                    "elements": [
                        {
                            "type": "mrkdwn",
                            "text": " | ".join(alert.reasons)
                        }
                    ]
                }
            )

        return {
            "text": f"{alert.severity}: {alert.title}",
            "blocks": blocks
        }

    def deliver(self, alert, payload):

        channel = os.getenv("SLACK_CHANNEL")

        if channel:
            payload = dict(payload, channel=channel)

        response = requests.post(
            os.environ["SLACK_WEBHOOK_URL"],
            json=payload,
            timeout=10
        )

        response.raise_for_status()

        return {"http_status": response.status_code}
