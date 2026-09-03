
# integrations/jira.py
#
# Jira Cloud REST v3. Basic auth with an
# API token, which is what Atlassian issues
# for machine accounts.

import os

import requests

from requests.auth import HTTPBasicAuth

from integrations.base import Notifier

# Investigation type -> issue summary prefix
TICKET_PREFIX = {
    "CARD_FRAUD": "Card fraud",
    "RING_INVESTIGATION": "Fraud ring",
    "RETURN_ABUSE": "Return abuse",
    "ACCOUNT_REVIEW": "Account review"
}

SEVERITY_PRIORITY = {
    "CRITICAL": "Highest",
    "HIGH": "High",
    "MEDIUM": "Medium",
    "LOW": "Low"
}


def _adf(text):

    # Jira v3 wants Atlassian Document Format
    # rather than plain strings.
    return {
        "type": "doc",
        "version": 1,
        "content": [
            {
                "type": "paragraph",
                "content": [
                    {"type": "text", "text": line or " "}
                ]
            }
            for line in text.split("\n")
        ]
    }


class JiraNotifier(Notifier):

    name = "jira"

    required = (
        "JIRA_BASE_URL",
        "JIRA_EMAIL",
        "JIRA_API_TOKEN",
        "JIRA_PROJECT_KEY"
    )

    def __init__(self, ticket_type="CARD_FRAUD"):

        self.ticket_type = ticket_type

    def render(self, alert):

        prefix = TICKET_PREFIX.get(
            self.ticket_type,
            "Fraud"
        )

        return {
            "project": os.getenv("JIRA_PROJECT_KEY", ""),
            "issue_type": os.getenv(
                "JIRA_ISSUE_TYPE",
                "Task"
            ),
            "summary": (
                f"{prefix}: {alert.case_type} "
                f"{alert.case_id} ({alert.severity})"
            ),
            "priority": SEVERITY_PRIORITY.get(
                alert.severity,
                "Medium"
            ),
            "labels": [
                "fraud-detection",
                self.ticket_type.lower().replace("_", "-"),
                alert.case_type
            ],
            "description": alert.as_text()
        }

    def deliver(self, alert, payload):

        fields = {
            "project": {"key": payload["project"]},
            "summary": payload["summary"][:250],
            "issuetype": {"name": payload["issue_type"]},
            "labels": payload["labels"],
            "description": _adf(payload["description"])
        }

        response = requests.post(
            os.environ["JIRA_BASE_URL"].rstrip("/")
            + "/rest/api/3/issue",
            json={"fields": fields},
            auth=HTTPBasicAuth(
                os.environ["JIRA_EMAIL"],
                os.environ["JIRA_API_TOKEN"]
            ),
            timeout=20
        )

        response.raise_for_status()

        created = response.json()

        return {
            "issue_key": created.get("key"),
            "issue_url": (
                os.environ["JIRA_BASE_URL"].rstrip("/")
                + "/browse/"
                + str(created.get("key"))
            )
        }
