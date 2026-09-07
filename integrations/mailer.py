
# integrations/mailer.py
#
# Plain SMTP from the standard library.
#
# Recipients are resolved per team, so a
# returns restriction reaches the returns
# desk rather than the card-fraud queue.

import os
import smtplib

from email.message import EmailMessage

from integrations.base import Notifier
from integrations.markdown import strip_markdown

GROUP_ENV = {
    "fraud_ops": "ALERT_EMAIL_FRAUD_OPS",
    "returns": "ALERT_EMAIL_RETURNS",
    "ring_investigations": "ALERT_EMAIL_RING"
}


class EmailNotifier(Notifier):

    name = "email"

    required = (
        "SMTP_HOST",
        "SMTP_PORT",
        "ALERT_EMAIL_FROM"
    )

    def __init__(self, group="fraud_ops"):

        self.group = group

    def recipients(self):

        key = GROUP_ENV.get(self.group)

        raw = os.getenv(key or "", "")

        return [
            address.strip()
            for address in raw.split(",")
            if address.strip()
        ]

    def missing_config(self):

        missing = super().missing_config()

        if not self.recipients():
            missing.append(
                GROUP_ENV.get(self.group, "ALERT_EMAIL_*")
            )

        return missing

    def render(self, alert):

        return {
            "to": self.recipients(),
            "group": self.group,
            "subject": (
                f"[{alert.severity}] {alert.title}"
            ),
            # Plain SMTP has no way to render
            # bold or headings, so the markdown
            # the LLM wrote for the UI is
            # converted to clean text rather
            # than reaching the inbox as
            # literal ** and ## characters.
            "body": alert.as_text(
                note_formatter=strip_markdown
            )
        }

    def deliver(self, alert, payload):

        message = EmailMessage()

        message["From"] = os.environ["ALERT_EMAIL_FROM"]
        message["To"] = ", ".join(payload["to"])
        message["Subject"] = payload["subject"]

        message.set_content(payload["body"])

        host = os.environ["SMTP_HOST"]
        port = int(os.environ["SMTP_PORT"])

        with smtplib.SMTP(host, port, timeout=15) as server:

            if os.getenv("SMTP_STARTTLS", "true").lower() != "false":
                server.starttls()

            user = os.getenv("SMTP_USER")
            password = os.getenv("SMTP_PASSWORD")

            if user and password:
                server.login(user, password)

            server.send_message(message)

        return {"recipients": payload["to"]}
