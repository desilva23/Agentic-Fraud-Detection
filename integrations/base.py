
# integrations/base.py
#
# Delivery is opt-in.
#
# Every channel here reaches people outside
# this machine, so nothing is sent unless
# the channel is fully configured AND
# FRAUD_ALERTS_DRY_RUN is explicitly set to
# false. An unconfigured or dry-run channel
# still returns a full record of what it
# would have sent, which is what the tests
# and the demo run on.

import os

from abc import ABC, abstractmethod

# Pulls .env into the environment.
import config  # noqa: F401


def dry_run_enabled():

    return os.getenv(
        "FRAUD_ALERTS_DRY_RUN",
        "true"
    ).strip().lower() != "false"


class Notifier(ABC):

    name = "notifier"

    # Env vars this channel needs before it
    # can deliver anything.
    required = ()

    def missing_config(self):

        return [
            key for key in self.required
            if not os.getenv(key)
        ]

    def is_configured(self):

        return not self.missing_config()

    @abstractmethod
    def render(self, alert):
        """Channel-specific payload."""

    @abstractmethod
    def deliver(self, alert, payload):
        """Actually send. Only called when live."""

    def send(self, alert):

        payload = self.render(alert)

        if not self.is_configured():
            return {
                "channel": self.name,
                "status": "skipped",
                "reason": "not configured: "
                          + ", ".join(self.missing_config()),
                "payload": payload
            }

        if dry_run_enabled():
            return {
                "channel": self.name,
                "status": "dry_run",
                "reason": "FRAUD_ALERTS_DRY_RUN is not false",
                "payload": payload
            }

        try:
            result = self.deliver(alert, payload)
            return {
                "channel": self.name,
                "status": "sent",
                "result": result,
                "payload": payload
            }

        except Exception as error:
            return {
                "channel": self.name,
                "status": "failed",
                "reason": f"{type(error).__name__}: {error}",
                "payload": payload
            }
