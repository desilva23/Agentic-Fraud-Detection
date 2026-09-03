
# config.py
#
# Loads .env into the environment.
#
# python-dotenv was already a dependency but
# nothing ever called it, so a .env file sat
# on disk being completely ignored and every
# channel reported itself unconfigured no
# matter what was in it.
#
# Imported for its side effect by the modules
# that read environment variables.

import os

from pathlib import Path

from dotenv import load_dotenv

ENV_FILE = Path(__file__).resolve().parent / ".env"

# Real environment variables win over the
# file, so an org deployment can inject
# secrets without a .env existing at all.
load_dotenv(ENV_FILE, override=False)


def env_file_present():
    return ENV_FILE.exists()


def describe():

    """What is set, without printing secrets."""

    from integrations.registry import channel_status

    return {
        "env_file": str(ENV_FILE),
        "env_file_present": env_file_present(),
        "dry_run": os.getenv(
            "FRAUD_ALERTS_DRY_RUN", "true"
        ),
        "routing_agent": os.getenv(
            "ROUTING_AGENT_ENABLED", "true"
        ),
        **channel_status()
    }
