
# env_to_toml.py
#
# Converts .env (KEY=value) into the TOML
# Streamlit Cloud's Secrets box requires
# (KEY = "value"). Run this locally and paste
# the printed output there — this script
# never sends anything anywhere itself.

from pathlib import Path

ENV_FILE = Path(__file__).resolve().parent / ".env"


def to_toml_value(value):

    # TOML basic strings need backslashes and
    # quotes escaped, or a token like an API
    # key containing a stray " would produce
    # invalid TOML.
    escaped = (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
    )

    return f'"{escaped}"'


def convert():

    lines = ENV_FILE.read_text().splitlines()

    out = []

    for line in lines:

        stripped = line.strip()

        if not stripped or stripped.startswith("#"):
            # TOML uses the same # comment
            # syntax, so these carry over as-is.
            out.append(line)
            continue

        if "=" not in stripped:
            continue

        key, _, value = stripped.partition("=")

        out.append(
            f"{key.strip()} = "
            f"{to_toml_value(value.strip())}"
        )

    return "\n".join(out)


if __name__ == "__main__":

    toml_text = convert()

    out_path = (
        Path(__file__).resolve().parent / "secrets.toml"
    )

    out_path.write_text(toml_text + "\n")

    print(f"Written to {out_path}\n")
    print(
        "Open that file, copy its entire "
        "contents, and paste them into "
        "Streamlit Cloud -> your app -> "
        "Settings -> Secrets."
    )
    print(
        "\nDelete secrets.toml afterward - it "
        "holds the same credentials as .env "
        "and should not sit on disk longer "
        "than needed."
    )
