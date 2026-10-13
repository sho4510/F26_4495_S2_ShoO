import json
from pathlib import Path

DATA_PATH = Path(
    "Implementation/data/raw/techfuel/pc-builder-parts.json"
)

CATEGORIES = (
    "cpu",
    "gpu",
    "motherboard",
    "ram",
    "storage",
    "psu",
    "case",
)


def load_parts():
    with DATA_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


if __name__ == "__main__":
    data = load_parts()

    for category in CATEGORIES:
        print(f"{category:12}: {len(data.get(category, []))}")
