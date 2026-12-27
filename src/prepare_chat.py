"""Turn DailyDialog (parquet) into User/Bot text in data/raw/chat.txt.

Run from the project root: python src/prepare_chat.py data/raw/dialog.parquet
"""

import re
import sys

import pyarrow.parquet as pq

from paths import DATA_RAW_DIR


def clean(text: str) -> str:
    text = text.strip().replace("’", "'")
    text = re.sub(r"\s*'\s*(s|m|t|re|ve|ll|d)\b", r"'\1", text)
    return re.sub(r"\s+([.,!?])", r"\1", text)


def main() -> None:
    table = pq.read_table(sys.argv[1])
    if "dialog" not in table.column_names:
        raise SystemExit(f"No 'dialog' column. Found: {table.column_names}")

    pairs = 0
    with open(DATA_RAW_DIR / "chat.txt", "w", encoding="utf-8") as out:
        for turns in table.column("dialog").to_pylist():
            for first, reply in zip(turns, turns[1:]):
                out.write(f"User: {clean(first)}\nBot: {clean(reply)}<|endoftext|>\n")
                pairs += 1
    print(f"Wrote {pairs:,} pairs to data/raw/chat.txt")


if __name__ == "__main__":
    main()
