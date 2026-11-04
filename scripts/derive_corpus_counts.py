"""Sum White's (2021) COCA counts by verb and complementizer.

White (2021) distributes `verb_complementizer_counts.csv` (MIT license) with
the analysis code for "On believing and hoping whether". Each row gives a
verb, its tense/aspect, modal, transitivity and polarity, a complementizer
(`that` or `whether`) and a count. This script sums the counts over
everything but verb and complementizer for the verbs in
`hopewh.corpus_prior.VERBS` and writes
`data/white2021_complementizer_counts.csv`.

Run from the repo root after `pip install -e .`, either with a local copy of
the source file or without arguments to download it:

    python scripts/derive_corpus_counts.py [path/to/verb_complementizer_counts.csv]
"""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path
from urllib.request import urlopen

from hopewh.corpus_prior import COMPLEMENTIZERS, VERBS, sum_counts

SOURCE_URL = (
    "https://raw.githubusercontent.com/MegaAttitude/"
    "on-believing-and-hoping-whether/master/verb_complementizer_counts.csv"
)
SOURCE_COLUMNS = ["verb", "tam", "modal", "transitivity", "polarity", "complementizer", "count"]
OUTPUT_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "white2021_complementizer_counts.csv"
)


def read_source(source: str | None) -> list[dict[str, str]]:
    """Read the source rows from a local file, or download them."""
    if source is None:
        with urlopen(SOURCE_URL, timeout=60) as response:
            text = response.read().decode("utf-8")
    else:
        text = Path(source).read_text(encoding="utf-8")
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames != SOURCE_COLUMNS:
        raise ValueError(f"unexpected columns in the source file: {reader.fieldnames}")
    return list(reader)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sum White (2021) counts by verb and complementizer.")
    parser.add_argument(
        "source",
        nargs="?",
        help="local copy of verb_complementizer_counts.csv (downloaded if omitted)",
    )
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()

    totals = sum_counts(read_source(args.source))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["verb", "complementizer", "count"])
        for verb in VERBS:
            for complementizer in COMPLEMENTIZERS:
                writer.writerow([verb, complementizer, totals[(verb, complementizer)]])


if __name__ == "__main__":
    main()
