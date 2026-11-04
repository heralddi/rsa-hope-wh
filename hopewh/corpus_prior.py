"""A native message prior set from corpus counts of complementizer frames.

White (2021) compiled COCA counts of clause-embedding verbs by complementizer.
`scripts/derive_corpus_counts.py` sums them by verb and complementizer into
`data/white2021_complementizer_counts.csv`. The counts only distinguish
`that` from `whether`, so the constituent-wh frames of the model are
approximated by `whether`:

    hope_that_S_good    hope + that
    wonder_what_S       wonder + whether
    hope_what_S         hope + whether

Only the native message prior is replaced. The L2 parameters stay hand-set,
and no corpus source exists for the L2 lexicon weight.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from .hope_wh_scenario import MESSAGES, NATIVE_ASSUMPTION, SpeakerAssumption
from .rsa_model import normalize
from .speaker_inference import NATIVE_TYPE, SpeakerType

VERBS = ("hope", "fear", "wish", "wonder", "know", "believe", "think")
COMPLEMENTIZERS = ("that", "whether")
MESSAGE_FRAMES = {
    "hope_that_S_good": ("hope", "that"),
    "wonder_what_S": ("wonder", "whether"),
    "hope_what_S": ("hope", "whether"),
}

Counts = dict[tuple[str, str], int]


def sum_counts(
    rows: Iterable[Mapping[str, str]], verbs: Sequence[str] = VERBS
) -> Counts:
    """Sum `count` over all other columns for each verb and complementizer.

    Every pair gets an entry, so a frame that never occurs in the source
    (`wish` with `whether`) is an explicit 0 rather than missing.
    """
    totals = {
        (verb, complementizer): 0
        for verb in verbs
        for complementizer in COMPLEMENTIZERS
    }
    for row in rows:
        if row["verb"] not in verbs:
            continue
        key = (row["verb"], row["complementizer"])
        if key not in totals:
            raise ValueError(f"unexpected complementizer {row['complementizer']!r}")
        totals[key] += int(row["count"])
    return totals


def read_counts(path: str | Path) -> Counts:
    """Read a verb, complementizer, count table such as the derived one."""
    with open(path, newline="") as handle:
        return {
            (row["verb"], row["complementizer"]): int(row["count"])
            for row in csv.DictReader(handle)
        }


def corpus_message_prior(counts: Mapping[tuple[str, str], int]) -> tuple[float, float, float]:
    """Return a message prior proportional to each message's proxy frame count."""
    prior = normalize(
        [counts[MESSAGE_FRAMES[message]] for message in MESSAGES], "frame counts"
    )
    return (prior[0], prior[1], prior[2])


def corpus_native_type(
    counts: Mapping[tuple[str, str], int],
    costs: tuple[float, float, float] = NATIVE_ASSUMPTION.costs,
) -> SpeakerType:
    """Return the native speaker type with its message prior set from `counts`.

    The lexicon is the native one; the costs default to the native costs.
    """
    assumption = SpeakerAssumption(
        label="native, corpus prior",
        costs=costs,
        message_prior=corpus_message_prior(counts),
    )
    return SpeakerType(assumption, marked_meaning=NATIVE_TYPE.marked_meaning)
