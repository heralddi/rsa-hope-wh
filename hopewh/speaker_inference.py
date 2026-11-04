"""A listener that infers speaker background instead of assuming it.

The models in `hope_wh_scenario` fix the speaker's background before any
reasoning happens. Here the listener treats background as a latent variable
and infers it together with the speaker's state:

    L1(state, type | message) ~ S1(message | state, type) * P(state) * P(type)

Each speaker type also carries its own meaning for the marked form. A native
speaker who produces `hope what S` at all is assumed to intend the desire
reading, while an L2 speaker may also use the frame with a wonder-like
meaning, for example through transfer from a first language in which the
frame is grammatical. This split is the only source of an interpretation
shift: with identical lexicons the marked form is false of the uncertainty
state for both types, so L1(desire | hope_what_S) is exactly 1 whatever the
costs and priors. On their own, cost and prior differences make the marked
form evidence about *who* is speaking, not about *what* was meant.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .hope_wh_scenario import (
    DESIRE_STATE,
    L2_ASSUMPTION,
    MARKED_MESSAGE,
    MESSAGES,
    NATIVE_ASSUMPTION,
    OBJECTS,
    STATE_PRIOR,
    SpeakerAssumption,
)
from .rsa_model import Matrix, RSAModel, normalize, normalize_scores


@dataclass(frozen=True)
class SpeakerType:
    """One speaker background: production assumptions plus a lexicon entry.

    `marked_meaning` is the truth-table row for `hope_what_S`, i.e. how
    compatible this type's use of the marked form is with each state.
    """

    assumption: SpeakerAssumption
    marked_meaning: tuple[float, float]


NATIVE_TYPE = SpeakerType(NATIVE_ASSUMPTION, marked_meaning=(1.0, 0.0))
L2_TYPE = SpeakerType(L2_ASSUMPTION, marked_meaning=(1.0, 0.6))


def make_typed_model(speaker_type: SpeakerType, alpha: float = 3.0) -> RSAModel:
    """Build the single-type RSA model with this type's lexicon."""
    truth_table = [
        [1, 0],
        [0, 1],
        list(speaker_type.marked_meaning),
    ]
    return RSAModel(
        objects=OBJECTS,
        messages=MESSAGES,
        truth_table=truth_table,
        alpha=alpha,
        prior_o=STATE_PRIOR,
        prior_m=speaker_type.assumption.message_prior,
        costs=speaker_type.assumption.costs,
    )


def joint_listener(
    type_prior: Sequence[float],
    types: Sequence[SpeakerType] = (NATIVE_TYPE, L2_TYPE),
    alpha: float = 3.0,
) -> list[list[list[float]]]:
    """Return L1(state, type | message), indexed as [message][state][type]."""
    if len(type_prior) != len(types):
        raise ValueError("type_prior must have one value for each speaker type")
    type_prior = normalize(type_prior, "type_prior")
    speakers = [make_typed_model(speaker_type, alpha).s1() for speaker_type in types]

    posterior = []
    for message_index in range(len(MESSAGES)):
        scores = [
            [
                speakers[type_index][state_index][message_index]
                * STATE_PRIOR[state_index]
                * type_prior[type_index]
                for type_index in range(len(types))
            ]
            for state_index in range(len(OBJECTS))
        ]
        total = sum(sum(row) for row in scores)
        posterior.append(
            [[score / total for score in row] for row in scores]
            if total > 0
            else [[0.0 for _ in row] for row in scores]
        )
    return posterior


def type_posterior(
    type_prior: Sequence[float],
    types: Sequence[SpeakerType] = (NATIVE_TYPE, L2_TYPE),
    alpha: float = 3.0,
) -> Matrix:
    """Return L1(type | message), marginalizing over states."""
    joint = joint_listener(type_prior, types, alpha)
    return [
        normalize_scores(
            [sum(row[type_index] for row in per_message) for type_index in range(len(types))]
        )
        for per_message in joint
    ]


def state_posterior(
    type_prior: Sequence[float],
    types: Sequence[SpeakerType] = (NATIVE_TYPE, L2_TYPE),
    alpha: float = 3.0,
) -> Matrix:
    """Return L1(state | message), marginalizing over speaker types."""
    joint = joint_listener(type_prior, types, alpha)
    return [[sum(row) for row in per_message] for per_message in joint]


def marked_l2_posterior(l2_prior: float, alpha: float = 3.0) -> float:
    """Return L1(l2 | hope_what_S) for a given prior probability of an L2 speaker."""
    return type_posterior((1.0 - l2_prior, l2_prior), alpha=alpha)[MARKED_MESSAGE][1]


def marked_desire_interpretation(l2_prior: float, alpha: float = 3.0) -> float:
    """Return L1(desire_positive_S | hope_what_S) for a given L2 prior."""
    return state_posterior((1.0 - l2_prior, l2_prior), alpha=alpha)[MARKED_MESSAGE][DESIRE_STATE]


def marked_desire_at_weight(
    weight: float, l2_prior: float = 0.1, alpha: float = 3.0
) -> float:
    """Return L1(desire_positive_S | hope_what_S) for a given L2 lexicon weight."""
    l2_type = SpeakerType(L2_ASSUMPTION, marked_meaning=(1.0, weight))
    posterior = state_posterior(
        (1.0 - l2_prior, l2_prior), types=(NATIVE_TYPE, l2_type), alpha=alpha
    )
    return posterior[MARKED_MESSAGE][DESIRE_STATE]


def l2_prior_sweep(steps: int = 21) -> list[tuple[float, float, float]]:
    """Sweep the L2 prior; return (prior, L1(l2 | marked), L1(desire | marked)) rows.

    The endpoints stay strictly inside (0, 1) so both types remain live
    hypotheses for the listener.
    """
    if steps < 2:
        raise ValueError("steps must be at least 2")
    rows = []
    for step in range(steps):
        prior = 0.02 + (0.98 - 0.02) * step / (steps - 1)
        rows.append(
            (prior, marked_l2_posterior(prior), marked_desire_interpretation(prior))
        )
    return rows


def lexicon_weight_sweep(
    l2_prior: float = 0.1, steps: int = 21, alpha: float = 3.0
) -> list[tuple[float, float]]:
    """Sweep the L2 lexicon's weight for `hope_what_S` on the uncertainty state.

    Returns (weight, L1(desire_positive_S | hope_what_S)) rows at a fixed L2
    prior and rationality. Within the L2 type,
    S1(hope_what_S | uncertain) / S1(hope_what_S | desire) is weight**alpha
    times a ratio of the speaker's normalizers, so an interpretation split
    measured in the judgment study identifies weight**alpha, not the weight
    on its own (see docs/model_assumptions.md).
    """
    if steps < 2:
        raise ValueError("steps must be at least 2")
    rows = []
    for step in range(steps):
        weight = step / (steps - 1)
        rows.append((weight, marked_desire_at_weight(weight, l2_prior, alpha)))
    return rows
