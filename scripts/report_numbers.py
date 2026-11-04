"""Print the derived numbers quoted in the README and docs/model_assumptions.md.

Run from the repo root after `pip install -e .`. Everything is computed from
the model code and from `data/white2021_complementizer_counts.csv`.
"""

from __future__ import annotations

from dataclasses import replace
from math import exp
from pathlib import Path

from hopewh.corpus_prior import (
    MESSAGE_FRAMES,
    VERBS,
    corpus_message_prior,
    corpus_native_type,
    read_counts,
)
from hopewh.hope_wh_scenario import (
    DESIRE_STATE,
    L2_ASSUMPTION,
    MARKED_MESSAGE,
    MESSAGES,
    NATIVE_ASSUMPTION,
    OBJECTS,
    cost_sweep,
    make_model,
    marked_speaker_probability,
    prior_sweep,
)
from hopewh.rsa_model import RSAModel
from hopewh.speaker_inference import (
    L2_TYPE,
    NATIVE_TYPE,
    SpeakerType,
    make_typed_model,
    marked_desire_at_weight,
    state_posterior,
    type_posterior,
)

COUNTS_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "white2021_complementizer_counts.csv"
)
UNCERTAIN_STATE = OBJECTS.index("uncertain_about_S")
HOPE_THAT = MESSAGES.index("hope_that_S_good")
L2_PRIOR = 0.1
ALPHAS = (1.0, 3.0, 10.0)


def effective_weight(model: RSAModel, message_index: int) -> float:
    """w(m) = P(m) * exp(-alpha * c(m)), using the model's normalized prior."""
    return model.prior_m[message_index] * exp(-model.alpha * model.costs[message_index])


def normalizer(model: RSAModel, object_index: int) -> float:
    """Z(o) = sum over messages of w(m) * L0(o | m)**alpha."""
    literal_listener = model.l0()
    return sum(
        effective_weight(model, message_index)
        * literal_listener[message_index][object_index] ** model.alpha
        for message_index in range(len(model.messages))
    )


def marked_likelihood(model: RSAModel) -> float:
    """P(hope_what_S | type), summing S1(hope_what_S | o) * P(o) over states."""
    speaker = model.s1()
    return sum(
        speaker[object_index][MARKED_MESSAGE] * model.prior_o[object_index]
        for object_index in range(len(model.objects))
    )


def headline_quantities(native_type: SpeakerType) -> tuple[float, float, float]:
    """S1(hope_what_S | desire, native), L1(l2 | hope_what_S), L1(desire | hope_what_S)."""
    types = (native_type, L2_TYPE)
    type_prior = (1.0 - L2_PRIOR, L2_PRIOR)
    return (
        make_typed_model(native_type).s1()[DESIRE_STATE][MARKED_MESSAGE],
        type_posterior(type_prior, types)[MARKED_MESSAGE][1],
        state_posterior(type_prior, types)[MARKED_MESSAGE][DESIRE_STATE],
    )


def fixed_background() -> None:
    print("## 1. Production under a fixed background")
    for assumption in (NATIVE_ASSUMPTION, L2_ASSUMPTION):
        model = make_model(assumption)
        weight = effective_weight(model, MARKED_MESSAGE)
        closed_form = weight / (weight + effective_weight(model, HOPE_THAT))
        print(
            f"{assumption.label}: w = {weight:.6g}, "
            f"S1(hope_what_S | desire) = {marked_speaker_probability(model):.6g}, "
            f"w / (w + P(hope_that_S_good)) = {closed_form:.6g}"
        )
    cost_gap = max(
        abs(value - 0.2 * exp(-3.0 * cost) / (0.2 * exp(-3.0 * cost) + 0.40))
        for cost, value in cost_sweep()
    )
    prior_gap = max(
        abs(value - prior * exp(-1.5) / (prior * exp(-1.5) + (1.0 - prior) / 2.0))
        for prior, value in prior_sweep()
    )
    print(f"largest gap to the closed form: cost sweep {cost_gap:.1e}, prior sweep {prior_gap:.1e}")
    print()


def type_inference() -> None:
    print("## 2. The marked form as evidence about the speaker")
    native_weight = effective_weight(make_model(NATIVE_ASSUMPTION), MARKED_MESSAGE)
    l2_weight = effective_weight(make_model(L2_ASSUMPTION), MARKED_MESSAGE)
    print(
        f"effective weights: l2 {l2_weight:.6g}, native {native_weight:.6g}, "
        f"ratio {l2_weight / native_weight:.1f}"
    )
    native_likelihood = marked_likelihood(make_typed_model(NATIVE_TYPE))
    l2_likelihood = marked_likelihood(make_typed_model(L2_TYPE))
    print(
        f"P(hope_what_S | type): l2 {l2_likelihood:.6g}, native {native_likelihood:.6g}, "
        f"ratio {l2_likelihood / native_likelihood:.1f}"
    )
    for message, row in zip(MESSAGES, type_posterior((1.0 - L2_PRIOR, L2_PRIOR))):
        print(f"L1(l2 | {message}) = {row[1]:.4f} at P(l2) = {L2_PRIOR}")
    for cost in (2.0, 1.0, 0.5):
        native_type = SpeakerType(
            replace(NATIVE_ASSUMPTION, costs=(0.0, 0.0, cost)), NATIVE_TYPE.marked_meaning
        )
        _, l2_posterior, desire = headline_quantities(native_type)
        print(
            f"native cost {cost}: L1(l2 | hope_what_S) = {l2_posterior:.4f}, "
            f"L1(desire | hope_what_S) = {desire:.4f}"
        )
    print()


def interpretation() -> None:
    print("## 3. Interpretation follows the attributed lexicon")
    fixed_native = make_typed_model(NATIVE_TYPE).l1()[MARKED_MESSAGE][DESIRE_STATE]
    fixed_l2 = make_typed_model(L2_TYPE).l1()[MARKED_MESSAGE][DESIRE_STATE]
    joint = headline_quantities(NATIVE_TYPE)[2]
    print(
        f"L1(desire | hope_what_S): fixed native {fixed_native:.4f}, "
        f"fixed l2 {fixed_l2:.4f}, joint {joint:.4f}"
    )
    for costs, message_prior in [
        ((0.0, 0.0, 0.5), (0.40, 0.40, 0.20)),
        ((0.0, 0.0, 0.0), (0.10, 0.10, 0.80)),
    ]:
        l2_type = SpeakerType(
            replace(L2_ASSUMPTION, costs=costs, message_prior=message_prior), (1.0, 0.0)
        )
        posterior = state_posterior((1.0 - L2_PRIOR, L2_PRIOR), (NATIVE_TYPE, l2_type))
        print(
            f"identical lexicons, l2 costs {costs}, l2 prior {message_prior}: "
            f"L1(uncertain | hope_what_S) = {posterior[MARKED_MESSAGE][UNCERTAIN_STATE]}"
        )
    print()

    print("### What the study can identify")
    weight = L2_TYPE.marked_meaning[1]
    model = make_typed_model(L2_TYPE)
    speaker = model.s1()
    ratio = speaker[UNCERTAIN_STATE][MARKED_MESSAGE] / speaker[DESIRE_STATE][MARKED_MESSAGE]
    z_desire = normalizer(model, DESIRE_STATE)
    z_uncertain = normalizer(model, UNCERTAIN_STATE)
    print(
        f"Z(desire) = {z_desire:.6f}, Z(uncertain) = {z_uncertain:.6f}, "
        f"Z(desire) / Z(uncertain) = {z_desire / z_uncertain:.6f}"
    )
    print(f"S1(hope_what_S | uncertain) / S1(hope_what_S | desire) = {ratio:.6f}")
    print(
        f"lambda^alpha * Z(desire) / Z(uncertain) = "
        f"{weight ** model.alpha * z_desire / z_uncertain:.6f}"
    )
    print(f"within-type L1(desire | hope_what_S) = 1 / (1 + ratio) = {1.0 / (1.0 + ratio):.6f}")
    target = weight**model.alpha
    print(f"joint L1(desire | hope_what_S), pairs with lambda^alpha = {target:.6g}:")
    for alpha in ALPHAS:
        paired_weight = target ** (1.0 / alpha)
        desire = marked_desire_at_weight(paired_weight, L2_PRIOR, alpha)
        print(f"  alpha = {alpha:g}, lambda = {paired_weight:.4f}: {desire:.4f}")
    print(f"joint L1(desire | hope_what_S), lambda = {weight}:")
    for alpha in ALPHAS:
        print(f"  alpha = {alpha:g}: {marked_desire_at_weight(weight, L2_PRIOR, alpha):.4f}")
    print()


def corpus_prior() -> None:
    print("## Corpus-informed native prior")
    counts = read_counts(COUNTS_PATH)
    for verb in VERBS:
        print(f"{verb}: that {counts[(verb, 'that')]}, whether {counts[(verb, 'whether')]}")
    for message, (verb, complementizer) in MESSAGE_FRAMES.items():
        print(f"{message}: {verb} + {complementizer}, {counts[(verb, complementizer)]}")
    prior = corpus_message_prior(counts)
    print("native message prior: " + ", ".join(f"{value:.6g}" for value in prior))
    print(
        "| native message prior | S1(hope_what_S | desire, native) "
        "| L1(l2 | hope_what_S) | L1(desire | hope_what_S) |"
    )
    rows = [
        ("hand-set, cost 2.0", NATIVE_TYPE),
        ("COCA, cost 2.0", corpus_native_type(counts)),
        ("COCA, cost 0", corpus_native_type(counts, costs=(0.0, 0.0, 0.0))),
    ]
    for label, native_type in rows:
        speaker, l2_posterior, desire = headline_quantities(native_type)
        print(f"| {label} | {speaker:.3e} | {l2_posterior:.5f} | {desire:.4f} |")


def main() -> None:
    fixed_background()
    type_inference()
    interpretation()
    corpus_prior()


if __name__ == "__main__":
    main()
