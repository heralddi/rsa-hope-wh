"""Pin the numbers quoted in README.md and docs/model_assumptions.md.

scripts/report_numbers.py prints the same quantities in full.
"""

from dataclasses import replace
from math import exp

import pytest

from hopewh.hope_wh_scenario import (
    DESIRE_STATE,
    L2_ASSUMPTION,
    MARKED_MESSAGE,
    NATIVE_ASSUMPTION,
    OBJECTS,
    cost_sweep,
    make_model,
    marked_speaker_probability,
    prior_sweep,
)
from hopewh.speaker_inference import (
    L2_TYPE,
    NATIVE_TYPE,
    SpeakerType,
    make_typed_model,
    marked_desire_at_weight,
    marked_desire_interpretation,
    marked_l2_posterior,
    state_posterior,
    type_posterior,
)

UNCERTAIN_STATE = OBJECTS.index("uncertain_about_S")
ALPHAS = (1.0, 3.0, 10.0)


def test_fixed_background_speaker_choice():
    native = marked_speaker_probability(make_model(NATIVE_ASSUMPTION))
    l2 = marked_speaker_probability(make_model(L2_ASSUMPTION))

    assert native == pytest.approx(0.000101, abs=5e-7)
    assert l2 == pytest.approx(0.100368, abs=5e-7)


def test_speaker_choice_is_a_closed_form_of_the_effective_weight():
    # Both messages that are true of the desire state have L0 = 1 there, so
    # S1(hope_what_S | desire) = w / (w + P(hope_that_S_good)) with
    # w = P(hope_what_S) * exp(-alpha * c(hope_what_S)).
    for cost, value in cost_sweep():
        weight = 0.20 * exp(-3.0 * cost)
        assert value == pytest.approx(weight / (weight + 0.40))
    for prior, value in prior_sweep():
        weight = prior * exp(-3.0 * 0.5)
        assert value == pytest.approx(weight / (weight + (1.0 - prior) / 2.0))


def test_joint_listener_headline_values():
    assert marked_l2_posterior(0.1) == pytest.approx(0.973, abs=5e-4)
    assert marked_desire_interpretation(0.1) == pytest.approx(0.824, abs=5e-4)


def test_type_posterior_follows_the_hand_set_effective_weights():
    def marked_weight(assumption):
        return assumption.message_prior[MARKED_MESSAGE] * exp(
            -3.0 * assumption.costs[MARKED_MESSAGE]
        )

    ratio = marked_weight(L2_ASSUMPTION) / marked_weight(NATIVE_ASSUMPTION)
    assert ratio == pytest.approx(900.2, abs=0.05)

    for native_cost, expected in [(2.0, 0.973), (1.0, 0.639), (0.5, 0.285)]:
        native_type = SpeakerType(
            replace(NATIVE_ASSUMPTION, costs=(0.0, 0.0, native_cost)),
            NATIVE_TYPE.marked_meaning,
        )
        posterior = type_posterior((0.9, 0.1), types=(native_type, L2_TYPE))
        assert posterior[MARKED_MESSAGE][1] == pytest.approx(expected, abs=5e-4)


def test_identical_lexicons_leave_the_desire_reading_at_one():
    # With an L2 weight of 0 the marked form is false of the uncertainty
    # state for both types, so no cost or prior can move the interpretation.
    for costs, message_prior in [
        ((0.0, 0.0, 0.5), (0.40, 0.40, 0.20)),
        ((0.0, 0.0, 0.0), (0.10, 0.10, 0.80)),
        ((1.0, 0.5, 3.0), (0.20, 0.30, 0.50)),
    ]:
        l2_type = SpeakerType(
            replace(L2_ASSUMPTION, costs=costs, message_prior=message_prior),
            marked_meaning=(1.0, 0.0),
        )
        for l2_prior in (0.01, 0.1, 0.5, 0.99):
            posterior = state_posterior(
                (1.0 - l2_prior, l2_prior), types=(NATIVE_TYPE, l2_type)
            )
            assert posterior[MARKED_MESSAGE][UNCERTAIN_STATE] == 0.0
            assert posterior[MARKED_MESSAGE][DESIRE_STATE] == pytest.approx(1.0)


def test_within_type_ratio_is_weight_to_the_alpha_times_normalizers():
    for alpha in ALPHAS:
        for weight in (0.2, 0.6, 0.9):
            model = make_typed_model(SpeakerType(L2_ASSUMPTION, (1.0, weight)), alpha)
            literal = model.l0()
            message_weights = [
                prior * exp(-alpha * cost) for prior, cost in zip(model.prior_m, model.costs)
            ]
            normalizers = [
                sum(
                    message_weight * literal[message_index][state_index] ** alpha
                    for message_index, message_weight in enumerate(message_weights)
                )
                for state_index in range(len(OBJECTS))
            ]
            speaker = model.s1()
            ratio = (
                speaker[UNCERTAIN_STATE][MARKED_MESSAGE]
                / speaker[DESIRE_STATE][MARKED_MESSAGE]
            )
            assert ratio == pytest.approx(
                weight**alpha * normalizers[DESIRE_STATE] / normalizers[UNCERTAIN_STATE]
            )


def test_equal_weight_to_the_alpha_gives_nearly_the_same_interpretation():
    target = L2_TYPE.marked_meaning[1] ** 3.0
    paired = [
        marked_desire_at_weight(target ** (1.0 / alpha), alpha=alpha) for alpha in ALPHAS
    ]
    assert paired[1] == pytest.approx(marked_desire_interpretation(0.1))
    assert paired == pytest.approx([0.830, 0.824, 0.822], abs=5e-4)
    assert max(paired) - min(paired) < 0.01

    # The same weight at different alpha gives very different interpretations.
    fixed = [marked_desire_at_weight(0.6, alpha=alpha) for alpha in ALPHAS]
    assert max(fixed) - min(fixed) > 0.3
