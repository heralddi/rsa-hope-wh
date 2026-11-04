import pytest

from hopewh.hope_wh_scenario import DESIRE_STATE, MARKED_MESSAGE, MESSAGES
from hopewh.speaker_inference import (
    L2_TYPE,
    NATIVE_TYPE,
    SpeakerType,
    joint_listener,
    l2_prior_sweep,
    lexicon_weight_sweep,
    make_typed_model,
    marked_desire_interpretation,
    marked_l2_posterior,
    state_posterior,
    type_posterior,
)


def test_joint_posterior_sums_to_one_per_message():
    joint = joint_listener((0.7, 0.3))
    for per_message in joint:
        assert sum(sum(row) for row in per_message) == pytest.approx(1.0)


def test_degenerate_type_prior_recovers_fixed_type_listener():
    # With all prior mass on one type, the joint listener should agree with
    # the ordinary L1 of that type's own model.
    for type_index, speaker_type in [(0, NATIVE_TYPE), (1, L2_TYPE)]:
        prior = [0.0, 0.0]
        prior[type_index] = 1.0
        marginal = state_posterior(prior)
        fixed = make_typed_model(speaker_type).l1()
        for message_index in range(len(MESSAGES)):
            assert marginal[message_index] == pytest.approx(fixed[message_index])


def test_marked_message_is_evidence_for_l2_speaker():
    prior = 0.1
    posterior = marked_l2_posterior(prior)
    assert posterior > prior

    # The unmarked messages should not favor the L2 type anywhere near as much.
    types_by_message = type_posterior((1.0 - prior, prior))
    for message_index in range(len(MESSAGES)):
        if message_index == MARKED_MESSAGE:
            continue
        assert types_by_message[message_index][1] < posterior


def test_attributed_lexicon_weakens_desire_reading():
    # A listener certain the speaker is native reads the marked form as
    # desire with probability 1; letting the L2 type into the hypothesis
    # space makes the interpretation graded.
    native_only = make_typed_model(NATIVE_TYPE).l1()
    assert native_only[MARKED_MESSAGE][DESIRE_STATE] == pytest.approx(1.0)
    assert marked_desire_interpretation(0.3) < 1.0


def test_desire_reading_decreases_with_l2_prior():
    rows = l2_prior_sweep()
    desire_values = [row[2] for row in rows]
    assert desire_values == sorted(desire_values, reverse=True)

    l2_values = [row[1] for row in rows]
    assert l2_values == sorted(l2_values)


def test_lexicon_weight_drives_the_interpretation_shift():
    rows = lexicon_weight_sweep()
    weights = [row[0] for row in rows]
    desire_values = [row[1] for row in rows]

    # At weight 0 the two lexicons agree and the desire reading is certain;
    # as the L2 lexicon lets the marked form cover the uncertainty state, the
    # joint listener's desire reading weakens monotonically.
    assert weights[0] == 0.0
    assert desire_values[0] == pytest.approx(1.0)
    assert desire_values == sorted(desire_values, reverse=True)
    assert desire_values[-1] < 0.75


def test_lexicon_weight_sweep_uses_its_alpha():
    # Each row is the joint listener at the sweep's own alpha, and the
    # default alpha of 3 gives a clearly different row.
    default_desire = lexicon_weight_sweep(steps=6)[3][1]
    for alpha in (1.0, 10.0):
        weight, desire = lexicon_weight_sweep(steps=6, alpha=alpha)[3]
        l2_type = SpeakerType(L2_TYPE.assumption, marked_meaning=(1.0, weight))
        posterior = state_posterior((0.9, 0.1), (NATIVE_TYPE, l2_type), alpha=alpha)
        assert weight == pytest.approx(0.6)
        assert desire == pytest.approx(posterior[MARKED_MESSAGE][DESIRE_STATE])
        assert abs(desire - default_desire) > 0.1


def test_type_prior_length_is_checked():
    with pytest.raises(ValueError, match="type_prior"):
        joint_listener((0.5, 0.3, 0.2))
