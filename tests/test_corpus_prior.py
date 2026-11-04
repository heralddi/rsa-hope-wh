from pathlib import Path

import pytest

from hopewh.corpus_prior import (
    corpus_message_prior,
    corpus_native_type,
    read_counts,
    sum_counts,
)
from hopewh.hope_wh_scenario import DESIRE_STATE, MARKED_MESSAGE
from hopewh.speaker_inference import (
    L2_TYPE,
    NATIVE_TYPE,
    make_typed_model,
    state_posterior,
    type_posterior,
)

COUNTS_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "white2021_complementizer_counts.csv"
)


def headline_quantities(native_type):
    types = (native_type, L2_TYPE)
    return (
        make_typed_model(native_type).s1()[DESIRE_STATE][MARKED_MESSAGE],
        type_posterior((0.9, 0.1), types)[MARKED_MESSAGE][1],
        state_posterior((0.9, 0.1), types)[MARKED_MESSAGE][DESIRE_STATE],
    )


def test_sum_counts_adds_over_other_columns_and_fills_zeros():
    rows = [
        {"verb": "hope", "tam": "past", "complementizer": "that", "count": "3"},
        {"verb": "hope", "tam": "present", "complementizer": "that", "count": "4"},
        {"verb": "hope", "tam": "present", "complementizer": "whether", "count": "1"},
        {"verb": "abandon", "tam": "past", "complementizer": "that", "count": "6"},
    ]

    assert sum_counts(rows, verbs=("hope", "wish")) == {
        ("hope", "that"): 7,
        ("hope", "whether"): 1,
        ("wish", "that"): 0,
        ("wish", "whether"): 0,
    }


def test_sum_counts_rejects_an_unknown_complementizer():
    with pytest.raises(ValueError, match="complementizer"):
        sum_counts([{"verb": "hope", "complementizer": "if", "count": "1"}])


def test_derived_table_matches_white2021_aggregates():
    assert read_counts(COUNTS_PATH) == {
        ("hope", "that"): 24995,
        ("hope", "whether"): 1,
        ("fear", "that"): 5945,
        ("fear", "whether"): 2,
        ("wish", "that"): 4100,
        ("wish", "whether"): 0,
        ("wonder", "that"): 1083,
        ("wonder", "whether"): 4654,
        ("know", "that"): 136031,
        ("know", "whether"): 7341,
        ("believe", "that"): 85530,
        ("believe", "whether"): 7,
        ("think", "that"): 126740,
        ("think", "whether"): 120,
    }


def test_corpus_prior_is_proportional_to_the_proxy_frames():
    total = 24995 + 4654 + 1
    prior = corpus_message_prior(read_counts(COUNTS_PATH))

    assert prior == pytest.approx((24995 / total, 4654 / total, 1 / total))


def test_corpus_prior_sharpens_identity_but_not_interpretation():
    counts = read_counts(COUNTS_PATH)
    hand_set = headline_quantities(NATIVE_TYPE)
    corpus = headline_quantities(corpus_native_type(counts))
    corpus_no_cost = headline_quantities(corpus_native_type(counts, costs=(0.0, 0.0, 0.0)))

    assert corpus[0] == pytest.approx(9.9e-8, rel=5e-3)
    assert corpus[1] == pytest.approx(0.99997, abs=5e-6)
    # Dropping the native cost, which a corpus frequency already reflects,
    # still leaves the type posterior above its hand-set value.
    assert hand_set[1] < corpus_no_cost[1] < corpus[1] < 1.0

    # The interpretation moves toward that of a listener certain the speaker
    # is L2, which only the L2 lexicon weight sets.
    fixed_l2 = make_typed_model(L2_TYPE).l1()[MARKED_MESSAGE][DESIRE_STATE]
    assert fixed_l2 < corpus[2] < corpus_no_cost[2] < hand_set[2]
    assert corpus[2] == pytest.approx(0.819, abs=5e-4)
    assert corpus[2] == pytest.approx(fixed_l2, abs=1e-4)
