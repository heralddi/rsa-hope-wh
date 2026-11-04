"""Regenerate the SVG figures referenced from the README.

Run from the repo root after `pip install -e .[figures]`. The Date metadata
and the SVG id salt are pinned, and any local matplotlibrc is overridden by
matplotlib's defaults, so rerunning the script with matplotlib 3.11.0 leaves
the figures unchanged in git.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcdefaults()
plt.rcParams["svg.hashsalt"] = "hopewh"

from hopewh.hope_wh_scenario import (
    L2_ASSUMPTION,
    MESSAGES,
    NATIVE_ASSUMPTION,
    cost_sweep,
    make_model,
    marked_speaker_probability,
    prior_sweep,
)
from hopewh.speaker_inference import (
    L2_TYPE,
    l2_prior_sweep,
    lexicon_weight_sweep,
    marked_desire_at_weight,
    type_posterior,
)

FIGURE_DIR = Path(__file__).resolve().parents[1] / "figures"
NATIVE_COLOR = "#4c78a8"
L2_COLOR = "#f58518"
MARKED_LABEL = "S1(hope_what_S | desire_positive_S)"
# One hue, light to dark with increasing alpha; alpha = 3 keeps NATIVE_COLOR.
ALPHA_COLORS = {1.0: "#88aedb", 3.0: NATIVE_COLOR, 10.0: "#1b3a5e"}


def save(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / name, metadata={"Date": None})
    plt.close(fig)


def speaker_choice_figure() -> None:
    values = [
        marked_speaker_probability(make_model(NATIVE_ASSUMPTION)),
        marked_speaker_probability(make_model(L2_ASSUMPTION)),
    ]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(["Native", "L2"], values, color=[NATIVE_COLOR, L2_COLOR])
    for index, value in enumerate(values):
        ax.text(index, value + 0.02, f"{value:.2f}", ha="center")
    ax.set_ylim(0, 1.0)
    ax.set_ylabel(MARKED_LABEL)
    ax.set_title("Speaker choice for the marked message")
    save(fig, "speaker_choice.svg")


def sweep_figure(rows: list[tuple[float, float]], title: str, x_label: str, name: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([row[0] for row in rows], [row[1] for row in rows], marker="o", markersize=3)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel(x_label)
    ax.set_ylabel(MARKED_LABEL)
    ax.set_title(title)
    save(fig, name)


def type_posterior_figure(l2_prior: float = 0.1) -> None:
    posterior = type_posterior((1.0 - l2_prior, l2_prior))
    values = [posterior[index][1] for index in range(len(MESSAGES))]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(MESSAGES, values, color=L2_COLOR)
    ax.axhline(l2_prior, color="grey", linestyle="--", label=f"prior P(l2) = {l2_prior}")
    for index, value in enumerate(values):
        ax.text(index, value + 0.02, f"{value:.2f}", ha="center")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("L1(l2 | message)")
    ax.set_title("Inferred speaker background by message")
    ax.legend()
    save(fig, "type_posterior.svg")


def identity_sweep_figure() -> None:
    rows = l2_prior_sweep()
    priors = [row[0] for row in rows]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(priors, [row[1] for row in rows], color=L2_COLOR, label="L1(l2 | hope_what_S)")
    ax.plot(
        priors,
        [row[2] for row in rows],
        color=NATIVE_COLOR,
        label="L1(desire_positive_S | hope_what_S)",
    )
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Prior P(l2)")
    ax.set_ylabel("Posterior probability")
    ax.set_title("Joint listener: identity and interpretation")
    ax.legend(loc="center right")
    save(fig, "identity_sweep.svg")


def lexicon_sweep_figure() -> None:
    rows = lexicon_weight_sweep()
    current_weight = L2_TYPE.marked_meaning[1]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([row[0] for row in rows], [row[1] for row in rows], color=NATIVE_COLOR, marker="o", markersize=3)
    ax.axvline(current_weight, color="grey", linestyle="--", label=f"current value ({current_weight})")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("L2 lexicon weight for hope_what_S on the uncertainty state")
    ax.set_ylabel("L1(desire_positive_S | hope_what_S)")
    ax.set_title("Interpretation as a function of the attributed lexicon")
    ax.legend(loc="lower left")
    save(fig, "lexicon_sweep.svg")


def lexicon_sweep_by_alpha_figure() -> None:
    # The dots mark, on each curve, the weight whose weight**alpha equals that
    # of the current value (0.6 at alpha = 3).
    target = L2_TYPE.marked_meaning[1] ** 3.0
    paired = []
    fig, ax = plt.subplots(figsize=(6, 4))
    for alpha, color in ALPHA_COLORS.items():
        rows = lexicon_weight_sweep(steps=101, alpha=alpha)
        ax.plot([row[0] for row in rows], [row[1] for row in rows], color=color, label=rf"$\alpha$ = {alpha:g}")
        weight = target ** (1.0 / alpha)
        paired.append((weight, marked_desire_at_weight(weight, alpha=alpha)))
    ax.plot(
        [row[0] for row in paired],
        [row[1] for row in paired],
        linestyle="none",
        marker="o",
        color="black",
        label=rf"$\lambda^\alpha$ = {target:.3f}",
    )
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("L2 lexicon weight for hope_what_S on the uncertainty state")
    ax.set_ylabel("L1(desire_positive_S | hope_what_S)")
    ax.set_title("Interpretation by lexicon weight and rationality")
    ax.legend(loc="lower left")
    save(fig, "lexicon_sweep_by_alpha.svg")


def main() -> None:
    FIGURE_DIR.mkdir(exist_ok=True)
    speaker_choice_figure()
    sweep_figure(cost_sweep(), "Cost sensitivity", "Cost assigned to hope_what_S", "cost_sweep.svg")
    sweep_figure(prior_sweep(), "Prior sensitivity", "Prior assigned to hope_what_S", "prior_sweep.svg")
    type_posterior_figure()
    identity_sweep_figure()
    lexicon_sweep_figure()
    lexicon_sweep_by_alpha_figure()


if __name__ == "__main__":
    main()
