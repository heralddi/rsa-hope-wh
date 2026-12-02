# Model walkthrough

## 1. Production under a fixed background

The baseline model (`hopewh/hope_wh_scenario.py`) fixes the speaker's
background in advance, encoding it as a message cost and a message prior for
the marked form. Under the native-speaker setting the pragmatic speaker
essentially never chooses `hope_what_S` (`S1 = 0.0001`); under the L2 setting
the form becomes available (`S1 = 0.1004`).

![Speaker choice comparison for the marked hope-wh message](../figures/speaker_choice.svg)

Both numbers follow directly from parameters I chose. The marked message drops
off smoothly as its cost grows and rises as its prior grows:

![Cost sweep for the marked hope-wh message](../figures/cost_sweep.svg)
![Prior sweep for the marked hope-wh message](../figures/prior_sweep.svg)

The model gives both messages that are true of the desire state L0 = 1. With the marked form's
effective weight w = `P(m)·exp(−α·c(m))`

    S1(hope_what_S | desire) = w / (w + P(hope_that_S_good)),

which rises monotonically with w. Both sweeps move the one ratio
w / P(hope_that_S_good); [model assumptions](model_assumptions.md) covers what would
separate cost and prior.

## 2. The marked form as evidence about the speaker

Fixing the background sidesteps the interesting part: in conversation the
listener usually has to infer it. `hopewh/speaker_inference.py` treats
background as a latent variable, so the listener updates a joint posterior
over the speaker's state and type,

    L1(state, type | message) ∝ S1(message | state, type) · P(state) · P(type).

This is a lexical-uncertainty RSA model (Bergen et al. 2016) with
type-indexed production parameters; Mayn et al. (2025) and Naszadi et al.
(2024) vary the speaker's reasoning ability instead.

Starting from a 10% prior on the L2 type, the two standard messages leave that
posterior where it started, but hearing `hope what S` pushes it to 0.97. The
marked form is close to a diagnostic of speaker background — which matches the
intuition that this is the kind of sentence you notice someone saying.

![Posterior over speaker background by message](../figures/type_posterior.svg)

The 0.97 follows from the roughly 900-fold ratio between the types' hand-set
effective weights, 0.2·e^−1.5 against 0.02·e^−6 (a likelihood ratio of 320
after the L2 lexicon's weaker literal fit), so it depends strongly on the
native cost of 2.0: it is 0.64 at 1.0 and 0.28 at 0.5.

## 3. Interpretation follows the attributed lexicon

Each speaker type carries its own lexicon entry for the marked form: a native
speaker who says `hope what S` at all is assumed to intend the desire reading,
while the L2 type may also use the frame with a wonder-like meaning (transfer
from a first language in which the frame is grammatical is one route). With
identical lexicons the marked form is false of the uncertainty state for both
types, so L1(desire | hope_what_S) is exactly 1 whatever the costs and priors.
Cost and prior differences make the marked form informative about *who* is
speaking, and the interpretation shift comes entirely from the attributed L2
lexicon weight. A listener certain the speaker is native reads `hope what S`
as desire with probability 1. The joint
listener concludes the speaker is probably L2 and lands at 0.82, leaving real
probability on the information-seeking reading.

![Identity and interpretation as the L2 prior varies](../figures/identity_sweep.svg)

The sweep shows the interpretation settling almost immediately: the marked
utterance itself carries nearly all of the identity information, so the prior
stops mattering once it is above a few percent. The interpretation depends on the L2 lexicon weight λ, which gives the
compatibility of `hope_what_S` with the uncertainty state. I set it to 0.6
for this illustration. Sweeping it gives the model's
prediction for the quantity the planned judgment study
([study design](../notes/study_design.md)) is designed to measure:

![Interpretation as a function of the attributed lexicon weight](../figures/lexicon_sweep.svg)

That measurement identifies the product term λ^α. Within the L2 type,
S1(hope_what_S | uncertain) / S1(hope_what_S | desire) is λ^α times a ratio
of normalizers (1.02 here), so (α, λ) = (1, 0.216), (3, 0.6) and (10, 0.858),
all with λ^α = 0.216, give 0.83, 0.82 and 0.82 ([model assumptions](model_assumptions.md)):

![Interpretation by lexicon weight for three values of α](../figures/lexicon_sweep_by_alpha.svg)

### Corpus-informed native prior

`data/white2021_complementizer_counts.csv` sums White's (2021) COCA counts
(https://github.com/MegaAttitude/on-believing-and-hoping-whether, MIT
license in `data/LICENSE-white2021`) by verb and complementizer.
`hopewh/corpus_prior.py` sets the native message prior from `hope` + `that`
for `hope_that_S_good`, `wonder` + `whether` for `wonder_what_S` and
`hope` + `whether` for `hope_what_S` (24,995 : 4,654 : 1). The counts only
distinguish `that` from `whether`, so constituent-wh frames are approximated
by `whether`:

| Native message prior | S1(hope_what_S \| desire, native) | L1(l2 \| hope_what_S) | L1(desire \| hope_what_S) |
| --- | ---: | ---: | ---: |
| hand-set | 1.0 × 10⁻⁴ | 0.973 | 0.824 |
| COCA | 9.9 × 10⁻⁸ | 0.99997 | 0.819 |

The type posterior moves even closer to 1, while L1(desire | hope_what_S)
only moves toward its fixed-L2 value of 0.819: it stays governed by the L2
lexicon weight, for which no corpus source exists.

## Scope

The model has two states and three messages. Its costs, message priors and L2
lexicon weight are set by hand. Corpus counts and judgments could constrain
those choices. White (2021) documents interrogative complements for `hope`
and `fear`; the COCA counts for `whether` and `that` are 1 and 24,995 for
`hope`, and 2 and 5,945 for `fear`. The synthetic ratings in
[the pilot](../notes/synthetic_pilot.md) exercise the analysis pipeline.
