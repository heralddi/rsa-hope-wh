# Hope-wh under speaker uncertainty

![tests](https://github.com/heralddi/rsa-hope-wh/actions/workflows/tests.yml/badge.svg)

Rational Speech Act (RSA) models of a marked English construction,
`I hope what will happen`, and of a listener who has to work out who they are
talking to before deciding what was meant. The project grew out of coursework
on cognitive models of human language understanding (CMHLU) and is the
modeling half of a planned judgment study.

`hope` normally takes a declarative complement (`I hope that the meeting goes
well`), while predicates such as `wonder` take embedded wh-clauses
(Grimshaw 1979). The marked frame `hope what S` mixes the two. The observation
that drives the project is social: the same marked sentence reads differently
depending on whether you take the speaker to be a native English speaker or an
advanced L2 speaker. The models make that intuition precise in three steps.

## 1. Production under a fixed background

The baseline model (`hopewh/hope_wh_scenario.py`) fixes the speaker's
background in advance, encoding it as a message cost and a message prior for
the marked form. Under the native-speaker setting the pragmatic speaker
essentially never chooses `hope_what_S` (`S1 = 0.0001`); under the L2 setting
the form becomes available (`S1 = 0.1004`).

![Speaker choice comparison for the marked hope-wh message](figures/speaker_choice.svg)

Both numbers follow directly from parameters I chose. The marked message drops
off smoothly as its cost grows and rises as its prior grows:

![Cost sweep for the marked hope-wh message](figures/cost_sweep.svg)
![Prior sweep for the marked hope-wh message](figures/prior_sweep.svg)

The smoothness follows from the model's form, not from data: both messages
true of the desire state have L0 = 1 there, so with the marked form's
effective weight w = `P(m)·exp(−α·c(m))`

    S1(hope_what_S | desire) = w / (w + P(hope_that_S_good)),

which rises monotonically with w. Both sweeps move the one ratio
w / P(hope_that_S_good); `docs/model_assumptions.md` covers what would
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

![Posterior over speaker background by message](figures/type_posterior.svg)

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

![Identity and interpretation as the L2 prior varies](figures/identity_sweep.svg)

The sweep shows the interpretation settling almost immediately: the marked
utterance itself carries nearly all of the identity information, so the prior
stops mattering once it is above a few percent. What the interpretation does depend on is a
single number — the L2 lexicon's compatibility λ of `hope_what_S` with the
uncertainty state, currently set to 0.6 with no independent motivation. Sweeping it gives the model's
prediction for the quantity the planned judgment study
(`notes/study_design.md`) is designed to measure:

![Interpretation as a function of the attributed lexicon weight](figures/lexicon_sweep.svg)

That measurement identifies λ^α, not λ. Within the L2 type,
S1(hope_what_S | uncertain) / S1(hope_what_S | desire) is λ^α times a ratio
of normalizers (1.02 here), so (α, λ) = (1, 0.216), (3, 0.6) and (10, 0.858),
all with λ^α = 0.216, give 0.83, 0.82 and 0.82 (`docs/model_assumptions.md`):

![Interpretation by lexicon weight for three values of α](figures/lexicon_sweep_by_alpha.svg)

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

## Running the code

```bash
python -m pip install -e .[dev,figures]
pytest
python scripts/make_figures.py
python scripts/simulate_pilot.py
python scripts/report_numbers.py
python scripts/derive_corpus_counts.py
```

The model code itself uses only the standard library; `matplotlib`, pinned
in the `figures` extra, is needed for the figures and the notebook
(`notebooks/RSA_Non_Veridical_L2.ipynb`, which walks through all three models
with commentary). `scripts/report_numbers.py` prints the derived numbers
quoted here and in `docs/model_assumptions.md`.

## Layout

```text
hopewh/                 model code (RSA core, scenario, speaker inference, corpus prior, synthetic pilot)
tests/                  pytest suite
scripts/                figures, synthetic pilot, corpus counts, numbers quoted in the docs
notebooks/              executed walkthrough of the models
data/                   counts summed from White (2021), with its license
docs/model_assumptions.md   the equations and every chosen parameter, with its justification status
notes/                  reading notes, study design sketch, synthetic pilot output
```

## Status and limitations

This is an exploratory model, and the honest summary is that its qualitative
behavior is right while every quantitative claim rests on hand-set parameters:
the costs, the message priors, and the L2 lexicon weight all need to be
estimated from acceptability judgments or learner-corpus counts before the
numbers mean anything (`docs/model_assumptions.md` tracks each one). The state
space is two states against three messages, built around a single predicate;
`fear`, `wonder`, and `know` should get the same treatment so the account is
not shaped around one example. White (2021) reports corpus and acceptability
evidence that `hope` and `fear` can take interrogative complements in some
contexts, which bears on the native lexicon assumption; production counts
nonetheless show such frames are very rare (`whether` against `that`: 1 to
24,995 for `hope`, 2 to 5,945 for `fear`). There is no human data yet —
`scripts/simulate_pilot.py` exists to rehearse the analysis pipeline on seeded
synthetic ratings, not to stand in for it.
