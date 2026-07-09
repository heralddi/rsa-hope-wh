# Hope-wh under speaker uncertainty

![tests](https://github.com/heralddi/rsa-hope-wh/actions/workflows/tests.yml/badge.svg)

Rational Speech Act (RSA) models of a marked English construction,
`I hope what will happen`, and of a listener who has to work out who they are
talking to before deciding what was meant. The project grew out of coursework
on cognitive models of human language understanding (hence the repo name,
CMHLU) and is the modeling half of a planned judgment study.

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

Both numbers follow directly from parameters I chose, so the more informative
check is how they respond to the two knobs. The marked message drops off smoothly as
its cost grows and rises as its prior grows — no cliffs, no reversals:

![Cost sweep for the marked hope-wh message](figures/cost_sweep.svg)
![Prior sweep for the marked hope-wh message](figures/prior_sweep.svg)

One caveat belongs up front: at fixed rationality α, the cost and the prior
enter the speaker model only through the product `P(m)·exp(−α·c(m))`, so
these two sweeps are two views of a single effective markedness weight, not
independent results. The derivation and what it would take to separate the
two are in `docs/model_assumptions.md`.

## 2. The marked form as evidence about the speaker

Fixing the background sidesteps the interesting part: in conversation the
listener usually has to infer it. `hopewh/speaker_inference.py` treats
background as a latent variable, so the listener updates a joint posterior
over the speaker's state and type,

    L1(state, type | message) ∝ S1(message | state, type) · P(state) · P(type).

Starting from a 10% prior on the L2 type, the two standard messages leave that
posterior where it started, but hearing `hope what S` pushes it to 0.97. The
marked form is close to a diagnostic of speaker background — which matches the
intuition that this is the kind of sentence you notice someone saying.

![Posterior over speaker background by message](figures/type_posterior.svg)

## 3. Interpretation follows the attributed lexicon

Each speaker type carries its own lexicon entry for the marked form: a native
speaker who says `hope what S` at all is assumed to intend the desire reading,
while the L2 type may also use the frame with a wonder-like meaning (transfer
from a first language in which the frame is grammatical is one route). This
split turns out to matter more than the costs and priors do. Cost and prior
differences alone make the marked form informative about *who* is speaking but
barely move the interpretation of *what was meant*; once the attributed
lexicons differ, the interpretations come apart. A listener certain the
speaker is native reads `hope what S` as desire with probability 1. The joint
listener concludes the speaker is probably L2 and lands at 0.82, leaving real
probability on the information-seeking reading.

![Identity and interpretation as the L2 prior varies](figures/identity_sweep.svg)

The sweep shows the interpretation settling almost immediately: the marked
utterance itself carries nearly all of the identity information, so the prior
stops mattering once it is above a few percent. What the interpretation does depend on is a
single number — the L2 lexicon's compatibility of `hope_what_S` with the
uncertainty state, currently set to 0.6 with no independent motivation. Sweeping it gives the model's
prediction for the quantity the planned judgment study
(`notes/study_design.md`) is designed to measure:

![Interpretation as a function of the attributed lexicon weight](figures/lexicon_sweep.svg)

## Running the code

```bash
python -m pip install -e .[dev]
pytest
python scripts/make_figures.py
python scripts/simulate_pilot.py
```

The model code itself uses only the standard library; `matplotlib` is pulled
in for the figures and the notebook (`notebooks/RSA_Non_Veridical_L2.ipynb`,
which walks through all three models with commentary).

## Layout

```text
hopewh/                 model code (RSA core, scenario, speaker inference, synthetic pilot)
tests/                  pytest suite
scripts/                figure and synthetic-pilot generation
notebooks/              executed walkthrough of the models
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
not shaped around one example. There is no human data yet —
`scripts/simulate_pilot.py` exists to rehearse the analysis pipeline on seeded
synthetic ratings, not to stand in for it.
