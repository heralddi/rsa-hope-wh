# Sketch for a small judgment study

First-pass design for the study the models are pointing at. The goal is not
to "confirm the model" but to estimate the two quantities it currently
invents: how available the marked form is under each speaker description, and
what listeners take it to mean.

## Questions

1. Do listeners judge a marked `hope-wh` sentence more likely to be produced
   when the speaker is described as an advanced L2 English speaker rather
   than a native speaker? (Targets the cost/prior asymmetry; the model's
   speaker-choice effect.)
2. When listeners do accept the marked sentence, how do they split its
   meaning between a desire reading and an information-seeking reading, and
   does that split depend on the speaker description? (Targets the L2 lexicon
   weight raised to α; the weight is currently the hand-set 0.6 that
   single-handedly controls the model's interpretation shift.)

## Design

Native English listeners; speaker background manipulated in the prompt
(described as a native speaker vs. an advanced L2 speaker). Factors:

- speaker background: native vs. L2 (between or within, to be decided after
  piloting — within risks making the manipulation transparent)
- sentence type: standard declarative complement vs. marked wh-complement
- predicate: `hope`, `fear`, `wonder`, `know` — so the account is tested
  beyond the one frame it was built on

Describing the speaker fixes the type prior and so switches off the joint
inference over speaker type that `hopewh/speaker_inference.py` is about. A
listener who has been told who is speaking has nothing left to infer about
it, so the two described conditions test only fixed-type listeners.
Measuring the type posterior needs a third condition with no speaker
description, in which participants also judge whether the speaker was a
native speaker of English.

## Items

| Slot | Example values |
| --- | --- |
| predicate | `hope`, `fear`, `wonder`, `know` |
| event noun | `meeting`, `exam`, `interview`, `trip` |
| positive outcome | `goes well`, `turns out okay`, `ends smoothly` |
| wh-frame | `what will happen at the meeting` |

Example triple: `I hope that the meeting goes well.` /
`I hope what will happen at the meeting.` /
`I wonder what will happen at the meeting.`

## Measures

- likelihood: how likely is it that this speaker would say this sentence
  (maps onto S1)
- interpretation: given that the speaker said it, is the speaker expressing a
  hope about the outcome or asking what the outcome will be — a forced choice
  or a slider between the two readings (maps onto the state posterior, and
  hence onto the lexicon weight raised to α; see `docs/model_assumptions.md`)
- acceptability, as a check that the marked items are actually perceived as
  marked

## Exclusions (pilot)

Failed attention check; self-reported insufficient English fluency;
near-constant responding across trials; items with wording problems caught in
a pretest.

## Predictions from the current models

- Likelihood ratings for `hope what S` higher under the L2 description
  (baseline model, robust to parameter choice within the swept ranges).
- Interpretation split for `hope what S`: near-categorical desire reading
  under the native description, graded under the L2 description
  (joint-inference model). If the split does *not* move with the speaker
  description, the type-dependent-lexicon assumption is wrong and the
  interpretation shift would have to come from somewhere else — that is the
  most informative possible failure.
- `wonder what S` and `hope that S` ratings should not move much with
  speaker description; if they do, the manipulation is doing something
  broader than the model represents.

## Analysis rehearsal

`scripts/simulate_pilot.py` writes seeded synthetic ratings through the same
summary pipeline a real pilot would use (`notes/synthetic_pilot.md`). It
checks the workflow, nothing more; a real sample-size decision needs a
simulation with participant- and item-level variance components, which does
not exist yet.
