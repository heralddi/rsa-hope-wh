# Model assumptions

Every number the models depend on, what it encodes, and how well it is
currently justified. "Hand-set" means chosen to be qualitatively reasonable,
nothing more.

## States and messages

Two states — `desire_positive_S` (the speaker wants a positive outcome) and
`uncertain_about_S` (the speaker is mainly seeking information) — against
three messages: `hope_that_S_good`, `wonder_what_S`, and the marked
`hope_what_S`. The state prior is uniform. Collapsing everything a speaker
could be doing into two states is the deepest simplification in the project;
it is what lets the truth tables stay legible, and it is the first thing that
would have to grow in a multi-predicate version.

## Truth tables

The two standard messages are deterministic: `hope_that_S_good` is true only
of the desire state, `wonder_what_S` only of the uncertainty state. The marked
form's row depends on the speaker type (see lexicons below). Deterministic
semantics for the standard messages keeps the listener's state inference
pinned for those messages, which is why the informative quantities in the
baseline model are speaker choices rather than interpretations. A message
that is false of a state gets exactly zero speaker probability for that
state — there is no epsilon smoothing.

## The model, exactly

With `[[m]]` the truth-table row for message `m` (per speaker type where they
differ):

    L0(o | m) ∝ [[m]](o) · P(o)
    S1(m | o) ∝ P(m) · exp(α · (log L0(o | m) − c(m)))
    L1(o | m) ∝ S1(m | o) · P(o)

This is the utterance-prior variant of RSA: messages carry both a prior
`P(m)` and a cost `c(m)`. One consequence should be stated rather than
discovered: at fixed α the two enter S1 only through the product
`w(m) = P(m) · exp(−α · c(m))`, a single effective markedness weight. The
cost sweep and the prior sweep in the README are therefore two views of one
degree of freedom, not two independent results. The parameters are kept
separate because they answer to different data — corpus frequency for the
prior, production difficulty for the cost — but nothing in the current model
can tell them apart. Estimating them separately would need variation in α or
in context; until then the honest reading of the baseline result is "the L2
assumption assigns the marked form a larger w".

The joint listener adds a latent type `t` with its own lexicon and
production parameters:

    L1(o, t | m) ∝ S1(m | o, t) · P(o) · P(t)

## Parameters

| Parameter | Value | Status |
| --- | --- | --- |
| `alpha` (speaker rationality) | 3.0 | Hand-set, within the range fitted RSA models usually land in (see Degen 2023). Note α also rescales costs inside `w(m)` above and is the exponent on the L2 lexicon weight (last section), so it is not independently interpretable here. |
| Marked-message cost, native | 2.0 | Hand-set; direction motivated by markedness, magnitude arbitrary. |
| Marked-message cost, L2 | 0.5 | Hand-set; same status. |
| Message prior, native | (0.49, 0.49, 0.02) | Hand-set. `hopewh/corpus_prior.py` sets it from COCA counts (White 2021) instead, (0.843, 0.157, 0.00003), with `whether` standing in for the wh-frames; see the README. |
| Message prior, L2 | (0.40, 0.40, 0.20) | Hand-set. Learner corpora are the natural source. |
| Type prior P(l2) | swept, default 0.1 | Context-dependent by design; the sweeps show results barely depend on it. |
| L2 lexicon weight λ for `hope_what_S` on the uncertainty state | 0.6 | Hand-set, and the single most consequential number: without it there is no interpretation shift, and with the type posterior near 1 it sets the shift's size through λ^α. An interpretation split identifies λ^α, not the weight on its own (last section). |

## Speaker-type lexicons

The native type's lexicon maps `hope_what_S` only onto the desire state
(row `(1, 0)`): if a native speaker produced the frame at all, it would be as
a marked way of expressing hope. The L2 type's lexicon leaves the marked form
partially compatible with the uncertainty state (row `(1, 0.6)`), on the idea
that the frame can arise from transfer of an L1 pattern in which an
interrogative complement under a hope-like predicate is grammatical. That
transfer story is a hypothesis, not an established fact about any particular
L1, and the value 0.6 has no independent motivation yet.

## What the planned study can identify

Write λ for the L2 lexicon weight, so the L2 row for `hope_what_S` is
`(1, λ)`. With the uniform state prior, L0(desire | hope_what_S) = 1/(1 + λ)
and L0(uncertain | hope_what_S) = λ/(1 + λ). The L2 speaker chooses the
marked form in state o with probability

    S1(hope_what_S | o) = w(hope_what_S) · L0(o | hope_what_S)^α / Z(o)
    Z(o) = Σ_m w(m) · L0(o | m)^α

so `w(hope_what_S)` and the `(1 + λ)^α` terms cancel between the two states:

    S1(hope_what_S | uncertain) / S1(hope_what_S | desire) = λ^α · Z(desire) / Z(uncertain)

With the L2 parameters, Z(desire) = 0.411 and Z(uncertain) = 0.402, a ratio
of 1.021, and both sides equal 0.2206 (`scripts/report_numbers.py` prints
them; `tests/test_headline_numbers.py` checks the identity for other α and
λ). A listener certain the speaker is L2 reads the marked form as desire
with probability 1 / (1 + 0.2206) = 0.819; the joint listener, at a type
posterior of 0.97, gives 0.824. An observed interpretation split therefore
identifies λ^α, not λ on its own: (α, λ) = (1, 0.216), (3, 0.6) and
(10, 0.858) share λ^α = 0.216 and give the joint listener
L1(desire | hope_what_S) = 0.830, 0.824 and 0.822
(`figures/lexicon_sweep_by_alpha.svg`). The judgment study can estimate λ^α;
recovering λ needs an independent estimate of α, which the current design
does not provide.
