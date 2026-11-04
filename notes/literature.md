# Reading notes

Working notes tying the modeling choices to the literature. Organized by what
each strand contributes to the model, not by area.

## Why RSA at all

Frank & Goodman (2012, *Science*) and Goodman & Frank (2016, *TiCS*) set up
the basic move: interpretation as inference about why a speaker chose this
utterance over the alternatives. Degen's (2023, *Annual Review of
Linguistics*) survey is the sharpest on the discipline this requires — costs,
priors, and alternative sets have to be independently motivated or the model
can fit anything. That criticism applies directly to this project: the
parameter table in `docs/model_assumptions.md` exists because of it, and most
entries currently say "hand-set".

## Listeners reasoning about who is speaking

The joint-inference model is the project's answer to a gap in the fixed-type
setup, and it has clear antecedents:

- Bergen, Levy & Goodman (2016, *Semantics and Pragmatics*): lexical
  uncertainty, in which the listener infers the speaker's lexicon together
  with the intended meaning; it also derives M-implicatures, where a costly
  form carries a marked meaning. The joint listener here is that model with
  two lexicons tied to speaker types, each type also carrying its own costs
  and message prior.
- Gibson et al. (2017, *Psychological Science*): listeners interpret
  implausible sentences from foreign-accented speakers more charitably,
  modeled as a noisy channel with a higher inferred error rate. Same shape as
  here — the attributed production model changes, so the interpretation
  changes.
- Fairchild & Papafragou (2018, *Cognition*): pragmatic inferences (scalar
  implicatures) are weakened when the speaker is non-native. In RSA terms the
  listener discounts the speaker's choice as less informative.
- Lev-Ari & Keysar (2010, *JESP*): accent alone changes how utterances are
  evaluated, so a type prior conditioned on surface evidence is not an exotic
  assumption.
- Schuster & Degen (2020, *Cognition*): listeners adapt to speaker-specific
  usage of uncertainty expressions, which is the within-speaker version of the
  same inference.
- Mayn, Loy & Demberg (2025, *Open Mind*): beliefs about the speaker's
  reasoning ability, with children and adults as speakers, change pragmatic
  interpretation. Their speaker types differ in reasoning ability; here both
  types reason at the same α and differ in lexicon and production parameters.
- Naszadi, Oliehoek & Monz (2024, *EMNLP*): communication between speakers
  and listeners at different pragmatic levels, that is, different depths of
  RSA recursion. Recursion depth is another dimension of speaker type, which
  this model holds fixed.

None of these model complement-selection errors specifically; the marked
hope-wh frame is a harder test because the "error" is syntactic and the
competing reading (`wonder`-like) is a different speech act, not just a
weaker one.

## Complement selection and embedded questions

Uegaki & Sudo (2019, *Natural Language Semantics*, "The *hope*-wh puzzle")
is the paper this construction points straight at: they derive the
anti-rogativity of non-veridical preferential predicates like `hope` from
the semantics, arguing that combining such predicates with interrogative
complements yields systematically trivial meanings. That raises the stakes
for the transfer story used here. If `hope + wh` is out for a principled
semantic reason rather than as an arbitrary selection fact, then attributing
an L2 lexicon that licenses the frame means attributing a reanalysis of the
predicate's meaning (or of the complement's), not just a relaxed
subcategorization frame — worth being explicit about before the pilot, since
it changes what the "wonder-like reading" would even be. It also makes the
predicate comparison a real test: their account covers the whole
non-veridical preferential class, so `fear` and `wish` should pattern with
`hope`, while veridical `know` and rogative `wonder` should not.

White (2021, *Semantics and Pragmatics*) reports corpus and acceptability
evidence that `hope` and `fear` can take interrogative complements in some
contexts, which bears on the native lexicon's row `(1, 0)` and is worth
reading against the semantic account above. The COCA counts released with it
supply the corpus-informed native prior
(`data/white2021_complementizer_counts.csv`): summed over tense, aspect,
modal, transitivity and polarity, `hope` takes `whether` once against 24,995
`that` complements, `fear` twice against 5,945, and `wonder` 4,654 times
against 1,083.

Grimshaw (1979) for why predicates select complement types at all; Lahiri
(2002) for why embedded interrogatives are not interchangeable with
declarative complements. The model's cartoon of this — one truth-table row
per speaker type — is obviously not a syntactic account. The point it
preserves: for a native speaker `hope + wh` is a selection violation, so if
produced it must be a marked way of expressing hope, whereas for an L2
speaker it can be a genuine composition of hope-meaning with a question, via
transfer. Which L1s actually license the relevant frame is an empirical
question worth checking before the transfer story is leaned on (Mandarin
希望 + embedded question is one candidate to look at properly).

## L2 pragmatics background

Kasper & Rose (2002) and Slabakova (2010) for the general point that
pragmatic and semantic development in L2 come apart from lexical knowledge;
Roberts, Gullberg & Indefrey (2008, *Studies in Second Language Acquisition*) as a
concrete case of L2 interpretation differing with all words known. For this
project the L2 speaker is only ever a model in the listener's head — no claim
is made about actual L2 grammars, only about what listeners attribute.
