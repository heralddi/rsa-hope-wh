# Hope-wh under speaker uncertainty

I built a Rational Speech Act (RSA) model around the sentence *I hope what will happen*. The listener works out what the speaker means and whether they are a native or advanced L2 speaker of English.

In the model, differences in how often the two speaker types use this form change the inferred background. To change the inferred meaning, the model also needs to allow an information-seeking reading for the L2 speaker. The parameters are set by hand. A [proposed judgment study](notes/study_design.md) would ask people about both the likelihood of the sentence and what it means to them.

![How the listener’s interpretation changes with the L2 lexicon weight](figures/lexicon_sweep.svg)

The [model walkthrough](docs/model_walkthrough.md) has the cost and prior sweeps and the comparison using corpus counts from White (2021). The [model assumptions](docs/model_assumptions.md) give the equations and parameter choices. There is also a [notebook](notebooks/RSA_Non_Veridical_L2.ipynb) and a [synthetic pilot](notes/synthetic_pilot.md).

## Run it

Requires Python 3.10 or later.

```bash
python -m pip install -e '.[dev,figures]'
python -m pytest
python scripts/make_figures.py
python scripts/report_numbers.py
```

The model is in `hopewh/`. The counts for the native-speaker prior are in [data](data/white2021_complementizer_counts.csv). Run `python scripts/simulate_pilot.py` to try the analysis on synthetic ratings.
