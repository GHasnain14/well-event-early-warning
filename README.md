# Early warning of undesirable events in offshore oil wells

An alarm that a control room would be willing to keep switched on: it should catch problems in a well early, on wells it has never seen, without crying wolf several times a day.

I work on wellhead control panels and shutdown systems, so I built this the way a plant alarm is judged, not the way a machine learning benchmark usually is. Besides accuracy I measure:

- **false alarms per well per day**, because operators learn to ignore an alarm that fires too often;
- **detection delay**, minutes from the moment an event starts until the alarm comes on;
- **warning time**, minutes between the alarm and the point where the event is fully developed.

## Data

[3W Dataset 2.0.0](https://github.com/petrobras/3W) by Petrobras (data CC BY 4.0): 1 Hz sensor records from offshore wells, labelled by experts as normal, event developing (transient) or event fully developed (steady state). I use only the **real** records: 744 instances from 40 wells, about 7,900 hours, resampled to 1 minute. Simulated and hand-drawn instances are left out.

Severe slugging and flow instability are left out because the dataset only records them once they are already fully developed, so there is no start to warn about.

## Method

1. **Sensors.** The 11 process measurements that most wells have: pressures (TPT, PDG, annulus, upstream of the production choke, downstream of the gas-lift choke), temperatures, gas-lift flow and the two choke openings. Valve state columns are dropped, so the alarm cannot simply read "DHSV closed" from a status bit.
2. **Features that only look backwards.** Changes over the last 5, 15 and 60 minutes, rolling variability, and deviation from the well's own baseline (its first 30 minutes, which are assumed to be normal). Absolute levels are left out because every well runs at different pressures. A unit test checks that changing the future never changes a past feature.
3. **Model.** Gradient-boosted trees (scikit-learn) scoring each minute as normal or abnormal.
4. **Alarm logic.** The alarm comes on when the score stays above the threshold for 3 minutes in a row, like an on-delay timer on a PLC alarm.
5. **Testing on unseen wells.** 5-fold cross-validation grouped by well: every test well is new to the model. Inside each training set, the threshold is chosen from out-of-fold scores so that false alarms stay under **1 per well per day**, and then applied unchanged to the test wells.

## Results

All numbers are from wells the model never saw in training.

**False alarms:** 64 in 169 well-days of normal operation, **0.38 per well per day**, under the 1 per day target. The rate varied between folds, from 0 to 1.5 per day, so a threshold set on some wells does not fully carry over to others.

**Detection, by event type:**

| Event | Instances | Detected | Median delay after start | Alarm before fully developed |
|---|---|---|---|---|
| Spurious closure of DHSV | 20 | **100%** | 7 min | 100% |
| Hydrate in production line | 14 | **79%** | 15 min | 92% |
| Scaling in PCK | 36 | 42% | 20 h | 60% |
| Rapid productivity loss | 8 | 25% | 6 h | 40% |
| Abrupt increase of BSW | 4 | 0% | | |
| Quick restriction in PCK | 4 | 0% | | |
| Hydrate in service line | 13 | 0% | | |
| **All scored events** | **99** | **48%** | 18 min | 62% |

The detector is reliable for events with a sharp pressure signature: the DHSV closing and hydrates building in the production line. It is weak for slow events (scaling develops over days), and blind to events that show up mostly in variables it does not use (water cut for BSW) or that are rare in the data.

![Trade-off](results/tradeoff.png)

The curve shows the price of each extra detection. Allowing about 1 false alarm per well per day would catch roughly 60% of events; allowing 8 would catch 89%. The red point sits slightly off the curve because each fold used its own threshold.

![Example](results/example_dhsv.png)

An example on an unseen well. The downhole pressure (PDG) drops to zero long before the event, most likely a sensor fault, and the alarm correctly ignores it. When the DHSV closes (orange line) the score jumps within minutes and the alarm comes on well before the event is labelled fully developed (red line).

## Baselines and an ablation

To see how much the model adds, `src/baselines.py` runs four simpler variants under exactly the same protocol (same folds, same threshold rule, same 3-minute alarm):

- **Rule, largest deviation:** alarm on the biggest deviation of any sensor from the well's own baseline. No learning.
- **Rule, largest 15-minute change:** the same idea on the change over the last 15 minutes.
- **Logistic regression** on the same features.
- **Trees without the baseline features** (an ablation).

Intervals are 95% ranges from resampling the 40 wells (5,000 resamples).

| Method | False alarms per well-day | Events detected |
|---|---|---|
| Rule, largest deviation | 0.82 (0.36 to 1.56) | 57% (38 to 79) |
| Rule, largest 15-minute change | 0.84 (0.20 to 1.82) | 32% (18 to 52) |
| Logistic regression | 0.43 (0.06 to 1.38) | 27% (15 to 46) |
| Gradient-boosted trees (main model) | 0.38 (0.00 to 1.12) | 48% (32 to 67) |
| Trees without baseline features | 0.10 (0.01 to 0.25) | 25% (9 to 46) |

The methods end up at different false-alarm rates, so the fair comparison is detection at the same false-alarm budget, read from a threshold sweep on the pooled unseen-well scores (chosen after the fact, the same for every method):

| False alarms allowed per well-day | Rule, largest deviation | Trees | Trees without baseline | Logistic regression |
|---|---|---|---|---|
| 0.38 | 41% | 41% | 15% | 30% |
| 1.0 | 59% | 62% | 28% | 44% |
| 2.0 | 79% | 68% | 28% | 60% |

What this shows:

- The well's own baseline carries most of the signal. Without those features the trees detect 28% instead of 62% at 1 false alarm per well-day (95% interval for the difference: 11 to 56 points).
- The trees do not clearly beat the rule that uses no learning. At 1 per day they detect 62% against 59%, and the 95% interval for that difference runs from 35 points in favour of the rule to 30 in favour of the trees. With 40 wells and 99 events the data cannot separate them.
- A threshold set on training wells did not carry over to new wells in two of five folds, for the trees and for the rule alike.

Tables are in `results/baselines/`. Run it with `cd src && python baselines.py` after the main pipeline (about 13 minutes on a laptop CPU).

## Limitations

- Only 40 wells, and some event types have 4 to 14 real instances. The per-event percentages are rough.
- The baseline assumes the first 30 minutes of each record are normal. A real system would use the well's recent history instead.
- Events that start within the first 60 minutes of a record, or without 30 normal minutes before them, are not scored.
- One model detects all events; it does not say which event is happening. Diagnosis is the natural next step.

## Run it

```bash
git clone https://github.com/petrobras/3W.git ../3W     # about 2 GB
pip install -r requirements.txt
./run_all.sh        # about 10 minutes on a laptop CPU
pytest -q
```

## Files

```
src/prepare.py       3W Parquet (1 Hz) to 1-minute records, real instances only
src/features.py      backward-looking features and the well baseline
src/alarms.py        on-delay alarm logic, false alarms, detection delay and warning time
src/evaluate.py      leave-wells-out evaluation with the threshold set on training wells
src/make_figures.py  trade-off curve and example
tests/               alarm logic and feature causality tests
results/             report, per-event timings, figures
```

Data: R. E. V. Vargas et al., "A realistic and public dataset with rare undesirable real events in oil wells", *Journal of Petroleum Science and Engineering* 181 (2019) 106223, and the 3W Dataset 2.0.0 paper (arXiv:2507.01048).
