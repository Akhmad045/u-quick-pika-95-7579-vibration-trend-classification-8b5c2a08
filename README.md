# Vibration Trend Classification and Onset Estimation

[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/c/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/Akhmad045/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rank.svg)](https://make.fun/c/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/Akhmad045/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/reward.svg)](https://make.fun/c/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

A make.fun bounty entry for
[Vibration Trend Classification and Onset Estimation](https://make.fun/c/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
($20 winner-takes-all, deadline 6 Dec 2026 14:00 UTC).

`main.py` (Python 3.13 standard library only) reads one irregularly sampled
vibration series and classifies its trend — `sustained_rise`, `step_stable`,
`spike_recovery`, `no_change`, or `insufficient_data` (rules A/B/C) — and
estimates the onset of any change. It handles floor readings from inactive
periods, sensor glitches, gaps, restart transients, recurring operating
levels, and daily/weekly cycles, and runs in well under the 1.2 s cap even
for 30,000 readings.

It passes all 8 public examples (label + onset) and 27/27 synthetic tests
covering every label, rules A/B/C, and the temporary-effects spread.

Built with [make.fun](https://make.fun/?ref=4g7knchf) — referral code `4g7knchf`.
