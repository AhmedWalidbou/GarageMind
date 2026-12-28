[Back to the README](../README.md)

# Module 2: Anomaly Benchmark Lab

Benchmarks anomaly-detection models on real CAN intrusion data (HCRL Car-Hacking dataset: DoS, Fuzzy, gear spoofing, RPM spoofing), under a protocol designed so that results are comparable and reproducible.

## Protocol

Every model is evaluated on exactly the same data under the same rules:

- Frames are parsed with a variable-DLC-aware loader (the flag is the last field of each row, not a fixed column), then enriched with per-frame features: log1p inter-arrival time, rolling CAN-ID frequency, DLC and the 8 zero-padded payload bytes.
- The train/test split is temporal and performed on frames before windowing. Overlapping sliding windows (64 frames, stride 32) would leak identical frames into both sets under a random split.
- Models are calibrated label-free: thresholds are percentiles of the anomaly scores on normal training windows only, with the same ~2 percent false-alarm budget for every model.
- One fixed seed, identical windows for every model, shared metric code. Re-running the benchmark reproduces the published numbers to the fourth decimal.

## Models

LSTM autoencoder with bilateral thresholds. A seq2seq autoencoder trained on normal traffic only, scoring windows by reconstruction error. The naive rule "attack = high reconstruction error" failed spectacularly on DoS (ROC-AUC 0.056, a near-perfectly inverted ranking): a flood hammers one ID with constant payloads, producing traffic more regular than normal and therefore easier to reconstruct. The corrected rule is bilateral: a window is anomalous if its error leaves the normal P1-P99 band in either direction. That failure analysis is documented in the module docstring and kept in the code history.

Isolation Forest baseline. A classical model on aggregated window statistics (mean, std, min, max per feature). Temporal order inside the window is deliberately discarded: the baseline measures how much of the signal is captured by distributional statistics alone.

## Results (500k frames per dataset, seed 42)

| Model | Attack | Precision | Recall | F1 | ROC-AUC |
|-------|--------|-----------|--------|-----|---------|
| lstm_ae | DoS | 0.956 | 0.599 | 0.7365 | 0.9073 |
| iforest | DoS | 0.9933 | 0.9949 | 0.9941 | 0.9995 |
| lstm_ae | Fuzzy | 0.9894 | 0.9918 | 0.9906 | 0.9991 |
| iforest | Fuzzy | 0.9847 | 0.9995 | 0.9921 | 0.9999 |
| lstm_ae | Gear | 0.9644 | 0.3615 | 0.5259 | 0.869 |
| iforest | Gear | 0.9886 | 0.9993 | 0.9939 | 0.9998 |
| lstm_ae | RPM | 0.9909 | 1.0 | 0.9954 | 1.0 |
| iforest | RPM | 0.9834 | 0.9996 | 0.9914 | 0.9997 |

## Findings

The headline result is that the 40-line classical baseline beats the LSTM autoencoder on F1 for three of the four HCRL attacks, including the autoencoder's weak spot (gear spoofing: F1 0.99 versus 0.53). The autoencoder is marginally ahead on RPM spoofing only (0.995 versus 0.991). The mechanism is clear: HCRL attacks are massive injections, so the feature distribution inside an attacked window is violently shifted and aggregated statistics suffice; the autoencoder averages its reconstruction error over the window and is diluted by mixed windows. This matches the published observation that HCRL attacks are easy enough that they do not discriminate between detection methods.

The honest conclusion, and the design principle for the rest of the module: sequence models must justify their complexity, and they can only do so on stealthy attacks. The planned extension evaluates the same protocol on the ROAD dataset (ORNL), whose flam-delivery fabrication and masquerade attacks inject single frames with legitimate IDs, precisely the regime where distributional statistics are expected to fail.

Full metrics, configurations and confusion matrices are versioned in `results/benchmark_attacks.json`.

## Reproducing

```bash
# Train and evaluate the LSTM AE on DoS with saved model and metrics
python -m src.anomaly.train_lstm_ae

# Full multi-model benchmark on all four attacks
python -m src.anomaly.evaluate_attacks
```
