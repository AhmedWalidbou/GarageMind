# 🚗 GarageMind

**An agentic vehicle diagnostic copilot: from raw CAN bus frames to a cited, context-aware diagnosis.**

[![Tests](https://github.com/AhmedWalidbou/GarageMind/actions/workflows/tests.yml/badge.svg)](https://github.com/AhmedWalidbou/GarageMind/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.11+-3776AB?logo=python&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)

A fault code on its own is not a diagnosis: the same code can have different causes depending on when it appeared. GarageMind decodes the vehicle's data, reads fault codes with the conditions that triggered them, retrieves similar repair cases, and lets an agent reason over all of it.

## Architecture

```mermaid
flowchart LR
    CAN[CAN logs] --> SCAN[Scan engine<br/>DBC, UDS, DTC, VIN]
    SCAN --> REP[Diagnostic report]
    CAN --> ANO[Anomaly benchmark<br/>LSTM vs Isolation Forest]
    KB[Repair cases FR/EN] --> RET[Hybrid retrieval<br/>dense + BM25 + RRF]
    Q[Mechanic's question] --> AG[ReAct agent<br/>LangGraph]
    SCAN --> AG
    RET --> AG
    AG --> ANS[Diagnosis with cited cases]
```

## Results

| Module | What was measured | Result |
|---|---|---|
| **Diagnostic agent** | Exact tool selection, 15 scenarios | **93%** (14/15) |
| | Hallucinated case citations | **0** |
| | Traps requiring a refusal, declined | **3/3** |
| **Retrieval** | Hit@1 on 25 queries: dense / BM25 / hybrid | 0.88 / 0.92 / **1.00** |
| **Anomaly detection** | F1 on gear spoofing: LSTM / Isolation Forest | 0.53 / **0.99** |

Two results worth reading twice:

- **The simpler model often wins.** Isolation Forest beats the LSTM autoencoder on three of the four attacks, and is nearly level on the fourth.
- **A perfect retrieval score is a limit, not a victory.** With 25 queries, the test set can no longer measure progress.

## Modules

| Module | Status | Details |
|---|---|---|
| Scan engine | Complete | [CAN, DBC, UDS and fault-code decoding](docs/scan-engine.md) |
| Anomaly benchmark | Benchmarked | [Protocol, results on 4 attacks, findings](docs/anomaly-benchmark.md) |
| Repair-case retrieval | Benchmarked | [Dense, BM25 and hybrid compared](docs/retrieval.md) |
| Diagnostic agent | Evaluated | [Design, evaluation, failure analysis](docs/diagnostic-agent.md) |
| Interface and edge model | Planned | |

## Quick start

```bash
git clone https://github.com/AhmedWalidbou/GarageMind.git
cd GarageMind
conda create -n garagemind python=3.11 -y
conda activate garagemind
pip install -e ".[dev]"
```

```bash
# Decode a VIN, offline
garagemind decode-vin WAUZZZ8V1JA123456 --no-api

# Run a full scan and write the report
garagemind scan

# Ask the agent, and show the tools it used
python scripts/build_index.py
garagemind diagnose "P0420 on a Clio 1.5 dCi, engine light on" --trace
```

The agent needs a Mistral key in a `.env` file at the project root: `MISTRAL_API_KEY=your_key_here`.

### Datasets

They are not included in the repository.

- **CAN traffic:** the HCRL Car-Hacking CSV files (`DoS_dataset.csv`, `Fuzzy_dataset.csv`, `gear_dataset.csv`, `RPM_dataset.csv`) go in `data/raw/`.
- **DBC files:** clone comma.ai's OpenDBC into `data/dbc/`.

## Tests

```bash
pytest
```

321 tests, run on every push. They need no API key: the agent is tested against a scripted model. Four integration tests are skipped when the retrieval index has not been built.

## What is real and what is simulated

CAN decoding and anomaly detection run on real recorded traffic. The UDS exchange runs against a simulated ECU that follows ISO 14229, because the public dataset contains no diagnostic session.

## Next steps

1. Widen the repair cases, retrieval queries and agent scenarios.
2. Benchmark on the ROAD dataset, whose attacks are stealthier.
3. Add a dashboard and a quantized model for offline use.

## License

[MIT](LICENSE)
