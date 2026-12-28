[Back to the README](../README.md)

# Module 1: Scan Engine

The foundation of the project. It turns unreadable raw frames into a structured, correlated diagnostic report.

## Components

VIN decoder. Decodes manufacturer, model year and country of origin from the 17-character VIN, using local World Manufacturer Identifier tables with the NHTSA public API as an enrichment fallback.

CAN parser. Reads raw CAN logs in the HCRL Car-Hacking format, computes bus-level statistics (frame rate, unique identifiers, per-ID frequency), and surfaces anomalies directly. For example, the injected high-priority 0x0000 flood used in denial-of-service attacks stands out immediately in the identifier distribution.

Multi-brand DBC decoder. Translates raw payload bytes into named physical signals using OpenDBC databases. The decoder is brand-agnostic by construction: the same engine decodes any manufacturer once the corresponding DBC is supplied. It has been exercised on Hyundai, Toyota, Volkswagen, Ford and Tesla databases, and loads malformed DBC files in a permissive mode instead of failing the whole scan.

Signal extraction pipeline. Automatically selects the best-matching DBC by measuring identifier coverage against the observed traffic, extracts full time-series for every decoded signal, validates values against physical plausibility ranges, and exports the result to Parquet for downstream modules.

DTC reader. Interprets OBD-II diagnostic trouble codes with structural decoding of the code itself (system, standardized versus manufacturer-specific, subsystem) and enriches known codes with bilingual French and English descriptions, severity ranking and likely causes.

UDS stack. A faithful implementation of the real diagnostic protocol chain:

- ISO-TP (ISO 15765-2) transport layer: segmentation of long messages into CAN frames, reassembly, sequence-number validation and flow control.
- UDS ECU simulator (ISO 14229): DiagnosticSessionControl, ReadDataByIdentifier, ReadDTCInformation with multiple sub-functions, ClearDiagnosticInformation, and freeze-frame snapshots stored per fault.
- UDS client: runs a complete diagnostic scan through the ISO-TP layer and interprets the results, including per-fault status bits.

Report generator. Unifies every component into a single report containing vehicle identity, an overall health score, a severity-ordered repair plan with indicative effort estimates, and a quantitative correlation between each fault's freeze-frame conditions and the observed live-signal distribution. Reports are exported in both JSON (machine-readable, consumed by later modules) and Markdown (human-readable).

## Context-aware diagnosis

The report links each fault to the conditions under which it was recorded and checks those conditions against the live data actually observed in the log:

[P0301] Cylinder 1 misfire
Context: at idle, engine warm, vehicle stationary
RPM = 617 vs observed live range [596, 662], z = 0.01 -> consistent with the log

[P2002] Diesel particulate filter efficiency below threshold
Context: high load, engine warm, moving at 70 km/h
RPM = 2400 vs observed live range [596, 662] -> conditions absent from this log


The correlation layer is deliberately conservative: it only computes a z-score when the signal actually varies, and reports a constant-signal note otherwise, rather than emitting a meaningless statistic.

## Results on real data

Running the extraction pipeline on the HCRL dataset produces the following, using only open data and the OpenDBC databases:

- Automatic DBC selection identifies hyundai_i30_2014.dbc as the best match at 80 percent CAN-identifier coverage, compared with 28 percent for a wrong-variant database. The automatic selection is what makes the difference.
- Roughly 863,000 datapoints are extracted across 252 named signals.
- Decoded values are physically consistent: engine speed around 617 rpm at idle, coherent torque values, realistic temperatures.
- The physical-validation layer distinguishes genuine measurements from non-populated sensors. An unfilled fuel-temperature signal reading its scale floor is flagged rather than reported as a real minus-forty-eight-degree reading.

These figures come from a generic DBC applied to a different vehicle variant than the one that produced the log, which is precisely why coverage is partial and why the tooling reports coverage explicitly.

## Note on data and simulation

The CAN decoding and signal extraction operate on real recorded vehicle traffic. The UDS diagnostic exchange runs against a simulated ECU that responds according to ISO 14229, because the public CAN dataset does not contain diagnostic-session traffic. This separation is intentional and stated explicitly so that nothing in the pipeline is presented as more than it is.
