# Selective admission on fixed anomaly scores

This repository evaluates a score stream and reproduces the stationary controls in Tables S6 and S7 of *When a Network Intrusion Detector Calibrates Its Threshold on Its Own Non-Alerts*. It contains no traffic, private score files, pretrained models or training pipeline. The stationary run is self-contained.

## Run

Use CPython 3.13.7 and a fresh virtual environment. Run these commands in this directory using the environment's Python.

~~~sh
python -m pip install -r requirements.txt
python -m pytest -q
python smoke.py
python simulator.py --workers 4 --out results
python verify_outputs.py results
~~~

The simulator emits stationary, S6 and S7 as both CSV and JSON. Seeds 100000–100511 each generate 34,560 binary64 PCG64 Uniform(0,1) scores. Within each seed all four starts share the same draws. The historical reference is an initial quantile only. Population 2% should give a 45.067% mean, 1.050 pp sample SD and 0.046 pp SE. Normal Monte Carlo limits use the 0.975 standard-normal quantile. Replicate percentiles use linear interpolation. S7 averages each stream's full-occupancy mean, median and maximum separately. A smaller --streams option is for testing only.

## Evaluate local scores

~~~sh
python evaluate.py august.csv --scorer IF --out if_metrics.json
python evaluate.py august_ae.csv --scorer AE --out ae_metrics.json
~~~

Input columns are timestamp (ISO, one row per minute in ascending order), score (round-trip binary64) and target (0 or 1). Include the whole mixed sequence. These commands compare all four policies. Running additional policies on other scores is a user-defined analysis. The original August AE evidence covers STATIC and PB only. Per-policy rates here are fractions. Undefined ratios are null. Day deletion keeps the original alert paths and reports recall changes only for active-day deletions. A gap of g joins runs with at most g intervening quiet minutes, including across midnight.

The IF seed-7 cutoff is 0.47554924050102915 and the AE cutoff is 5.232217579782607. Larger scores are more anomalous. Use the negated Isolation Forest score_samples output or the unsquared Euclidean AE reconstruction residual in standardized coordinates. Obtaining identical scores requires the original scoring artifacts. No detector fitting is performed.

## Rule

Issue the alert at score >= applied cutoff. PB admits only a score strictly below it. All accepts every finite observation. Oracle needs an immediate true-negative mask. STATIC never updates. Inputs must be finite. Evict the oldest entry if full, then append. Beginning with admission 120, select the max(1, floor(0.02 n))-th largest of n retained entries (capacity 720) and use its binary64 successor toward positive infinity at the next tick. Rejection leaves state intact. Age is measured after the decision. Only full-buffer ages enter summaries. Never enable floating-point transformations that change equality or successor semantics.

## Retrieve UGR'16 v2 separately

Use the dataset authors' [FCParser feature repository](https://github.com/josecamachop/UGR16_FeatureData) and select the MATLAB variant UGR16v2.mat under matlab, with 134 features. Verify the file SHA-256 against 48d8926c7a321a22fc17a7e10f68a7f02fe4d216693268d9be27796f9af93b49. If the digest differs, resolve the version before comparing results. Observe provider terms and cite the dataset and feature publications listed there. The [UGR project](https://nesg.ugr.es/nesg-ugr16/index.php) describes the original traffic.

The feature order is in features_134.txt, one name per line in var_l order. X/Y are training features and labels. The first 68,783 training rows are fit, the next 14,739 calibration. The remaining 14,740 training rows were unused. Of test/Yt, the first 8,640 minutes are validation and the remaining 34,560 are August 3–26 evaluation. Check obs_l and obs_lt for timestamps. Target is 1 when any DOS, SCAN11, SCAN44 or NERISBOTNET count is positive. The other four columns BLACKLIST, ANOMALY_IDPSCAN, ANOMALY_SSHSCAN and ANOMALY_SPAM are context only. A target negative is not necessarily benign.

## License

Released under the MIT License (see LICENSE). This repository does not redistribute UGR'16 v2 data or archived private score streams; third-party dataset provider terms govern UGR'16 v2 access.
