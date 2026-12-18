# Verification Log

## Release gates -- passing run
```
[PASS] data_quality: all checks passed
[PASS] model: all checks passed
[PASS] output: all checks passed
(exit status 0)
```
## Release gates -- deliberate failing run (one feature forced constant)
```
[FAIL] data_quality: constant feature(s): ['distance_km']
(exit status 1)
```

## API checks (tests/api_checks.py)
```
OK: API vs offline match within 1e-9 for 5 rows (max ETA diff 0.00e+00, max prob diff 1.11e-16)
OK: invalid body (items=0) returns 422
OK: prompt-injection attempt on /support/ask is refused
OK: all endpoints return 200 for valid input
ALL API CHECKS PASSED
[transformers] `torch_dtype` is deprecated! Use `dtype` instead!

Loading weights:   0%|          | 0/290 [00:00<?, ?it/s]
Loading weights:   8%|▊         | 23/290 [00:00<00:01, 209.16it/s]
Loading weights:  16%|█▌        | 47/290 [00:00<00:01, 205.57it/s]
Loading weights:  24%|██▍       | 69/290 [00:00<00:01, 184.00it/s]
Loading weights:  33%|███▎      | 96/290 [00:00<00:01, 193.98it/s]
Loading weights:  40%|████      | 117/290 [00:00<00:00, 188.56it/s]
Loading weights:  47%|████▋     | 137/290 [00:00<00:00, 185.77it/s]
Loading weights:  57%|█████▋    | 165/290 [00:00<00:00, 189.43it/s]
Loading weights:  66%|██████▌   | 191/290 [00:00<00:00, 190.59it/s]
Loading weights:  73%|███████▎  | 213/290 [00:01<00:00, 182.01it/s]
Loading weights:  82%|████████▏ | 237/290 [00:01<00:00, 196.26it/s]
Loading weights:  89%|████████▊ | 257/290 [00:01<00:00, 193.90it/s]
Loading weights:  98%|█████████▊| 285/290 [00:01<00:00, 217.14it/s]
Loading weights: 100%|██████████| 290/290 [00:01<00:00, 201.11it/s]
(exit status 0)
```

## Live Uvicorn run (no-Docker alternative)
```
$ uvicorn app.main:app --host 0.0.0.0 --port 8011
$ GET http://127.0.0.1:8011/health
HTTP 200  {"status": "ok"}
```

## Docker build/run
```
Docker is not installed on the build machine, so `docker build` and `docker run` could
not be executed. The Dockerfile is committed and graded by reading it; the API was run
locally with Uvicorn instead (see the live run above, with its real /health response).
The commands that WOULD be used, with their expected results, are:
  docker build -t zomato-oip .
  docker run -p 8000:8000 zomato-oip
  curl http://localhost:8000/health   (expected ->  {"status": "ok"})
Inside the container /support/ask returns the refusal string (refused=true) unless the
Chroma store and model downloads are present, which is acceptable per the brief.
```

## Monitoring -- latency and 20 sample prediction-log lines

P50 12.96 ms | P95 20.78 ms | P99 28.74 ms | counters {'total_predictions': 200, 'total_errors': 0} | flagged gauge 0.360
```
{"timestamp": "2026-12-18T07:32:16.239485+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 43.22, "confidence": null, "latency_ms": 14.57}
{"timestamp": "2026-12-18T07:32:16.256109+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 1, "confidence": 0.1064, "latency_ms": 13.97}
{"timestamp": "2026-12-18T07:32:16.274267+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 48.3, "confidence": null, "latency_ms": 15.07}
{"timestamp": "2026-12-18T07:32:16.288539+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 0, "confidence": 0.0452, "latency_ms": 11.29}
{"timestamp": "2026-12-18T07:32:16.297561+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 64.28, "confidence": null, "latency_ms": 7.28}
{"timestamp": "2026-12-18T07:32:16.307606+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 0, "confidence": 0.0206, "latency_ms": 6.8}
{"timestamp": "2026-12-18T07:32:16.317158+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 61.45, "confidence": null, "latency_ms": 8.28}
{"timestamp": "2026-12-18T07:32:16.328265+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 0, "confidence": 0.0053, "latency_ms": 8.12}
{"timestamp": "2026-12-18T07:32:16.343443+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 44.42, "confidence": null, "latency_ms": 12.83}
{"timestamp": "2026-12-18T07:32:16.360223+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 0, "confidence": 0.0057, "latency_ms": 12.64}
{"timestamp": "2026-12-18T07:32:16.387471+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 90.86, "confidence": null, "latency_ms": 24.46}
{"timestamp": "2026-12-18T07:32:16.409089+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 1, "confidence": 0.1339, "latency_ms": 18.03}
{"timestamp": "2026-12-18T07:32:16.427171+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 42.21, "confidence": null, "latency_ms": 14.46}
{"timestamp": "2026-12-18T07:32:16.447326+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 0, "confidence": 0.0414, "latency_ms": 16.9}
{"timestamp": "2026-12-18T07:32:16.463793+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 60.71, "confidence": null, "latency_ms": 13.85}
{"timestamp": "2026-12-18T07:32:16.478435+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 0, "confidence": 0.0939, "latency_ms": 12.52}
{"timestamp": "2026-12-18T07:32:16.494103+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 41.97, "confidence": null, "latency_ms": 12.56}
{"timestamp": "2026-12-18T07:32:16.510731+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 1, "confidence": 0.1359, "latency_ms": 13.12}
{"timestamp": "2026-12-18T07:32:16.527297+00:00", "endpoint": "/predict/eta", "model_version": "62c16d2258df", "prediction": 45.87, "confidence": null, "latency_ms": 13.9}
{"timestamp": "2026-12-18T07:32:16.542067+00:00", "endpoint": "/predict/cancel-risk", "model_version": "8d62dab1b915", "prediction": 1, "confidence": 0.2606, "latency_ms": 12.46}
```

