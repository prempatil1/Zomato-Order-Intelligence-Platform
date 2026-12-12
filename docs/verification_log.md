# Verification log

## Part E Task 1 — FastAPI application

The student ran these commands from the repository root in the activated Windows PowerShell environment.

~~~powershell
python -m pip install -c requirements.txt fastapi==0.136.1 starlette==1.3.1
~~~

Relevant installation completion output:

~~~text
Successfully installed fastapi-0.136.1 starlette-1.3.1
~~~

~~~powershell
$env:PYTHONPATH = "."
python -m pip check
~~~

~~~text
No broken requirements found.
~~~

~~~powershell
python tests/api_checks.py
~~~

~~~text
GET /: HTTP 200
GET /health: HTTP 200
GET /info: HTTP 200
POST /predict/eta: HTTP 200
POST /predict/cancel-risk: HTTP 200
POST /predict/eta: HTTP 200
POST /predict/cancel-risk: HTTP 200
POST /predict/eta: HTTP 200
POST /predict/cancel-risk: HTTP 200
POST /predict/eta: HTTP 200
POST /predict/cancel-risk: HTTP 200
POST /predict/eta: HTTP 200
POST /predict/cancel-risk: HTTP 200
 test_index   offline_eta       api_eta  eta_difference  offline_probability  api_probability  probability_difference  flag_equal
          0 49.8088201224 49.8088201224               0       0.019326141801   0.019326141801                       0        True
          1 58.9805466517 58.9805466517               0       0.198574255867   0.198574255867                       0        True
          2 57.4867603151 57.4867603151               0      0.0112912890058  0.0112912890058       8.67361737988e-18        True
          3 37.6446155898 37.6446155898               0     0.00726487682351 0.00726487682351                       0        True
          4  58.292238002  58.292238002               0       0.526086707481   0.526086707481       2.22044604925e-16        True
Maximum absolute ETA difference: 0.0
Maximum absolute probability difference: 2.220446049250313e-16
Supplemental inclusive-threshold boundary check (controlled probability):
POST /predict/cancel-risk: HTTP 200
/predict/eta, items=0: HTTP 422
/predict/eta, unsupported weather: HTTP 422
/predict/eta, null weather: HTTP 422
/predict/eta, missing weather: HTTP 422
/predict/eta, target field: HTTP 422
/predict/cancel-risk, items=0: HTTP 422
/predict/cancel-risk, unsupported weather: HTTP 422
/predict/cancel-risk, null weather: HTTP 422
/predict/cancel-risk, missing weather: HTTP 422
/predict/cancel-risk, target field: HTTP 422
Loading weights: 100%|█████████████████████████████████████████████████████████████████████████████████████████████████| 290/290 [00:01<00:00, 200.15it/s]
Loading weights: 100%|████████████████████████████████████████████████████████████████████████████████████████████████| 103/103 [00:00<00:00, 3678.62it/s]
Loading weights: 100%|████████████████████████████████████████████████████████████████████████████████████████████████| 105/105 [00:00<00:00, 2100.04it/s]
POST /support/ask: HTTP 200
Support outcome: generated
POST /support/ask: HTTP 200
Support outcome: input_block
Supplemental simulated missing security-classifier cache:
POST /support/ask: HTTP 200
Support outcome: resource_unavailable
Part E Task 1 API checks passed.
~~~

The command returned to the PowerShell prompt after its final success message with no traceback. A separate numerical exit code was not captured. The five-row comparison and injection test exercised the real application. The supplemental threshold-boundary and missing-cache checks used mocks.

### Working-copy model hashes

~~~powershell
Get-FileHash -Algorithm SHA256 -LiteralPath models/eta_pipeline.joblib,models/cancel_pipeline.joblib
~~~

| Artifact | Student-verified SHA-256 |
|---|---|
| models/eta_pipeline.joblib | `82b5427f29130cbc1fc97915feee12521205b31d370a6bf84e8a6f9b01f91189` |
| models/cancel_pipeline.joblib | `0b4a4445dfe94e27bb50b44240e03bd8756aa55a12261c8e89d150dfff8c6ab0` |
