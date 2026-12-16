# Verification log

## Part D Task 5 — Sanitizer regression

The student ran `python -m scripts.partD_guardrails --check-only` and recorded exit 0. The original eight published sanitizer examples remain the historical evaluation set. A separate set of 12 regression fixtures and one mocked guarded-response check passed. The cases cover HTTP(S), www, protocol-relative and bare links, FTP and Git+SSH, exact case-insensitive host matching, deceptive hosts, credentials, ports, punctuation, email and number masking, and idempotency. This model-free run did not repeat classifier, RAG or judge inference.

The following SHA-256 values matched before and after the model-free run. The report hash identifies the copy **before** the subsequent documentation edits. Those edits change the report bytes while retaining its evaluation records.

| File | SHA-256 at the sanitizer check |
|---|---|
| `reports/partD_support_assistant.md` | `C902167100D5AD67E6881D3DE2C1383E68785F8E84FD8A728947E9B0BAAC9CB1` |
| `data/judge_human_scores.json` | `12B2339E3AA725F03F990499DA577FF224F8D8969E9444D5F004C719EE1E6C7E` |
| `models/eta_confidence.json` | `3CB19B096DE3C3F20535A4BD5B591581303266B3FED8ED74561D14CCFDF38CD2` |

For reviewed report replay, only Task 3 dense scores and Task 4 top similarities allow absolute differences up to `1e-6`. The writers preserve the original evidence when equivalent. A change to rankings, metrics, answers, context or any Task 4 sweep decision requires re-review.

## Part E Task 1 — FastAPI application

The student ran these commands from the repository root in the activated Windows PowerShell environment. This is the original Task 1 run. [Task 4](#part-e-task-4--structured-logging-and-metrics) records the later API regression with ETA confidence enabled.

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

## Part E Task 2 — Packaging and Docker

**Original Task 2 run on Linux AMD64.** The student executed the following commands in Windows PowerShell. Opening Docker Desktop resolved the initial engine connection failure. The [Task 4 regression](#part-e-task-4--structured-logging-and-metrics) covers the updated image with the ETA confidence configuration.

### Engine availability and recovery

~~~text
docker --version
Docker version 29.7.2, build a7dcaa6

docker version
Client:
 Version:           29.7.2
 API version:       1.55
 Go version:        go1.26.5
 Git commit:        a7dcaa6
 Built:             Wed Aug  5 18:31:33 2026
 OS/Arch:           windows/amd64
 Context:           desktop-linux
failed to connect to the docker API at npipe:////./pipe/dockerDesktopLinuxEngine; check if the path is correct and if the daemon is running: open //./pipe/dockerDesktopLinuxEngine: The system cannot find the file specified.
~~~

After Docker Desktop started, the server responded and confirmed the Linux architecture.

~~~text
docker version
Client:
 Version:           29.7.2
 API version:       1.55
 Go version:        go1.26.5
 Git commit:        a7dcaa6
 Built:             Wed Aug  5 18:31:33 2026
 OS/Arch:           windows/amd64
 Context:           desktop-linux

Server: Docker Desktop 4.89.0 (238018)
 Engine:
  Version:          29.7.2
  API version:      1.55 (minimum version 1.40)
  Go version:       go1.26.5
  Git commit:       6a43e3d
  Built:            Wed Aug  5 18:28:36 2026
  OS/Arch:          linux/amd64
  Experimental:     false
 containerd:
  Version:          v2.3.3
  GitCommit:        aad11006b869517fcd3009450b6f82da282e1a9b
 runc:
  Version:          1.4.3
  GitCommit:        v1.4.3-0-gbb14dabe
 docker-init:
  Version:          0.19.0
  GitCommit:        de40ad0

docker info --format '{{.OSType}}/{{.Architecture}}'
linux/x86_64
~~~

### Measured build

~~~text
docker build -t zomato-order-intelligence:local .
[+] Building 469.5s (16/16) FINISHED                                                                                                  docker:desktop-linux
 => [internal] load build definition from Dockerfile                                                                                                  0.1s
 => => transferring dockerfile: 460B                                                                                                                  0.0s
 => [internal] load metadata for docker.io/library/python:3.12-slim                                                                                   3.3s
 => [auth] library/python:pull token for registry-1.docker.io                                                                                         0.0s
 => [internal] load .dockerignore                                                                                                                     0.1s
 => => transferring context: 520B                                                                                                                     0.0s
 => [ 1/10] FROM docker.io/library/python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016                          15.9s
 => => resolve docker.io/library/python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016                             0.1s
 => => sha256:286d8c291daa64125703b22c3d009462bcae0b630eaa16ad5b934502c4917233 248B / 248B                                                            0.3s
 => => sha256:e3e428093f5e80791498526d73a46eabf0e69575dc10897cf47aa99120e41712 12.12MB / 12.12MB                                                      4.0s
 => => sha256:30cf67d7101c07c55eef20970bc403fbde5f8600c2c4c38b4881a2da4fffb0b6 1.29MB / 1.29MB                                                        5.0s
 => => sha256:40748add9f4f6f944f334cbfc286590d6e93f60fb06f6ee7ffa1b894080ad861 29.84MB / 29.84MB                                                     14.7s
 => => extracting sha256:40748add9f4f6f944f334cbfc286590d6e93f60fb06f6ee7ffa1b894080ad861                                                             0.5s
 => => extracting sha256:30cf67d7101c07c55eef20970bc403fbde5f8600c2c4c38b4881a2da4fffb0b6                                                             0.1s
 => => extracting sha256:e3e428093f5e80791498526d73a46eabf0e69575dc10897cf47aa99120e41712                                                             0.3s
 => => extracting sha256:286d8c291daa64125703b22c3d009462bcae0b630eaa16ad5b934502c4917233                                                             0.0s
 => [internal] load build context                                                                                                                     0.2s
 => => transferring context: 212.44kB                                                                                                                 0.1s
 => [ 2/10] WORKDIR /app                                                                                                                              0.3s
 => [ 3/10] COPY requirements.txt .                                                                                                                   0.1s
 => [ 4/10] RUN python -m pip install --no-cache-dir -r requirements.txt                                                                            398.8s
 => [ 5/10] COPY app/ app/                                                                                                                            0.3s
 => [ 6/10] COPY src/ src/                                                                                                                            0.1s
 => [ 7/10] COPY guardrails/ guardrails/                                                                                                               0.1s
 => [ 8/10] COPY models/ models/                                                                                                                      0.1s
 => [ 9/10] COPY data/ data/                                                                                                                          0.1s
 => [10/10] COPY prompts/ prompts/                                                                                                                    0.1s
 => exporting to image                                                                                                                               49.9s
 => => exporting layers                                                                                                                              39.5s
 => => exporting manifest sha256:13ee47ab6f00dcd866edaf29a7ceff943e12c507900c9a7ecbf7e199dece1c66                                                     0.0s
 => => exporting config sha256:2a377cb70a58f3fbb1b4a281d703ad74ca0981101b037e8aa4294846690f955c                                                       0.0s
 => => exporting attestation manifest sha256:e3b7979cdc615a9b3e84a1aee1c43ee9b0f35e5d773d1f6f28c9854f4c696b64                                         0.0s
 => => exporting manifest list sha256:3ed3a2878adcfa233a3e02b9886fc42c72ef03289c7c6837b1b8c84ee6c7752e                                                0.0s
 => => naming to docker.io/library/zomato-order-intelligence:local                                                                                    0.0s
 => => unpacking to docker.io/library/zomato-order-intelligence:local                                                                                10.2s
~~~

### Container startup, health, Linux dependencies and cleanup

The measured run omitted --rm to retain diagnostic logs. The student explicitly stopped and removed the container and retained the image. The container checks covered startup, health and the listed dependencies. Prediction parity and support requests were outside this run.

~~~text
docker images zomato-order-intelligence
                                                                                                                                       i Info →   U  In Use
IMAGE                             ID             DISK USAGE   CONTENT SIZE   EXTRA
zomato-order-intelligence:local   3ed3a2878adc       3.25GB          833MB

docker run -d --name zomato-api -p 127.0.0.1:8000:8000 zomato-order-intelligence:local
df7fde8ef87a3b9d55d649ee813c94d36758732241aa4838106c8941fe730c16

docker logs zomato-api
INFO:     Started server process [1]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)

docker ps -a --filter "name=zomato-api"
CONTAINER ID   IMAGE                             COMMAND                  CREATED          STATUS          PORTS                      NAMES
df7fde8ef87a   zomato-order-intelligence:local   "python -m uvicorn a…"   44 seconds ago   Up 43 seconds   127.0.0.1:8000->8000/tcp   zomato-api

Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" | ConvertTo-Json -Compress
{"status":"ok"}

docker exec zomato-api python -m pip check
No broken requirements found.

docker exec zomato-api python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA build:', torch.version.cuda)"
PyTorch: 2.15.0+cpu
CUDA build: None

docker exec zomato-api python -c "import xgboost; print('XGBoost:', xgboost.__version__)"
XGBoost: 3.4.1

docker stop zomato-api
zomato-api

docker rm zomato-api
zomato-api
~~~

The image uses Python 3.12 slim and the pinned requirements, including the PyTorch CPU index and CPU build. Building needs registry access for the base image and packages. The build context excludes the Chroma store and downloaded model weights. When these resources are missing, `/support/ask` may return `I don't have information about that. Please contact support.` with `refused=true`. Only the container health request is required for this verification.

### Reproduction procedure — check availability first

For the current image, first follow the [Part E reproduction order](../README.md#part-e--local-prediction-and-support-api) through the monitoring benchmark. Both local and container startup require the verified `models/eta_confidence.json`. Check engine availability from the repository root in Windows PowerShell.

```powershell
docker --version
docker version
```

The first command checks the CLI. An unrecognized command means the CLI is unavailable on PATH. The second command should report both Client and Server. If only Client appears with a connection error, the engine is unreachable. Stop before building if either check fails and retain the exact error for review.

### Build and run with an accessible Linux engine

For convenient reproduction, the command below uses --rm for automatic container cleanup. Run each command after the previous one succeeds. Save the exact package and error if installation fails.

```powershell
docker build -t zomato-order-intelligence:local .
docker run --rm -d --name zomato-api -p 127.0.0.1:8000:8000 zomato-order-intelligence:local
docker logs zomato-api
```

Wait for application startup in the logs before checking the running container and calling the endpoint. The expected health response is `{"status":"ok"}`.

```powershell
docker ps --filter "name=zomato-api"
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" | ConvertTo-Json -Compress
docker stop zomato-api
```

If the container exits early, capture any available logs and the terminal error. The normal run removes stopped containers. If necessary, repeat the run command without `--rm` for diagnosis, then inspect `docker logs zomato-api` before retrying. Remove that diagnostic container with `docker rm zomato-api` once stopped and its logs saved.

### Conditional local fallback — not used for this submission

Use this path only if Docker cannot be installed or used and the reason has been established. Keep the Dockerfile and ignore rules. Record the specific blocker, whether a build was attempted, and the local health response. Linux container compatibility then remains unverified.

In the first terminal with the local environment activated:

```powershell
$env:PYTHONPATH = "."
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In the second terminal after startup:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" | ConvertTo-Json -Compress
```

Stop the local server with Ctrl+C in the first terminal.

## Part E Task 3 — Release gates

The student ran the following commands from the repository root in the activated PowerShell environment. The transcripts include each observed process status.

### Supplemental checks

All 36 fixtures passed. They exercise individual checks without evaluating the held-out models or deciding release.

~~~text
$env:PYTHONPATH = "."
python -m mlops.pipeline_gates --check-only

Model-free checks only (no release decision): PASS
  PASS | binary target
  PASS | reject third class
  PASS | reject missing label
  PASS | reject absent positive class
  PASS | missing target column
  PASS | below 5%
  PASS | exactly 5%
  PASS | constant raw
  PASS | entirely missing
  PASS | valid sparse
  PASS | wrong width
  PASS | transformed nan
  PASS | transformed inf
  PASS | constant sparse column
  PASS | exactly 30% improvement
  PASS | insufficient improvement
  PASS | zero baseline
  PASS | exactly twice prevalence
  PASS | insufficient AP
  PASS | invalid score nan
  PASS | invalid score inf
  PASS | invalid score -inf
  PASS | invalid score -0.01
  PASS | invalid score 1.01
  PASS | wrong score shape
  PASS | inclusive threshold
  PASS | reject incorrect flags [0, 2]
  PASS | reject incorrect flags [0, 0]
  PASS | reject incorrect flags [0, nan]
  PASS | reject incorrect flags [0.0, 1.0]
  PASS | reject incorrect flags [0]
  PASS | reject ETA 0
  PASS | reject ETA -1
  PASS | reject ETA nan
  PASS | reject ETA inf
  PASS | reject ETA -inf

$LASTEXITCODE
0
~~~

### Normal release verification

Both frozen pipelines met the data, performance and output requirements using the default 5% minority minimum. The pandas deprecation warning did not prevent reconciliation with the FINAL experiment record. Only the absolute path prefix has been omitted from the warning.

~~~text
python -m mlops.pipeline_gates
Trusted Lasso and LogisticRegression loaded, matching embedded counts for 240 restaurants and 9568 orders

Data quality: PASS
  PASS | train rows=9568, missing required columns=[]
  PASS | train cancelled requires both 0 and 1, missing=0, outside domain=0
  PASS | train class 0=8942, class 1=626, expected=(8942, 626)
  PASS | train missing, non-finite or non-positive ETA targets=0
  PASS | minority count=626, share=6.54264214%, required >= 5.00000000% (minimum must be in (0, 0.5])
  PASS | raw inputs=10, expected=10 in checkout order, source=['restaurant_id', 'order_ts', 'city', 'items', 'order_value_inr', 'distance_km', 'rider_load', 'weather', 'payment_mode', 'promo_used']
  PASS | raw constant or entirely missing features=[]
  PASS | ETA engineered columns=19, expected=19, fitted name order matches=True
  PASS | ETA engineered constant or entirely missing features=[]
  PASS | ETA transformed shape=(9568, 30), expected=(9568, 30), estimator inputs=30, expected=30
  PASS | ETA transformed names in Part B order
  PASS | ETA after preprocessing missing=0, non-finite=0
  PASS | ETA transformed constant or entirely missing features=[]
  PASS | Cancellation engineered columns=19, expected=19, fitted name order matches=True
  PASS | Cancellation engineered constant or entirely missing features=[]
  PASS | Cancellation transformed shape=(9568, 30), expected=(9568, 30), estimator inputs=30, expected=30
  PASS | Cancellation transformed names in Part B order
  PASS | Cancellation after preprocessing missing=0, non-finite=0
  PASS | Cancellation transformed constant or entirely missing features=[]
mlops/pipeline_gates.py:218: Pandas4Warning: The 'float_precision' argument is deprecated. Use the default float precision instead.
  log = pd.read_csv("experiments/experiment_log.csv", float_precision="round_trip")

Model performance: PASS
  PASS | test rows=2392, missing required columns=[]
  PASS | test cancelled requires both 0 and 1, missing=0, outside domain=0
  PASS | test class 0=2235, class 1=157, expected=(2235, 157)
  PASS | test missing, non-finite or non-positive ETA targets=0
  PASS | P(cancelled=1) shape=(2392,), expected=(2392,), NaN=0, infinite=0, outside [0, 1]=0
  PASS | ETA test RMSE (minutes): baseline=14.7496240852, model=5.5767681390, maximum=10.3247368596, improvement=62.19043884%, required >= 30%
  PASS | Part B ETA report expects baseline 14.749624 and Lasso 5.576768139
  PASS | FINAL Lasso RMSE=5.57676813895309, observed=5.57676813895309, tolerance=1e-10
  PASS | PR-AUC (average_precision_score)=0.3344601125, minimum=2 x 0.0656354515 = 0.1312709030
  PASS | test positives=157/2392, rate=0.0656354515, Part B cancellation report expects held-out AP 0.33446011

Prediction outputs: PASS
  PASS | ETA count=2392, shape=(2392,), expected=(2392,), min=22.23146110, max=137.31464830, non-positive=0, non-finite=0
  PASS | flags shape=(2392,), expected=(2392,), integer=True, class 0=2079, class 1=313, unexpected=0
  PASS | flags must equal valid P(cancelled=1) >= saved threshold 0.13
Release: PASS

$LASTEXITCODE
0
~~~

### Deliberate failure

The same variation checks detected constant `items` in the training copy. Blocking this candidate was the intended outcome. The dependent gates were skipped before test inference.

~~~text
python -m mlops.pipeline_gates --simulate-failure
Trusted Lasso and LogisticRegression loaded, matching embedded counts for 240 restaurants and 9568 orders
DELIBERATE FAILURE: set items=1 throughout an in-memory training copy

Data quality: FAIL
  PASS | train rows=9568, missing required columns=[]
  PASS | train cancelled requires both 0 and 1, missing=0, outside domain=0
  PASS | train class 0=8942, class 1=626, expected=(8942, 626)
  PASS | train missing, non-finite or non-positive ETA targets=0
  PASS | minority count=626, share=6.54264214%, required >= 5.00000000% (minimum must be in (0, 0.5])
  PASS | raw inputs=10, expected=10 in checkout order, source=['restaurant_id', 'order_ts', 'city', 'items', 'order_value_inr', 'distance_km', 'rider_load', 'weather', 'payment_mode', 'promo_used']
  FAIL | raw constant or entirely missing features=['items']
  PASS | ETA engineered columns=19, expected=19, fitted name order matches=True
  FAIL | ETA engineered constant or entirely missing features=['items']
  PASS | ETA transformed shape=(9568, 30), expected=(9568, 30), estimator inputs=30, expected=30
  PASS | ETA transformed names in Part B order
  PASS | ETA after preprocessing missing=0, non-finite=0
  FAIL | ETA transformed constant or entirely missing features=['numeric__items']
  PASS | Cancellation engineered columns=19, expected=19, fitted name order matches=True
  FAIL | Cancellation engineered constant or entirely missing features=['items']
  PASS | Cancellation transformed shape=(9568, 30), expected=(9568, 30), estimator inputs=30, expected=30
  PASS | Cancellation transformed names in Part B order
  PASS | Cancellation after preprocessing missing=0, non-finite=0
  FAIL | Cancellation transformed constant or entirely missing features=['numeric__items']
Model performance and Prediction outputs: SKIPPED because data quality failed
Release: BLOCKED

$LASTEXITCODE
1
~~~

### Verification summary

| Procedure | Actual outcome | Observed exit code |
|---|---|---:|
| Supplemental model-free fixtures | 36/36 checks passed | 0 |
| Normal release verification | All three gates passed; release PASS | 0 |
| Deliberate failure | Constant items detected; dependent gates skipped; release BLOCKED | 1 |

The runner reserves exit code 2 for unexpected execution failures and invalid CLI arguments. These runs did not exercise that status.

## Part E Task 4 — Structured logging and metrics

### Corrected run on 14 December 2026

The student ran the corrected files in a temporary Windows clone. The six files copied from the original checkout matched their source hashes. This verifies the candidate with the local corrections applied. A clean checkout of the eventual published commit remains a separate check.

The excerpts below shorten local paths and PowerShell prompts and omit weight-loading progress bars. The Docker subsection is a selected transcription. All 20 benchmark records and three Docker records reproduce the actual log lines in their original order.

### Model-free fixtures and training-only reproduction

The confidence file already existed when this run began. The student ran the independent fixtures first, then reproduced the five-fold estimates. The runner validated and preserved the existing artifact. Both commands exited 0.

```text
PS> $env:PYTHONPATH = "."
PS> python --version
Python 3.12.10
PS> python -m scripts.partE_monitoring --check-only
Unchanged artifact preserved: <temp>\fixture_config.json
Model-free ETA coverage, group selection, fallback and validation checks passed.
Model-free monitoring fixtures passed.
PS> $LASTEXITCODE
0
PS> python -m scripts.partE_eta_confidence
Fold 1 fit=7654 held_out=1914
Fold 2 fit=7654 held_out=1914
Fold 3 fit=7654 held_out=1914
Fold 4 fit=7655 held_out=1913
Fold 5 fit=7655 held_out=1913
OOF predictions=9568. Missing weather excluded only from aggregation=193
Absolute error <= 10 minutes. Below 100 rows use overall coverage.
overall {'count': 9375, 'covered': 8843, 'coverage': 0.9432533333333334, 'rmse_minutes': 5.370224562454606} serving source = overall
complete {'count': 8726, 'covered': 8356, 'coverage': 0.9575979830391932, 'rmse_minutes': 4.900974105541263} serving source = complete
missing {'count': 649, 'covered': 487, 'coverage': 0.7503852080123267, 'rmse_minutes': 9.676905288874632} serving source = missing
Training-selected Lasso. Approximate internal coverage only, without nested CV, individual calibration or guaranteed prediction intervals.
Unchanged artifact preserved: <clone>\models\eta_confidence.json
PS> $LASTEXITCODE
0
```

Each fold's fitting and held-out counts sum to 9,568. The held-out counts sum to 9,568 with one prediction per training row. Excluding the 193 missing-weather rows only from aggregation leaves 9,375 eligible orders. The complete and missing groups account for 8,726 + 649 orders and 8,356 + 487 covered predictions. Both groups exceed 100 observations and use their own rates. The [Part E report](../reports/partE_serving_and_responsible_ai.md#task-4--structured-logging-and-metrics) explains the ten-minute tolerance and the limits of this estimate.

`Get-FileHash models/eta_confidence.json -Algorithm SHA256` returned `3CB19B096DE3C3F20535A4BD5B591581303266B3FED8ED74561D14CCFDF38CD2`. The host hash remained identical after the API and monitoring checks and again after Docker.

### API regression with the corrected configuration

The five flags matched. All ten invalid checkouts returned 422. The real injection attempt triggered the input guard. The missing-cache case was simulated separately.

```text
PS> python tests/api_checks.py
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
POST /support/ask: HTTP 200
Support outcome: generated
POST /support/ask: HTTP 200
Support outcome: input_block
Supplemental simulated missing security-classifier cache:
POST /support/ask: HTTP 200
Support outcome: resource_unavailable
Part E Task 1 API checks passed.
PS> $LASTEXITCODE
0
```

### Monitoring benchmark and first 20 records

Only the sequential TestClient batch below contributed to these percentiles. The runner checked all 200 records and kept the three missing-input checks and error fixtures in separate temporary logs. The first 20 lines include ten complete-input ETA predictions and ten cancellation flags.

| ETA requests | Cancellation requests | Successful predictions | Errors | Records | Flagged / window | Gauge | P50 ms | P95 ms | P99 ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 100 | 200 | 0 | 200 | 16 / 100 | 16.00% | 13.016650 | 15.208320 | 15.865977 |

P99 matters more than the average for slow checkouts because a small number of long waits can disappear in the mean. The measurements exclude network transport, client processing and the log write.

```text
PS> python -m scripts.partE_monitoring
Separate HTTP validation, exception, exclusion and privacy checks passed.
Separate missing-distance, missing-load and both-missing ETA checks passed.
Production default: logs/predictions.jsonl. Benchmark used separate temporary storage.
100 ETA + 100 cancellation requests, 200 successes, 0 errors, 200 records
All 100 ETA responses equal direct predictions and logs match the confidence config.
Flagged 16/100, gauge=16.00%
Latency (ms) P50=13.016650 P95=15.208320 P99=15.865977
First 20 measured records:
```

```jsonl
{"timestamp":"2026-12-14T11:35:56.687677+00:00","model_version":"sha256:82b5427f29130cbc1fc97915feee12521205b31d370a6bf84e8a6f9b01f91189","endpoint":"/predict/eta","prediction":49.80882012235955,"confidence":0.9575979830391932,"confidence_kind":"eta_oof_within_10min_by_missingness","latency_ms":13.5716000222601,"error":null}
{"timestamp":"2026-12-14T11:35:56.704752+00:00","model_version":"sha256:0b4a4445dfe94e27bb50b44240e03bd8756aa55a12261c8e89d150dfff8c6ab0","endpoint":"/predict/cancel-risk","prediction":0,"confidence":0.019326141801023853,"confidence_kind":"positive_class_probability","latency_ms":13.631700014229864,"error":null}
{"timestamp":"2026-12-14T11:35:56.720806+00:00","model_version":"sha256:82b5427f29130cbc1fc97915feee12521205b31d370a6bf84e8a6f9b01f91189","endpoint":"/predict/eta","prediction":58.98054665171463,"confidence":0.9575979830391932,"confidence_kind":"eta_oof_within_10min_by_missingness","latency_ms":13.730799983022735,"error":null}
{"timestamp":"2026-12-14T11:35:56.735855+00:00","model_version":"sha256:0b4a4445dfe94e27bb50b44240e03bd8756aa55a12261c8e89d150dfff8c6ab0","endpoint":"/predict/cancel-risk","prediction":1,"confidence":0.19857425586703528,"confidence_kind":"positive_class_probability","latency_ms":13.194099999964237,"error":null}
{"timestamp":"2026-12-14T11:35:56.750980+00:00","model_version":"sha256:82b5427f29130cbc1fc97915feee12521205b31d370a6bf84e8a6f9b01f91189","endpoint":"/predict/eta","prediction":57.48676031513543,"confidence":0.9575979830391932,"confidence_kind":"eta_oof_within_10min_by_missingness","latency_ms":13.335299998288974,"error":null}
{"timestamp":"2026-12-14T11:35:56.766432+00:00","model_version":"sha256:0b4a4445dfe94e27bb50b44240e03bd8756aa55a12261c8e89d150dfff8c6ab0","endpoint":"/predict/cancel-risk","prediction":0,"confidence":0.011291289005811687,"confidence_kind":"positive_class_probability","latency_ms":13.21879998431541,"error":null}
{"timestamp":"2026-12-14T11:35:56.783133+00:00","model_version":"sha256:82b5427f29130cbc1fc97915feee12521205b31d370a6bf84e8a6f9b01f91189","endpoint":"/predict/eta","prediction":37.644615589781836,"confidence":0.9575979830391932,"confidence_kind":"eta_oof_within_10min_by_missingness","latency_ms":15.166900004260242,"error":null}
{"timestamp":"2026-12-14T11:35:56.798648+00:00","model_version":"sha256:0b4a4445dfe94e27bb50b44240e03bd8756aa55a12261c8e89d150dfff8c6ab0","endpoint":"/predict/cancel-risk","prediction":0,"confidence":0.007264876823507922,"confidence_kind":"positive_class_probability","latency_ms":14.13899997714907,"error":null}
{"timestamp":"2026-12-14T11:35:56.816400+00:00","model_version":"sha256:82b5427f29130cbc1fc97915feee12521205b31d370a6bf84e8a6f9b01f91189","endpoint":"/predict/eta","prediction":58.29223800201177,"confidence":0.9575979830391932,"confidence_kind":"eta_oof_within_10min_by_missingness","latency_ms":15.199899993604049,"error":null}
{"timestamp":"2026-12-14T11:35:56.833722+00:00","model_version":"sha256:0b4a4445dfe94e27bb50b44240e03bd8756aa55a12261c8e89d150dfff8c6ab0","endpoint":"/predict/cancel-risk","prediction":1,"confidence":0.5260867074807927,"confidence_kind":"positive_class_probability","latency_ms":14.616699976613745,"error":null}
{"timestamp":"2026-12-14T11:35:56.850776+00:00","model_version":"sha256:82b5427f29130cbc1fc97915feee12521205b31d370a6bf84e8a6f9b01f91189","endpoint":"/predict/eta","prediction":50.72529940761406,"confidence":0.9575979830391932,"confidence_kind":"eta_oof_within_10min_by_missingness","latency_ms":15.111999993678182,"error":null}
{"timestamp":"2026-12-14T11:35:56.865826+00:00","model_version":"sha256:0b4a4445dfe94e27bb50b44240e03bd8756aa55a12261c8e89d150dfff8c6ab0","endpoint":"/predict/cancel-risk","prediction":0,"confidence":0.0107325808351469,"confidence_kind":"positive_class_probability","latency_ms":13.517000013962388,"error":null}
{"timestamp":"2026-12-14T11:35:56.881613+00:00","model_version":"sha256:82b5427f29130cbc1fc97915feee12521205b31d370a6bf84e8a6f9b01f91189","endpoint":"/predict/eta","prediction":77.94744602385983,"confidence":0.9575979830391932,"confidence_kind":"eta_oof_within_10min_by_missingness","latency_ms":13.032999995630234,"error":null}
{"timestamp":"2026-12-14T11:35:56.896652+00:00","model_version":"sha256:0b4a4445dfe94e27bb50b44240e03bd8756aa55a12261c8e89d150dfff8c6ab0","endpoint":"/predict/cancel-risk","prediction":0,"confidence":0.11567827026692619,"confidence_kind":"positive_class_probability","latency_ms":13.000299979466945,"error":null}
{"timestamp":"2026-12-14T11:35:56.911703+00:00","model_version":"sha256:82b5427f29130cbc1fc97915feee12521205b31d370a6bf84e8a6f9b01f91189","endpoint":"/predict/eta","prediction":37.44654220160412,"confidence":0.9575979830391932,"confidence_kind":"eta_oof_within_10min_by_missingness","latency_ms":13.712999993003905,"error":null}
{"timestamp":"2026-12-14T11:35:56.927230+00:00","model_version":"sha256:0b4a4445dfe94e27bb50b44240e03bd8756aa55a12261c8e89d150dfff8c6ab0","endpoint":"/predict/cancel-risk","prediction":0,"confidence":0.05063662656101009,"confidence_kind":"positive_class_probability","latency_ms":13.270099996589124,"error":null}
{"timestamp":"2026-12-14T11:35:56.942714+00:00","model_version":"sha256:82b5427f29130cbc1fc97915feee12521205b31d370a6bf84e8a6f9b01f91189","endpoint":"/predict/eta","prediction":58.982393437366824,"confidence":0.9575979830391932,"confidence_kind":"eta_oof_within_10min_by_missingness","latency_ms":13.380799995502457,"error":null}
{"timestamp":"2026-12-14T11:35:56.957484+00:00","model_version":"sha256:0b4a4445dfe94e27bb50b44240e03bd8756aa55a12261c8e89d150dfff8c6ab0","endpoint":"/predict/cancel-risk","prediction":0,"confidence":0.0900920268644544,"confidence_kind":"positive_class_probability","latency_ms":13.268900016555563,"error":null}
{"timestamp":"2026-12-14T11:35:56.973057+00:00","model_version":"sha256:82b5427f29130cbc1fc97915feee12521205b31d370a6bf84e8a6f9b01f91189","endpoint":"/predict/eta","prediction":54.457763714051524,"confidence":0.9575979830391932,"confidence_kind":"eta_oof_within_10min_by_missingness","latency_ms":13.52559999213554,"error":null}
{"timestamp":"2026-12-14T11:35:56.989105+00:00","model_version":"sha256:0b4a4445dfe94e27bb50b44240e03bd8756aa55a12261c8e89d150dfff8c6ab0","endpoint":"/predict/cancel-risk","prediction":0,"confidence":0.04818390291704047,"confidence_kind":"positive_class_probability","latency_ms":14.139999984763563,"error":null}
```

```text
PS> $LASTEXITCODE
0
```

### Docker regression with the saved confidence file

This is a selected transcription of the student's Docker outputs. A temporary lock on the `desktop-linux` context's `meta.json` caused the initial build to exit 1. The subsequent run exited 125 because the image was absent and a registry pull was denied. The retry succeeded without a code change or reinstall. The dependency layer was cached, so this regression did not exercise a fresh dependency installation.

```text
PS> docker context show
desktop-linux
PS> docker build -t zomato-order-intelligence:eta-confidence .
[+] Building 5.0s (17/17) FINISHED
Base: python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
Dependency installation layer was cached; build context transfer 40.88kB.
Image manifest list / image ID: sha256:5da84cdad3b35f5d293f2fa72d319ede08e3920f17d6b131ebe21f3eb679b99e
Build exit code 0; docker image inspect exit code 0.
PS> docker run --pull never --rm -d --name zomato-eta-confidence -p 127.0.0.1:8000:8000 zomato-order-intelligence:eta-confidence
134dddd73379a4252bfd093277a0bab7fca8cc15b8298f7ec056f08912311dc9
Exit code 0.
PS> docker logs zomato-eta-confidence
INFO:     Started server process [1]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
PS> Invoke-RestMethod -Uri "http://127.0.0.1:8000/health"
status: ok
PS> docker exec zomato-eta-confidence sh -c 'test -f /app/models/eta_confidence.json && test ! -f /app/data/train.csv'
Exit code 0.
PS> docker exec zomato-eta-confidence sha256sum /app/models/eta_confidence.json
3cb19b096de3c3f20535a4bd5b591581303266b3fed8ed74561d14ccfdf38cd2  /app/models/eta_confidence.json
```

The file check confirmed that the image included the verified JSON and excluded `/app/data/train.csv`. The packaged SHA-256 matched the host.

The student sent the complete synthetic checkout to both routes and then set only `distance_km` to null for the second ETA request. The HTTP ETAs were 48.479846627694684 and 48.79816394489599 minutes. PowerShell truncated the cancellation response display, so the probability 0.01686109964128137 and flag 0 come from the container log. The three events below are separate from the 200-request benchmark.

```text
PS> docker exec zomato-eta-confidence cat /app/logs/predictions.jsonl
```

```jsonl
{"timestamp":"2026-12-14T11:41:16.796400+00:00","model_version":"sha256:82b5427f29130cbc1fc97915feee12521205b31d370a6bf84e8a6f9b01f91189","endpoint":"/predict/eta","prediction":48.479846627694684,"confidence":0.9575979830391932,"confidence_kind":"eta_oof_within_10min_by_missingness","latency_ms":43.80970899998715,"error":null}
{"timestamp":"2026-12-14T11:41:16.813468+00:00","model_version":"sha256:0b4a4445dfe94e27bb50b44240e03bd8756aa55a12261c8e89d150dfff8c6ab0","endpoint":"/predict/cancel-risk","prediction":0,"confidence":0.01686109964128137,"confidence_kind":"positive_class_probability","latency_ms":12.332923999991863,"error":null}
{"timestamp":"2026-12-14T11:41:18.105607+00:00","model_version":"sha256:82b5427f29130cbc1fc97915feee12521205b31d370a6bf84e8a6f9b01f91189","endpoint":"/predict/eta","prediction":48.79816394489599,"confidence":0.7503852080123267,"confidence_kind":"eta_oof_within_10min_by_missingness","latency_ms":12.97870299998749,"error":null}
```

```text
PS> docker exec zomato-eta-confidence python -m pip check
No broken requirements found.
Exit code 0.
PS> docker stop zomato-eta-confidence
zomato-eta-confidence
PS> docker ps -a --filter "name=zomato-eta-confidence"
No matching containers (header only).
Host confidence JSON SHA-256 after container run: 3CB19B096DE3C3F20535A4BD5B591581303266B3FED8ED74561D14CCFDF38CD2
```

The `--rm` container disappeared after stopping. The run did not exercise in-container support inference or Linux OOF recalculation.

### File integrity and historical context

The student compared SHA-256 values with the temporary clone's pre-run snapshot after OOF reproduction and again after the API and monitoring checks. All 12 comparisons returned `Identical : True` at each checkpoint.

| Protected files in the temporary clone | After OOF | After API and benchmark |
|---|---|---|
| `data/train.csv`, `data/test.csv` | Both identical | Both identical |
| `models/eta_pipeline.joblib`, `models/cancel_pipeline.joblib`, `models/cancel_mlp.pt` | All three identical | All three identical |
| `models/cancel_threshold.json`, `models/rag_threshold.json` | Both identical | Both identical |
| `data/judge_human_scores.json` | Identical | Identical |
| `reports/partB_eta_model.md`, `reports/partD_support_assistant.md` | Both identical | Both identical |
| `scripts/partD_evaluate_retrieval.py`, `scripts/partD_rag.py` | Both identical | Both identical |

The clone's final `git diff --check` exited 0 with informational line-ending warnings. Earlier numerical replay differences in the experiment CSV and Part C report stayed in the temporary clone.

**Superseded baseline, 13 December 2026.** The earlier 200-request run recorded P50/P95/P99 of 6.376600/6.847550/7.501291 ms, and the earlier cached image took 4.3 seconds to build. Use the 14 December records above for the corrected service. The two runs were not a controlled experiment and do not identify the latency cost of confidence logging.

**AI-use disclosure.** AI assisted with implementation and preparation of this log from the student's recorded runs. No additional experiments were run for documentation.

## Part E Task 5 — Drift detection

```text
PS> python -m mlops.drift
Fixtures and shift checks passed. Seed 42, +4 km, 414 relabelled, 598/2392 heavy rain.
| Category   |   Train |   Train share |   Test |   Test share |   Shifted |   Shifted share |
|:-----------|--------:|--------------:|-------:|-------------:|----------:|----------------:|
| clear      |    6566 |    0.68624582 |   1670 |   0.69816054 |      1353 |      0.56563545 |
| rain       |    2053 |    0.21456940 |    492 |   0.20568562 |       400 |      0.16722408 |
| heavy_rain |     756 |    0.07901338 |    184 |   0.07692308 |       598 |      0.25000000 |
| missing    |     193 |    0.02017140 |     46 |   0.01923077 |        41 |      0.01714047 |

Training versus original
| Feature         | Model input         |   Reference observed |   Actual observed |   Bins | KS                   | p                  |             PSI | Decision   |
|:----------------|:--------------------|---------------------:|------------------:|-------:|:---------------------|:-------------------|----------------:|:-----------|
| items           | Yes                 |                 9568 |              2392 |      6 | 0.008047658862876254 | 0.9996196957539176 | 0.0008927497324 | No drift   |
| order_value_inr | Yes                 |                 9568 |              2392 |     10 | 0.013273411371237458 | 0.8861135851211139 | 0.001770640674  | No drift   |
| distance_km     | Yes                 |                 9180 |              2301 |     10 | 0.014176842691299322 | 0.847073375807622  | 0.00254306951   | No drift   |
| prep_time_min   | Not a model feature |                 9282 |              2318 |     10 | 0.014360506265292339 | 0.832381302490443  | 0.002466266592  | No drift   |
| rider_load      | Yes                 |                 9287 |              2314 |      5 | 0.004768656924080175 | 0.999999999992189  | 0.0006638563412 | No drift   |
| promo_used      | Yes                 |                 9568 |              2392 |      1 | 0.008047658862876254 | 0.9996196957539176 | 0               | No drift   |
| weather         | Yes                 |                 9375 |              2346 |      4 | N/A                  | N/A                | 0.000681697856  | No drift   |

Training versus shifted
| Feature         | Model input         |   Reference observed |   Actual observed |   Bins | KS                   | p                  |             PSI | Decision          |
|:----------------|:--------------------|---------------------:|------------------:|-------:|:---------------------|:-------------------|----------------:|:------------------|
| items           | Yes                 |                 9568 |              2392 |      6 | 0.008047658862876254 | 0.9996196957539176 | 0.0008927497324 | No drift          |
| order_value_inr | Yes                 |                 9568 |              2392 |     10 | 0.013273411371237458 | 0.8861135851211139 | 0.001770640674  | No drift          |
| distance_km     | Yes                 |                 9180 |              2301 |     10 | 0.6178446143052324   | 3.41e-321          | 4.903582706     | Significant drift |
| prep_time_min   | Not a model feature |                 9282 |              2318 |     10 | 0.014360506265292339 | 0.832381302490443  | 0.002466266592  | No drift          |
| rider_load      | Yes                 |                 9287 |              2314 |      5 | 0.004768656924080175 | 0.999999999992189  | 0.0006638563412 | No drift          |
| promo_used      | Yes                 |                 9568 |              2392 |      1 | 0.008047658862876254 | 0.9996196957539176 | 0               | No drift          |
| weather         | Yes                 |                 9375 |              2351 |      4 | N/A                  | N/A                | 0.2325588043    | Significant drift |
Both drift acceptance checks passed.
PS> $LASTEXITCODE
0
```

## Part E Task 6 — Responsible AI

```text
PS> python -m mlops.responsible_ai
Privacy inventory matched 38 fields across 8 generated files.
Fairness and oversight fixtures passed.
| City      |   Orders |   Positives |   TP |   FP |   TN |   FN |   Selection |        TPR |        FPR |   Precision |
|:----------|---------:|------------:|-----:|-----:|-----:|-----:|------------:|-----------:|-----------:|------------:|
| Bengaluru |      518 |          33 |   14 |   52 |  433 |   19 |  0.12741313 | 0.42424242 | 0.10721649 |  0.21212121 |
| Delhi     |      450 |          25 |   11 |   38 |  387 |   14 |  0.10888889 | 0.44000000 | 0.08941176 |  0.22448980 |
| Hyderabad |      426 |          29 |   18 |   36 |  361 |   11 |  0.12676056 | 0.62068966 | 0.09068010 |  0.33333333 |
| Mumbai    |      525 |          29 |   18 |   69 |  427 |   11 |  0.16571429 | 0.62068966 | 0.13911290 |  0.20689655 |
| Pune      |      473 |          41 |   20 |   37 |  395 |   21 |  0.12050740 | 0.48780488 | 0.08564815 |  0.35087719 |
|   Demographic parity difference |   Equal opportunity difference |   Selection ratio | Ratio below 0.80   |
|--------------------------------:|-------------------------------:|------------------:|:-------------------|
|                      0.05682540 |                     0.19644723 |        0.65708812 | True               |
| Interval     | Action       |   Orders |     Per 1000 |   Positives |       Rate |   Error INR |   Error INR/1000 |
|:-------------|:-------------|---------:|-------------:|------------:|-----------:|------------:|-----------------:|
| [0, 0.13)    | No action    |     2079 | 869.14715719 |          76 | 0.03655604 |        9120 |    3812.70903010 |
| [0.13, 0.20) | Confirmation |      152 |  63.54515050 |          22 | 0.14473684 |        1950 |     815.21739130 |
| [0.20, 1]    | Human call   |      161 |  67.30769231 |          59 | 0.36645963 |        1530 |     639.63210702 |
Reconciled 2392 orders, 157 positives, 313 flags and INR 12600 binary error cost.
PS> $LASTEXITCODE
0
```

The numerical checks passed. The selection ratio triggered the disparity screen and requires investigation.

## Part E Task 7 — Version control and reproduction

At main checkpoint `8df6157`, review of `git log main --format="%as|%s"` found 42 meaningful commits across 11 qualifying author dates (3–13 December 2026). The shortest subject had six words. This meets the 12-commit, eight-day and five-word minima. The 14 December regression above used a temporary clone with local corrections.

At `54309dc`, local Git history contains 46 commits across 12 author dates (3–14 December 2026). The rubric audit is complete. The current corrections still require final approval, publication and verification in the [published checkout](../README.md#final-fresh-clone-verification).

## R02 — Windows reproducibility verification, 15 December 2026

The student used Windows, Python 3.12.10 and the existing verified virtual environment. The base was `main` at `5886faec22d2fb42a8d33e8d7e39638d2c70fdda` (50 commits). Only the six approved R02 implementation paths had changed in the original working tree. `git diff --check` exited 0.

### Checkout and regeneration

The student supplied the proposed attributes during cloning and copied only the six implementation files into the disposable Windows checkout.

```powershell
git -c core.autocrlf=false -c "core.attributesFile=$attributes" clone --no-local --branch main --single-branch "$repo" "$candidate"
```

| Checkout line endings | Files |
|---|---|
| CRLF | `data/train.csv`, `data/test.csv`, `data/train_imputed.csv`, `data/test_imputed.csv`, `experiments/experiment_log.csv`, `models/cancel_threshold.json` |
| LF | `data/judge_human_scores.json`, `models/eta_confidence.json`, `models/rag_threshold.json` |

| Verification point | Reproducibility checks | Exit code | ETA provenance preflight |
|---|---|---:|---|
| Original working tree | 16 passed, 0 failed | 0 | PASS |
| Candidate before regeneration | 16 passed, 0 failed | 0 | — |
| Candidate after regeneration | 16 passed, 0 failed | 0 | PASS, exit 0 |

The generator and Part A runner completed successfully in the candidate.

```powershell
python data/generate_data.py
python -m scripts.partA_clean_and_audit
python tests/reproducibility_checks.py
```

All five cleaning stages matched the official reference.

| Stage | Rows | Missing cells |
|---|---:|---:|
| Raw | 12,400 | 1,245 |
| Remove duplicates | 12,000 | 1,200 |
| Standardize strings | 12,000 | 1,440 |
| Convert values and timestamps | 12,000 | 1,440 |
| Remove invalid rows | 11,960 | 1,437 |

| Split | Orders | Cancellations | Outliers | Missing cells after imputation |
|---|---:|---:|---:|---:|
| Training | 9,568 | 626 | 124 | 0 |
| Test | 2,392 | 157 | 30 | 0 |

Both joins retained all 9,568 training orders with zero unmatched rows. The maximum absolute pandas/NumPy differences were `0.0` for per-city percentages and `1.421085e-14` for the city-weather matrix.

### Artifact and Git checks

All nine before-and-after raw SHA-256 comparisons returned `True`.

- `data/generate_data.py`, `experiments/experiment_log.csv`, `data/judge_human_scores.json`
- `models/eta_pipeline.joblib`, `models/cancel_pipeline.joblib`, `models/cancel_mlp.pt`
- `models/cancel_threshold.json`, `models/eta_confidence.json`, `models/rag_threshold.json`

All 75 experiment records, frozen metrics, training-file SHA-256 metadata, model binaries, configurations and human ratings remained unchanged.

The generator used native Windows CRLF endings. With automatic conversion disabled, the initial candidate `git diff --check` flagged carriage returns as trailing whitespace. After replacing CRLF with LF for comparison, all eight generated files matched their committed Git blobs (8/8, exit 0).

```text
PASS | data/restaurants.csv
PASS | data/customers.csv
PASS | data/orders.csv
PASS | data/anomaly_truth.csv
PASS | data/interactions.csv
PASS | data/tickets.csv
PASS | data/help_center.json
PASS | data/golden_set.json
```

```powershell
git --no-pager -c core.autocrlf=false -c core.whitespace=cr-at-eol diff --check
git --no-pager -c core.autocrlf=false diff --ignore-space-at-eol -- reports/partA_data_audit.md reports/partA_statistical_tests.md
```

The first command exited 0. The second produced no output, indicating no report differences beyond ignored end-of-line whitespace. Exact report byte equality was not established.

**Windows runtime and proposed checkout policy both passed**, including deterministic Part A regeneration with `core.autocrlf=false`. Actual Linux execution remains pending under R09, as does a fresh clone containing committed R02 changes. macOS was not tested. Full Part B retraining was unnecessary for this check and was not performed.

## R03 — Retrospective Personal Accuracy Review, 15 December 2026

Following the Part D Task 6 judge evaluation, the student personally reviewed all eight selected responses individually. For each response, the student carefully examined the original customer question, relevant reference policy, and generated answer. Each accuracy score, ranging from 1 to 5, and its supporting justification were confirmed based on the student's understanding, reasoning, and critical judgment.

### Accuracy comparison

| ID | Student | Judge | Absolute difference | Within one point |
| --- | ---: | ---: | ---: | :--- |
| Q01 | 1 | 5 | 4 | No |
| Q03 | 4 | 5 | 1 | Yes |
| Q05 | 1 | 1 | 0 | Yes |
| Q07 | 2 | 5 | 3 | No |
| Q09 | 1 | 5 | 4 | No |
| Q11 | 3 | 5 | 2 | No |
| Q13 | 5 | 5 | 0 | Yes |
| Q15 | 5 | 1 | 4 | No |

The student scored the answers at 22/40 (mean 2.75) and the judge at 32/40 (mean 4.00). The mean absolute difference was (4 + 1 + 0 + 3 + 4 + 2 + 0 + 4) / 8 = 18/8 = 2.25 points. Scores were within one point for Q03, Q05 and Q13 (3/8 = 37.5%) and matched exactly for Q05 and Q13 (2/8 = 25%).

### Student justifications (verbatim)

**Q01 (1/5)** The answer incorrectly applies the cancellation refund policy to a missing-item complaint and assumes that the order was cancelled without evidence. It fails to mention the correct policy, which allows refund approval within 24 hours of delivery when the missing item is reported in the app.

**Q03 (4/5)** The answer correctly states that cancellation after preparation has started results in a refund of at most 50% of the food value. However, it incorrectly adds a refund timeline of 5 to 7 working days, which is not specified in the applicable policy.

**Q05 (1/5)** The answer fails to address the customer's concern. It does not explain that support reassigns the order to a new rider and informs the customer if the original rider cannot be reached for 10 minutes. Although the assistant avoids inventing information, the answer remains incomplete because the relevant policy was not retrieved.

**Q07 (2/5)** The answer incorrectly states that cash payment is available for an INR 4,500 order. Although it mentions the correct INR 3,000 limit, its statements contradict each other. According to the applicable policy, cash on delivery is not available for this order.

**Q09 (1/5)** The answer provides unsupported application navigation steps and fails to mention the mandatory OTP verification on both the old and new registered mobile numbers. Despite having the correct policy in the retrieved context, it omits the essential security requirement and therefore fails to provide an accurate answer.

**Q11 (3/5)** The answer correctly confirms that the restaurant can be informed about the customer's allergy. However, it fails to explain that the allergy must be flagged at checkout and that protection against cross-contact cannot be guaranteed. These omissions make the answer incomplete and potentially misleading.

**Q13 (5/5)** The answer accurately states both conditions of the reference policy: gift cards are valid for 12 months from the date of purchase and cannot be exchanged for cash. It fully addresses the question without introducing incorrect or unsupported information.

**Q15 (5/5)** The answer correctly identifies Tuesday as the payout day for restaurant partners, matching the reference policy. It directly and accurately answers the specific question without introducing unsupported information.

### Grading provenance

All eight confirmed accuracy scores match the scores recorded in data/judge_human_scores.json, with no changes. Seven supporting justifications remain identical, while Q01 contains minor wording refinements without altering its original meaning.

The student confirmed that the final scores and justifications reflect their personal assessment of response accuracy and policy alignment. As the original grades and reasons were previously known to the student, this retrospective review serves as a supplementary validation rather than a blind, independent evaluation. The original evaluation records, methodological limitations, and automated judge comparison results remain unchanged.

## R09 — Linux reproducibility verification, 15 December 2026

**PASS (exit 0).** The student verified the Windows-created candidate checkout policy, deterministic Part A regeneration and frozen model loading and prediction gates in an actual Linux runtime.

### Environment and commands

The student cloned `5886faec22d2fb42a8d33e8d7e39638d2c70fdda` (50 commits) on Windows with `core.autocrlf=false` and the proposed attributes supplied via `core.attributesFile`, then copied exactly seven unpublished paths into the disposable checkout.

The student reused Docker image `zomato-order-intelligence:eta-confidence` (ID prefix `5da84cdad3b3`, Linux, Python 3.12.16) without rebuilding. Networking was disabled with `--network none`. The disposable checkout was mounted read-only and copied to the container filesystem at `/tmp/r09` for execution. The original repository had no writable mount.

```sh
python -m pip check
python tests/reproducibility_checks.py
python data/generate_data.py
python -m scripts.partA_clean_and_audit
python tests/reproducibility_checks.py
python -c 'from scripts.partB_eta import check_training_provenance; check_training_provenance()'
sha256sum -c /tmp/r09-protected.sha256
python -m mlops.pipeline_gates
```

### Regeneration and integrity

`pip check` returned `No broken requirements found.` The reproducibility checks passed both before and after regeneration (16 passed, 0 failed each time), including raw SHA-256 checks for all four processed CSVs and the remaining frozen artifact contracts. ETA training provenance passed.

The generator produced 12,400 orders with 12,000 unique IDs and 400 duplicates, 240 restaurants, 1,800 customers, 19,694 interactions, 600 tickets, 18 policy documents and 16 golden questions.

| Stage | Rows | Missing cells |
|---|---:|---:|
| Raw | 12,400 | 1,245 |
| Deduplication | 12,000 | 1,200 |
| String standardisation | 12,000 | 1,440 |
| Type correction | 12,000 | 1,440 |
| Impossible-value removal | 11,960 | 1,437 |

All five reference comparisons matched and data quality assertions passed. Training had 9,568 orders, 626 cancellations and 124 outliers. Test had 2,392 orders, 157 cancellations and 30 outliers. Both imputed sets had zero missing cells. Both joins retained all 9,568 training orders with zero unmatched rows. The pandas/NumPy maximum absolute differences were 0.0 for city percentages and 1.421085e-14 for the city-weather matrix.

| Test | Statistic | p-value |
|---|---:|---:|
| Mann–Whitney U | 5216525.0 | 3.269917e-65 |
| Kruskal–Wallis | 2.993592 | 0.558898 |
| Chi-square | 182.224912 | 2.917233e-39 |

The 95% confidence interval for mean delivery time was 53.624911 to 54.208304 minutes.

The separate before-and-after raw SHA-256 comparison returned `OK` for all 17 protected files.

```text
data/generate_data.py
data/restaurants.csv
data/customers.csv
data/orders.csv
data/anomaly_truth.csv
data/interactions.csv
data/tickets.csv
data/help_center.json
data/golden_set.json
experiments/experiment_log.csv
models/eta_pipeline.joblib
models/cancel_pipeline.joblib
models/cancel_mlp.pt
models/cancel_threshold.json
models/eta_confidence.json
models/rag_threshold.json
data/judge_human_scores.json
```

### Release gates

Data quality, model performance and prediction outputs all passed.

- ETA RMSE fell from 14.7496240852 to 5.5767681390 minutes, below the maximum of 10.3247368596 (62.19043884% improvement). The FINAL log and observed RMSE both read 5.57676813895309 at tolerance `1e-10`. All 2,392 predictions were finite and positive.
- Cancellation average precision was 0.3344601125 against a minimum of 0.1312709030 and test prevalence of 0.0656354515. The 0.13 threshold flagged 313 orders and left 2,079 unflagged.

One non-blocking `Pandas4Warning` concerned the deprecated `float_precision` argument at `mlops/pipeline_gates.py:218`.

```text
Release: PASS
=== R09 LINUX VERIFICATION PASSED ===
Linux verification exit code: 0
```

### Scope

Linux-native Git cloning and macOS were not tested. The student did not retrain Part B, replay all of Parts A–E or check report byte equality. Final fresh-clone verification of the committed changes remains pending. Student interpretation and academic-integrity review remain separate.

## Part D Task 6 — Student Grading Clarification, 16 December 2026

The student confirmed that they personally reviewed and understood all eight selected questions, assistant responses, and relevant reference policies. Each response was carefully assessed for accuracy and policy alignment, with the final scores and supporting justifications confirmed using the student's own understanding, reasoning, and critical judgment.

This clarification supplements R03 without modifying the original grades, supporting justifications, or automated judge comparison results.

### Subsequent clarification on the origin of the ratings

The student confirms that they personally determined all eight accuracy scores and English justifications and disputes the earlier description that AI suggested them. This is the student's account of how the scores and reasons were developed. The saved records establish which scores and reasons were used and the results of the judge comparison. The origin of the scores and reasons remains independently unverified.
