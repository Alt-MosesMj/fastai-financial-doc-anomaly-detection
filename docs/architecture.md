# Architecture

## System overview

```mermaid
flowchart LR
    subgraph Training["Training (offline)"]
        SROIE["SROIE v2\n(real receipts, Kaggle)"] --> Tamper["Synthetic tampering\ntamper.py"]
        Tamper --> Dataset["data/processed/\ntrain / valid / test"]
        Dataset --> Train["train.py\nFastAI vision_learner"]
        Train --> Model["model.pkl"]
        Model --> Eval["evaluate.py\nmetrics + confusion matrix"]
    end

    subgraph Serving["Serving (online)"]
        Model --> Inference["inference.py\nDocumentAnomalyClassifier"]
        Inference --> API["FastAPI\nsrc/api/main.py"]
        API --> Docker["Docker container"]
    end

    Client["Client\n(curl / browser / caller)"] -->|"POST /predict\n(image)"| API
    API -->|"label, confidence,\nprobabilities"| Client
```

Two independent lanes, joined only by the `model.pkl` artifact:

- **Training** is offline, batch, and swappable — the same `train.py`/`evaluate.py` run identically on a 1-epoch CPU smoke dataset (proves the pipeline works, no GPU needed) or a full 10-epoch Kaggle GPU run against the real dataset (produces the model that actually ships). Nothing in the serving path knows or cares which one produced `model.pkl`.
- **Serving** is a stateless FastAPI process that loads `model.pkl` once at startup (lazily, on first request or health check) and answers `/predict` requests synchronously. It has zero dependency on the dataset, training code paths, or Kaggle.

## Why this split

A single script that trains-then-serves is the fastest thing to build and the worst thing to operate: you can't redeploy the API without retraining, you can't test the API without a GPU, and a training bug and a serving bug look identical in the logs. Separating them means:

- CI can run the full test suite (including API contract tests) on every commit with **no GPU and no trained model** — `tests/test_api.py` and `tests/test_inference.py` mock the model entirely.
- The model can be retrained (better data, more epochs, a different architecture) without touching a single line of serving code, as long as it still exports two classes named `valid`/`anomalous`.
- The API can be redeployed (bug fix, dependency bump) without retraining.

## Component map

```mermaid
flowchart TD
    subgraph docanomaly["src/docanomaly/"]
        config["config.py\npaths & hyperparams"]
        subgraph data["data/"]
            tamper["tamper.py\ncopy_move, splice, redact_tamper,\nocclude_field, scan_corruption"]
            download["download.py\nkagglehub fetch + fallback"]
            build["build_dataset.py\nsplit + tamper -> manifest.csv"]
        end
        train["train.py\nvision_learner, fine_tune"]
        evaluate["evaluate.py\nconfusion matrix, misclassified grid"]
        inference["inference.py\nDocumentAnomalyClassifier"]
    end

    subgraph api["src/api/"]
        main["main.py\nFastAPI app: /health, /predict"]
        schemas["schemas.py\npydantic request/response"]
    end

    build --> train --> evaluate
    inference --> main
    main --> schemas
```

Every module in `docanomaly/data/` is pure CPU image processing (PIL/OpenCV/numpy) — no torch, no GPU. That was a deliberate boundary: dataset construction has to run identically and fast wherever it's invoked (local machine, CI, Kaggle notebook), so nothing in that path is allowed to depend on which compute environment is available.

## Request flow

```mermaid
sequenceDiagram
    participant C as Client
    participant A as FastAPI (main.py)
    participant I as DocumentAnomalyClassifier
    participant L as FastAI Learner

    C->>A: POST /predict (multipart image)
    A->>A: validate content-type, size
    A->>I: get_classifier() [cached singleton]
    alt model not loaded yet
        I->>L: load_learner(model.pkl)
        Note over I,L: cross-platform Path patch applied\n(handles Windows-trained / Linux-served)
    end
    A->>I: predict_bytes(data)
    I->>L: dls.test_dl([image], num_workers=0)
    I->>L: get_preds(dl)
    L-->>I: probabilities tensor
    I-->>A: Prediction(label, confidence, probabilities)
    A-->>C: 200 JSON {label, confidence, probabilities}
```

`num_workers=0` and the single-item `test_dl`/`get_preds` path (instead of FastAI's `Learner.predict()` convenience wrapper) are both load-bearing decisions, not stylistic ones — see [`learnings.md`](learnings.md) for why.

## Deployment shape

```mermaid
flowchart LR
    subgraph "Docker image (~2.2GB)"
        py["python:3.11-slim"] --> torchcpu["torch/torchvision\n(CPU-only wheels)"]
        torchcpu --> pkg["docanomaly package\n(pyproject.toml deps)"]
        pkg --> mdl["models/model.pkl\n(baked into image)"]
        mdl --> uv["uvicorn api.main:app"]
    end
    uv -->|":8000"| Consumer
```

The model is baked into the image rather than mounted/downloaded at runtime — simplest possible deployment story for a project this size (one artifact, one image, no external model registry dependency). At real scale this would move to a model registry + runtime fetch so the image doesn't need rebuilding for every retrain, but that's over-engineering for what this is.
