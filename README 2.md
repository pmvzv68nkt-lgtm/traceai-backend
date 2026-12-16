# TraceAI Python Inference API

A deployable FastAPI service for the TraceAI / Name That LLM project.

## What is included

- `main.py`: `/health` and `/predict` API endpoints.
- `model.joblib`: trained classifier artifact.
- `training_metrics.json`: prompt-group holdout evaluation results.
- `train_model.py`: reproducible training script (requires your own permitted `train.csv`).
- `render.yaml`: Render deployment configuration.

## Important model limitation

The supplied training file contains 2,699 passages, 150 prompts and 18 candidate model labels. A prompt-group holdout evaluation of this deployable TF-IDF + calibrated linear SVM baseline achieved:

- Accuracy: 24.42%
- Balanced accuracy: 24.42%
- Macro F1: 18.91%

This is a modest result and should be treated as an experimental baseline, not a reliable authorship detector. Human-written text and models absent from the training labels are not represented. A top candidate is not proof of authorship. Keep human review in the workflow and do not use results to accuse or penalize writers.

## Run locally

Python 3.11 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

Test health: `http://127.0.0.1:8000/health`

Interactive API docs: `http://127.0.0.1:8000/docs`

Example request (use a passage of at least 30 words):

```bash
curl -X POST http://127.0.0.1:8000/predict \\
  -H 'Content-Type: application/json' \\
  -d '{"text":"Paste a passage containing at least thirty words here. The service compares its wording and character patterns with the known training examples and returns three candidate model labels with estimated scores for human review."}'
```

## Deploy to Render

1. Create a new **private** GitHub repository for this backend.
2. Upload the contents of this folder to the repository. Do not upload `.env` files or credentials.
3. In Render, choose **New + → Blueprint**, connect the repository, and let Render read `render.yaml`.
4. Render builds the service and generates `TRACEAI_API_TOKEN` as a secret environment variable.
5. When deployment is healthy, copy the service's public base URL, e.g. `https://your-service-name.onrender.com`.
6. The base URL is your `PYTHON_INFERENCE_URL`. Do not add `/predict` unless the website maker explicitly asks for the full endpoint URL.
7. In the Render service's Environment settings, reveal/copy the generated `TRACEAI_API_TOKEN`. Enter that exact value as `PYTHON_INFERENCE_TOKEN` in the website maker. Keep it private.
8. Test `https://your-service-name.onrender.com/health` before connecting the website.

If the website maker's server-side request does not send a bearer token, remove `TRACEAI_API_TOKEN` from Render's environment (or leave it unset) and leave `PYTHON_INFERENCE_TOKEN` blank in the website maker. Do not expose a private token in frontend/browser code.

## API contract

`POST /predict`

Request:

```json
{"text":"A passage of at least 30 words..."}
```

Response:

```json
{
  "top_candidates": [
    {"candidate_model": "candidate-name", "model_score": 0.42}
  ],
  "action": "human review",
  "review_threshold": 0.55,
  "warning": "Scores are model estimates, not proof of authorship..."
}
```

`GET /health` returns service status and the number of candidate labels.
