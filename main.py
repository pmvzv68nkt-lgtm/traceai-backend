import os
from pathlib import Path
from typing import Any

import joblib
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
ARTIFACT = ROOT / 'model.joblib'
if not ARTIFACT.exists():
    raise RuntimeError('model.joblib is missing. Run python train_model.py first.')
BUNDLE = joblib.load(ARTIFACT)
PIPELINE = BUNDLE['pipeline']
LABELS = BUNDLE['labels']
THRESHOLD = float(BUNDLE.get('review_threshold', 0.55))
API_TOKEN = os.getenv('TRACEAI_API_TOKEN', '').strip()

app = FastAPI(title='TraceAI Python Inference API', version='1.0.0',
              description='Candidate-model text classification. Predictions are estimates, not proof of authorship.')
app.add_middleware(
    CORSMiddleware,
    allow_origins=[x.strip() for x in os.getenv('CORS_ORIGINS', '*').split(',') if x.strip()],
    allow_credentials=False,
    allow_methods=['GET', 'POST'],
    allow_headers=['Authorization', 'Content-Type'],
)

class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=20000)

@app.get('/')
def root():
    return {'service': 'TraceAI Python Inference API', 'status': 'ok', 'docs': '/docs'}

@app.get('/health')
def health():
    return {'status': 'ok', 'model_loaded': True, 'candidate_count': len(LABELS)}

@app.post('/predict')
def predict(payload: PredictRequest, authorization: str | None = Header(default=None)) -> dict[str, Any]:
    if API_TOKEN:
        expected = f'Bearer {API_TOKEN}'
        if authorization != expected:
            raise HTTPException(status_code=401, detail='Missing or invalid bearer token')
    text = payload.text.strip()
    if len(text.split()) < 30:
        raise HTTPException(status_code=422, detail='Enter at least 30 words for analysis.')
    probabilities = PIPELINE.predict_proba([text])[0]
    order = probabilities.argsort()[::-1][:3]
    top = [
        {'candidate_model': str(LABELS[int(i)]), 'model_score': round(float(probabilities[i]), 6)}
        for i in order
    ]
    top_score = float(probabilities[order[0]])
    return {
        'top_candidates': top,
        'action': 'human review' if top_score < THRESHOLD else 'candidate for human verification',
        'review_threshold': THRESHOLD,
        'warning': 'Scores are model estimates, not proof of authorship. Human-written text and unknown models are not represented; the classifier will still choose among its known labels.',
    }
