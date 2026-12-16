from pathlib import Path
import json, re, unicodedata, hashlib
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
import joblib

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'train.csv'
OUT = ROOT / 'model.joblib'

def clean_frame(path):
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {'id','prompt_id','text','model'}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f'train.csv missing columns: {sorted(missing)}')
    ok = raw[list(required)].apply(lambda col: col.str.strip().ne('')).all(axis=1)
    df = raw.loc[ok].copy()
    key = df.text.map(lambda s: re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', s)).strip())
    conflicting = df.assign(_key=key).groupby('_key').model.nunique()
    bad = set(conflicting[conflicting > 1].index)
    df = df.loc[~key.isin(bad)].copy()
    df['_key'] = df.text.map(lambda s: re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', s)).strip())
    df = df.drop_duplicates('_key').drop(columns='_key').reset_index(drop=True)
    return df

def build_model():
    features = FeatureUnion([
        ('word', TfidfVectorizer(ngram_range=(1,2), min_df=2, max_features=100000,
                                 strip_accents=None, sublinear_tf=True, dtype='float32')),
        ('char', TfidfVectorizer(analyzer='char_wb', ngram_range=(3,5), min_df=2,
                                 max_features=120000, sublinear_tf=True, dtype='float32')),
    ], transformer_weights={'word': 1.0, 'char': 0.8})
    calibrated = CalibratedClassifierCV(LinearSVC(C=1.5, class_weight='balanced'), cv=3, method='sigmoid')
    return Pipeline([('features', features), ('classifier', calibrated)])

if __name__ == '__main__':
    df = clean_frame(DATA)
    # Grouped holdout: no prompt appears in both fit and validation.
    split = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    tr, va = next(split.split(df.text, df.model, groups=df.prompt_id))
    validation_model = build_model()
    validation_model.fit(df.text.iloc[tr], df.model.iloc[tr])
    probs = validation_model.predict_proba(df.text.iloc[va])
    pred = validation_model.classes_[probs.argmax(axis=1)]
    metrics = {
        'rows': int(len(df)), 'classes': int(df.model.nunique()),
        'prompts': int(df.prompt_id.nunique()), 'validation_rows': int(len(va)),
        'accuracy': float(accuracy_score(df.model.iloc[va], pred)),
        'balanced_accuracy': float(balanced_accuracy_score(df.model.iloc[va], pred)),
        'macro_f1': float(f1_score(df.model.iloc[va], pred, average='macro', zero_division=0)),
        'validation_split': 'GroupShuffleSplit by prompt_id; 25% prompts; random_state=42',
        'warning': 'Scores are model estimates, not proof of authorship. Human text and unknown models are not represented.'
    }
    # Refit for deployment on all labelled passages after measuring held-out prompts.
    final_model = build_model()
    final_model.fit(df.text, df.model)
    joblib.dump({'pipeline': final_model, 'labels': list(final_model.classes_),
                 'review_threshold': 0.55,
                 'training_data_sha256': hashlib.sha256(DATA.read_bytes()).hexdigest(),
                 'metrics': metrics}, OUT, compress=3)
    (ROOT/'training_metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    print(json.dumps(metrics, indent=2))
    print('Saved', OUT)
