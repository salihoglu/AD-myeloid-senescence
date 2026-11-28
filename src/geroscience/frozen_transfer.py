"""Portable binary logistic model; JSON only, no executable pickle payloads."""
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.special import expit


def digest(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False,
                                    separators=(',', ':')).encode()).hexdigest()


class FrozenScaler:
    def __init__(self, mean, scale):
        self.mean = np.asarray(mean, dtype=float)
        self.scale = np.asarray(scale, dtype=float)

    def transform(self, values):
        values = np.asarray(values, dtype=float)
        if values.ndim != 2 or values.shape[1] != len(self.mean) or not np.isfinite(values).all():
            raise ValueError('Invalid input features for frozen model')
        return (values - self.mean) / self.scale


class FrozenClassifier:
    def __init__(self, coefficients, intercept):
        self.coefficients = np.asarray(coefficients, dtype=float)
        self.intercept = float(intercept)

    def predict_proba(self, values):
        positive = expit(values @ self.coefficients + self.intercept)
        return np.column_stack([1 - positive, positive])


def save_model(path, scaler, classifier, threshold, features, audit):
    if list(classifier.classes_) != [0, 1]:
        raise ValueError('Frozen model requires binary classes [0, 1]')
    payload = {
        'schema_version': 1, 'features': list(features),
        'normalization': 'log1p(10000 * selected_raw_UMIs / all_gene_raw_UMIs)',
        'mean': scaler.mean_.tolist(), 'scale': scaler.scale_.tolist(),
        'coefficients': classifier.coef_[0].tolist(),
        'intercept': float(classifier.intercept_[0]), 'threshold': float(threshold),
        'source_audit': audit,
        'versions': {'python': platform.python_version(), **{k: version(k) for k in
                     ('numpy', 'scipy', 'scikit-learn')}},
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps({'payload': payload, 'sha256': digest(payload)},
                                   indent=2, allow_nan=False) + '\n')
    load_model(temporary)
    temporary.replace(path)


def load_model(path):
    envelope = json.loads(Path(path).read_text())
    payload = envelope['payload']
    if envelope.get('sha256') != digest(payload) or payload['schema_version'] != 1:
        raise ValueError('Frozen model integrity/schema mismatch')
    features = payload['features']
    n = len(features)
    if not n or len(set(features)) != n:
        raise ValueError('Empty or duplicated frozen feature order')
    for field in ('mean', 'scale', 'coefficients'):
        values = np.asarray(payload[field], dtype=float)
        if values.shape != (n,) or not np.isfinite(values).all():
            raise ValueError('Invalid frozen parameter dimensions')
    if np.any(np.asarray(payload['scale']) <= 0) or not 0 <= payload['threshold'] <= 1:
        raise ValueError('Invalid scale or threshold')
    if not np.isfinite(payload['intercept']):
        raise ValueError('Invalid intercept')
    audit = dict(payload['source_audit'])
    if set(audit['training_donor_ids']) & set(audit['heldout_donor_ids']):
        raise ValueError('Training/held-out donor overlap')
    audit['frozen_model_sha256'] = envelope['sha256']
    return (FrozenScaler(payload['mean'], payload['scale']),
            FrozenClassifier(payload['coefficients'], payload['intercept']),
            payload['threshold'], features, audit)
