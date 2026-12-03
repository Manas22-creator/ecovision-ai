"""Evaluate a model on the held-out test split and calibrate thresholds on validation only.

Usage: python -m ml.evaluation.calibrate --model <candidate-model-path> --dataset <class-folder-dataset>
Writes <model>_eval.json (accuracy, precision/recall/F1, confusion matrix, per-class metrics) and <model>_calibration.json (chosen thresholds).
Threshold selection uses validation predictions only; the test split is reserved for final evaluation.
"""
import argparse
import json
import os
import sys
from collections import Counter
import cv2
import numpy as np

TARGET = 0.97
CONF_GRID = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8]
MARGIN_GRID = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]


def predict_all(model, paths, views_fn, batch=8):
    probs = []
    for i in range(0, len(paths), batch):
        stack = []
        for p in paths[i:i + batch]:
            decoded = cv2.imread(p)
            if decoded is None:
                raise ValueError(f'Could not decode image during evaluation: {p}')
            img = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
            stack.append(views_fn(img, (224, 224)))
        out = model.predict(np.concatenate(stack), verbose=0).reshape(len(stack), 3, -1).mean(axis=1)
        probs.append(out)
    return np.concatenate(probs)


def calibrate(probs, labels):
    order = np.sort(probs, axis=1)
    top, second, pred = order[:, -1], order[:, -2], probs.argmax(1)
    best, table = None, []
    for c in CONF_GRID:
        for m in MARGIN_GRID:
            keep = (top >= c) & (top - second >= m)
            cov = float(keep.mean())
            acc = float((pred[keep] == labels[keep]).mean()) if keep.any() else 0.0
            table.append({'confidence': c, 'margin': m, 'coverage': round(cov, 4), 'accuracy_when_confident': round(acc, 4)})
            stricter_tie = best is not None and cov == best['coverage'] and (c, m) > (
                best['confidence'], best['margin']
            )
            if acc >= TARGET and (best is None or cov > best['coverage'] or stricter_tie):
                best = table[-1]
    return best, table


def build_reports(validation_probs, validation_labels, test_probs, test_labels, categories):
    """Keep threshold selection on validation data and final metrics on the untouched test split."""
    from ml.evaluation.metrics import report

    best, table = calibrate(validation_probs, validation_labels)
    test_predictions = test_probs.argmax(1)
    test_confusions = Counter(
        (categories[actual], categories[predicted])
        for actual, predicted in zip(test_labels, test_predictions)
        if actual != predicted
    )
    evaluation = {
        'test_size': int(len(test_labels)),
        'test_accuracy': round(float((test_predictions == test_labels).mean()), 4),
        'per_class': {
            category: round(float((test_predictions[test_labels == i] == i).mean()), 4)
            for i, category in enumerate(categories)
        },
        'top_confusions': [
            {'actual': actual, 'predicted': predicted, 'count': count}
            for (actual, predicted), count in test_confusions.most_common(8)
        ],
        'method': 'held-out test split (seed 42), 3-view test-time augmentation as in the backend',
        **report(test_labels, test_predictions, categories),
    }
    calibration = {
        'selection_split': 'validation',
        'validation_size': int(len(validation_labels)),
        'target_accuracy_when_confident': TARGET,
        'confidence_threshold': best['confidence'] if best else None,
        'margin_threshold': best['margin'] if best else None,
        'coverage': best['coverage'] if best else None,
        'accuracy_when_confident': best['accuracy_when_confident'] if best else None,
        'grid': table,
    }
    return evaluation, calibration


def main(model_path, dataset):
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'backend'))
    import tensorflow as tf
    from app.services.prediction_service import _views
    from ml.preprocessing.stream_loader import list_files, load_manifest_splits, split_files
    model = tf.keras.models.load_model(model_path)
    if os.path.isfile(dataset) and dataset.lower().endswith('.csv'):
        ((_, _), (pv, yv), (pt, yt)), cats = load_manifest_splits(dataset)
    else:
        paths, labels, cats = list_files(dataset)
        (_, _), (pv, yv), (pt, yt) = split_files(paths, labels)
    import time
    from datetime import datetime, timezone
    validation_probs = predict_all(model, list(pv), _views)
    t0 = time.perf_counter()
    test_probs = predict_all(model, list(pt), _views)
    ms_per_image = (time.perf_counter() - t0) * 1000 / len(pt)
    evaluation, calibration = build_reports(validation_probs, yv, test_probs, yt, cats)
    evaluation['evaluated_at'] = datetime.now(timezone.utc).isoformat(timespec='seconds')
    evaluation['batch_ms_per_image_cpu'] = round(ms_per_image, 1)
    base = os.path.splitext(model_path)[0]
    with open(base + '_eval.json', 'w') as f:
        json.dump(evaluation, f, indent=2)
    with open(base + '_calibration.json', 'w') as f:
        json.dump(calibration, f, indent=2)
    print(json.dumps({k: v for k, v in evaluation.items() if k != 'top_confusions'}, indent=1))
    print('top confusions:', evaluation['top_confusions'][:5])
    print('chosen:', {k: v for k, v in calibration.items() if k != 'grid'})


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--dataset', required=True)
    a = ap.parse_args()
    main(a.model, a.dataset)
