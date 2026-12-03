"""Unfamiliar-object ("out-of-distribution") detector for the waste classifier.

Softmax confidence is unreliable on objects the model never saw (random noise scored 99.98% "textile"), so we
measure how far an image's feature vector (global-average-pool layer) is from every class's training features:
Mahalanobis distance with class means and a shared Ledoit-Wolf covariance. Threshold = 95th percentile of
held-out in-distribution distances. Usage:
  python -m ml.evaluation.ood --model ml/saved_models/waste_classifier_v3.h5 --dataset ml/datasets/merged_v3 --ood ml/datasets/ood
Writes <model>_ood.npz (means, precision, threshold) and <model>_ood.json (report).
"""
import argparse
import json
import os
import sys
import cv2
import numpy as np


def feature_model(model):
    import tensorflow as tf
    gap = next(l for l in model.layers if 'global_average_pooling' in l.name)
    return tf.keras.Model(model.inputs, [model.output, gap.output])


def features(fmodel, paths, views_fn=None, batch=16):
    out = []
    for i in range(0, len(paths), batch):
        imgs = []
        for path in paths[i:i + batch]:
            img = cv2.imread(path)
            if img is None:
                raise ValueError(f'Could not read image: {path}')
            imgs.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        if views_fn:  # same 3-view averaging as the backend
            x = np.concatenate([views_fn(im, (224, 224)) for im in imgs])
            f = fmodel.predict(x, verbose=0)[1].reshape(len(imgs), 3, -1).mean(axis=1)
        else:
            x = np.stack([cv2.resize(im, (224, 224)).astype(np.float32) / 255.0 for im in imgs])
            f = fmodel.predict(x, verbose=0)[1]
        out.append(f)
    return np.concatenate(out)


def min_mahalanobis(f, means, precision):
    d = f[:, None, :] - means[None, :, :]
    return np.sqrt(np.einsum('ncd,de,nce->nc', d, precision, d)).min(axis=1)


def main(model_path, dataset, ood_dir):
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'backend'))
    import tensorflow as tf
    from sklearn.covariance import LedoitWolf
    from app.services.prediction_service import _views
    from ml.preprocessing.stream_loader import list_files, split_files
    fmodel = feature_model(tf.keras.models.load_model(model_path))
    paths, labels, cats = list_files(dataset)
    (ptr, ytr), (pva, yva), (pte, yte) = split_files(paths, labels)
    ftr = features(fmodel, list(ptr))
    means = np.stack([ftr[ytr == c].mean(axis=0) for c in range(len(cats))]).astype(np.float32)
    centred = np.concatenate([ftr[ytr == c] - means[c] for c in range(len(cats))])
    precision = LedoitWolf().fit(centred).precision_.astype(np.float32)
    val = min_mahalanobis(features(fmodel, list(pva), _views), means, precision)
    test = min_mahalanobis(features(fmodel, list(pte), _views), means, precision)
    ood_paths = sorted(
        os.path.join(root, filename)
        for root, _, files in os.walk(ood_dir)
        for filename in files
        if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.webp'))
    )
    if not ood_paths:
        raise ValueError(f'No OOD images found under {ood_dir}; provide real, labeled unfamiliar-object images.')
    ood = min_mahalanobis(features(fmodel, ood_paths, _views), means, precision)
    report = {
        'feature_dim': int(means.shape[1]),
        'classes': cats,
        'ood_image_count': len(ood_paths),
        'ood_source': os.path.abspath(ood_dir),
        'options': [],
    }
    for pct in (90, 95, 97, 99):
        thr = float(np.percentile(val, pct))
        report['options'].append({'percentile': pct, 'threshold': round(thr, 3), 'in_dist_kept_test': round(float((test <= thr).mean()), 4),
                                  'ood_rejected': round(float((ood > thr).mean()), 4)})
    chosen = next(o for o in report['options'] if o['percentile'] == 95)
    report['chosen'] = chosen
    base = os.path.splitext(model_path)[0]
    np.savez_compressed(base + '_ood.npz', means=means, precision=precision, threshold=np.float32(chosen['threshold']))
    json.dump(report, open(base + '_ood.json', 'w'), indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != 'classes'}, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True); ap.add_argument('--dataset', required=True); ap.add_argument('--ood', required=True)
    a = ap.parse_args()
    main(a.model, a.dataset, a.ood)
