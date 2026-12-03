import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from ml.evaluation.calibrate import build_reports  # noqa: E402


def test_thresholds_use_validation_predictions_not_test_predictions():
    validation_probs = np.array([[0.95, 0.05], [0.05, 0.95]])
    validation_labels = np.array([0, 1])
    test_probs = np.array([[0.05, 0.95], [0.95, 0.05]])
    test_labels = np.array([0, 1])

    evaluation, calibration = build_reports(
        validation_probs, validation_labels, test_probs, test_labels, ['cardboard', 'glass']
    )

    assert calibration['selection_split'] == 'validation'
    assert calibration['validation_size'] == 2
    assert calibration['confidence_threshold'] == 0.8
    assert calibration['margin_threshold'] == 0.4
    assert calibration['accuracy_when_confident'] == 1.0
    assert evaluation['test_accuracy'] == 0.0


def test_stream_loader_excludes_exact_duplicate_files():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
    from ml.preprocessing.stream_loader import list_files

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / 'glass').mkdir()
        (root / 'plastic').mkdir()
        (root / 'glass' / 'same.jpg').write_bytes(b'identical')
        (root / 'plastic' / 'same.jpg').write_bytes(b'identical')

        paths, labels, categories = list_files(str(root))

        assert len(paths) == 0
        assert list(categories) == ['glass', 'plastic']
