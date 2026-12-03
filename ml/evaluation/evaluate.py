"""
Evaluate a trained model and update the database model version record.

Usage: python -m ml.evaluation.evaluate --model ml/saved_models/waste_classifier.h5 --dataset ml/datasets/trashnet
"""
import argparse
import json
import numpy as np
import os

def evaluate(model_path, dataset_path):
    import tensorflow as tf
    from ml.preprocessing.stream_loader import (
        list_files,
        load_manifest_splits,
        split_files,
        make_dataset,
    )

    model = tf.keras.models.load_model(model_path)
    if os.path.isfile(dataset_path) and dataset_path.lower().endswith('.csv'):
        splits, categories = load_manifest_splits(dataset_path)
        (_, _), (_, _), (test_paths, y_test) = splits
    else:
        paths, labels, categories = list_files(dataset_path)
        _, _, (test_paths, y_test) = split_files(paths, labels)
    test_ds = make_dataset(test_paths, y_test, batch_size=32, augment=False, shuffle=False)

    loss, accuracy = model.evaluate(test_ds)

    y_pred = np.argmax(model.predict(test_ds), axis=1)
    from sklearn.metrics import classification_report, confusion_matrix
    report = classification_report(y_test, y_pred, target_names=categories, output_dict=True)

    results = {
        'test_accuracy': float(accuracy),
        'test_loss': float(loss),
        'per_class_metrics': report,
        'categories': categories
    }

    out_path = model_path.replace('.h5', '_eval.json')
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Test accuracy: {accuracy*100:.1f}%")
    print(f"Results saved to: {out_path}")
    return results

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='ml/saved_models/waste_classifier.h5')
    parser.add_argument('--dataset', default='ml/datasets/trashnet')
    args = parser.parse_args()
    evaluate(args.model, args.dataset)
