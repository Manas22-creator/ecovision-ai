"""
EcoVision AI – Model Training Script

Usage:
    python3 -m ml.training.train --dataset ml/datasets/trashnet --epochs 15

Streams images from disk so it fits in ~2 GB RAM. See ml/README_DATASET.md for the dataset.
"""
import argparse
import os
import json
import csv
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight
import numpy as np
from ml.preprocessing.stream_loader import (
    list_files,
    load_manifest_splits,
    split_files,
    make_dataset,
)
from ml.training.model_builder import build_mobilenet_model, unfreeze_top_layers


def train(dataset_path, output_path, epochs=15, fine_tune_epochs=8, batch_size=16):
    if os.path.splitext(output_path)[1].lower() not in {'.h5', '.keras'}:
        raise ValueError("Model output must use the .h5 or .keras extension")
    tf.keras.utils.set_random_seed(42)
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    is_manifest = os.path.isfile(dataset_path) and dataset_path.lower().endswith('.csv')
    if is_manifest:
        splits, categories = load_manifest_splits(dataset_path)
        (p_tr, y_tr), (p_va, y_va), (p_te, y_te) = splits
        paths = np.concatenate([p_tr, p_va, p_te])
        labels = np.concatenate([y_tr, y_va, y_te])
    else:
        paths, labels, categories = list_files(dataset_path)
        (p_tr, y_tr), (p_va, y_va), (p_te, y_te) = split_files(paths, labels)
    print(f"Loaded {len(paths)} images across {len(categories)} categories: {categories}", flush=True)
    print(f"Train: {len(p_tr)}, Val: {len(p_va)}, Test: {len(p_te)}", flush=True)
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    output_base = os.path.splitext(output_path)[0]
    history_path = output_base + '_history.json'
    split_manifest_path = output_base + '_split_manifest.csv'

    with open(split_manifest_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['path', 'label', 'source_dataset', 'split'])
        writer.writeheader()
        for split_name, split_paths, split_labels in (
            ('train', p_tr, y_tr), ('validation', p_va, y_va), ('test', p_te, y_te)
        ):
            for path, label in zip(split_paths, split_labels):
                writer.writerow({
                    'path': os.path.relpath(path, dataset_path) if os.path.isdir(dataset_path) else path,
                    'label': categories[int(label)],
                    'source_dataset': os.path.basename(os.path.normpath(dataset_path)),
                    'split': split_name,
                })

    weights = compute_class_weight('balanced', classes=np.unique(y_tr), y=y_tr)
    class_weights = dict(enumerate(weights))
    train_ds = make_dataset(p_tr, y_tr, batch_size, augment=True, shuffle=True)
    val_ds = make_dataset(p_va, y_va, batch_size)
    test_ds = make_dataset(p_te, y_te, batch_size)

    model, base_model = build_mobilenet_model(len(categories), freeze_base=True)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    history = {}

    def callbacks(phase):
        return [
            tf.keras.callbacks.ModelCheckpoint(
                output_base + f'_{phase}_best.keras',
                monitor='val_accuracy', mode='max', save_best_only=True
            ),
            tf.keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=4, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(patience=2, factor=0.5, min_lr=1e-6),
        ]

    def save_history():
        with open(history_path, 'w', encoding='utf-8') as f:
            json.dump(history, f, indent=2)

    print("Phase 1: training classification head", flush=True)
    head_history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, class_weight=class_weights,
                             callbacks=callbacks('head'), verbose=2)
    history['head'] = {key: [float(value) for value in values] for key, values in head_history.history.items()}
    save_history()

    print("Phase 2: fine-tuning top layers", flush=True)
    unfreeze_top_layers(base_model)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    fine_tune_history = model.fit(train_ds, validation_data=val_ds, epochs=fine_tune_epochs, class_weight=class_weights,
                                  callbacks=callbacks('fine_tune'), verbose=2)
    history['fine_tune'] = {
        key: [float(value) for value in values] for key, values in fine_tune_history.history.items()
    }
    save_history()

    _, accuracy = model.evaluate(test_ds, verbose=0)
    print(f"Test accuracy: {accuracy:.4f} ({accuracy*100:.1f}%)", flush=True)
    model.save(output_path)
    metadata_path = output_base + '_metadata.json'
    metadata = {
        'categories': categories, 'num_classes': len(categories),
        'dataset_name': os.path.basename(os.path.normpath(dataset_path)),
        'dataset_size': int(len(paths)), 'test_size': int(len(p_te)),
        'split_seed': 42,
        'split_counts': {'train': int(len(p_tr)), 'validation': int(len(p_va)), 'test': int(len(p_te))},
        'test_accuracy': float(accuracy), 'architecture': 'MobileNetV2 Transfer Learning',
        'img_size': 224, 'input_scale': '[0,1] float32 RGB',
        'class_indices': {category: index for index, category in enumerate(categories)},
        'source_manifest': os.path.abspath(dataset_path) if is_manifest else None,
    }
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2)
    print(f"Model saved: {output_path}", flush=True)
    print(f"Training history saved: {history_path}", flush=True)
    print(f"Split manifest saved: {split_manifest_path}", flush=True)
    return accuracy


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='ml/datasets/trashnet')
    parser.add_argument('--output', default='ml/saved_models/waste_classifier_candidate.h5')
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--fine-tune-epochs', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--overwrite', action='store_true', help='Allow replacing existing model or generated artifacts')
    args = parser.parse_args()
    output_base = os.path.splitext(args.output)[0]
    artifacts = [
        args.output,
        output_base + '_metadata.json',
        output_base + '_history.json',
        output_base + '_split_manifest.csv',
        output_base + '_head_best.keras',
        output_base + '_fine_tune_best.keras',
    ]
    existing = [path for path in artifacts if os.path.exists(path)]
    if existing and not args.overwrite:
        parser.error('Refusing to overwrite existing artifacts; choose a new --output path or pass --overwrite: '
                     + ', '.join(existing))
    train(args.dataset, args.output, args.epochs, args.fine_tune_epochs, args.batch_size)
