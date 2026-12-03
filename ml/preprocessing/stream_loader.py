"""Low-memory dataset pipeline: images are decoded from disk per batch, never held in RAM all at once."""
import os
import hashlib
import csv
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from ml.preprocessing.augmentation import create_augmentation_layer

IMG_SIZE = 224
EXTS = ('.jpg', '.jpeg', '.png')
MANIFEST_SPLITS = ('train', 'validation', 'test')


def list_files(dataset_path):
    if os.path.isfile(dataset_path) and dataset_path.lower().endswith('.csv'):
        return _list_manifest_files(dataset_path)
    categories = sorted(d for d in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, d)))
    paths, labels = [], []
    hash_paths = {}
    for cat in categories:
        folder = os.path.join(dataset_path, cat)
        for f in sorted(os.listdir(folder)):
            if f.lower().endswith(EXTS):
                path = os.path.join(folder, f)
                with open(path, 'rb') as image_file:
                    digest = hashlib.sha256(image_file.read()).hexdigest()
                hash_paths.setdefault(digest, []).append((cat, path))

    # Conflicting hashes are excluded; identical same-label files contribute one occurrence.
    for duplicate_paths in hash_paths.values():
        category_names = {cat for cat, _ in duplicate_paths}
        if len(category_names) == 1:
            cat, path = sorted(duplicate_paths, key=lambda item: item[1])[0]
            paths.append(path)
            labels.append(categories.index(cat))

    return np.array(paths), np.array(labels), categories


def _list_manifest_files(manifest_path):
    """Load a preparation manifest using the canonical ten-class model order."""
    from ml.datasets.prepare_ten_class_dataset import MODEL_CATEGORIES

    paths, labels = [], []
    with open(manifest_path, newline='', encoding='utf-8-sig') as source:
        reader = csv.DictReader(source)
        required = {'path', 'target_class', 'split'}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(
                f"Dataset manifest must contain columns: {', '.join(sorted(required))}"
            )
        for row in reader:
            category = row['target_class'].strip().lower()
            if category not in MODEL_CATEGORIES:
                raise ValueError(f"Unknown class in dataset manifest: {row['target_class']}")
            if row['split'] not in MANIFEST_SPLITS:
                raise ValueError(f"Unknown split in dataset manifest: {row['split']}")
            if not os.path.isfile(row['path']):
                raise FileNotFoundError(f"Manifest image not found: {row['path']}")
            paths.append(row['path'])
            labels.append(MODEL_CATEGORIES.index(category))
    return np.array(paths), np.array(labels), MODEL_CATEGORIES


def load_manifest_splits(manifest_path):
    """Return paths and labels in the manifest's fixed train/validation/test splits."""
    paths, labels, categories = list_files(manifest_path)
    split_by_path = {}
    with open(manifest_path, newline='', encoding='utf-8-sig') as source:
        for row in csv.DictReader(source):
            split_by_path[row['path']] = row['split']
    split_paths = []
    for split in MANIFEST_SPLITS:
        indices = [i for i, path in enumerate(paths) if split_by_path[path] == split]
        split_paths.append((paths[indices], labels[indices]))
    return tuple(split_paths), categories


def split_files(paths, labels, seed=42):
    p_tr, p_te, y_tr, y_te = train_test_split(paths, labels, test_size=0.15, random_state=seed, stratify=labels)
    p_tr, p_va, y_tr, y_va = train_test_split(p_tr, y_tr, test_size=0.15 / 0.85, random_state=seed, stratify=y_tr)
    return (p_tr, y_tr), (p_va, y_va), (p_te, y_te)


def _load(path, label):
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
    return tf.cast(img, tf.float32) / 255.0, label


def make_dataset(paths, labels, batch_size=16, augment=False, shuffle=False):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(len(paths), seed=42, reshuffle_each_iteration=True)
    ds = ds.map(_load, num_parallel_calls=4)
    ds = ds.batch(batch_size)
    if augment:
        aug = create_augmentation_layer()
        ds = ds.map(lambda x, y: (aug(x, training=True), y), num_parallel_calls=2)
    opts = tf.data.Options()
    opts.threading.private_threadpool_size = 4  # container caps thread creation
    return ds.prefetch(2).with_options(opts)
