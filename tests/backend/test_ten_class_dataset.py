import csv

from PIL import Image

from ml.datasets.prepare_ten_class_dataset import (
    ADDITIONAL_SOURCE_MAP,
    CLASSES,
    REALWASTE_MAP,
    TRASHNET_MAP,
    collect_source,
    validate_and_deduplicate,
)


def test_ten_class_order_is_exact():
    assert CLASSES == [
        "Battery", "Cardboard", "Glass", "Metal", "Organic",
        "Paper", "Plastic", "Rubber", "Textile", "Trash",
    ]


def test_realwaste_source_mapping_covers_all_available_classes():
    assert REALWASTE_MAP["Food Organics"] == "Organic"
    assert REALWASTE_MAP["Vegetation"] == "Organic"
    assert REALWASTE_MAP["Textile Trash"] == "Textile"
    assert REALWASTE_MAP["Miscellaneous Trash"] == "Trash"


def test_trashnet_mapping_preserves_existing_class_names():
    assert TRASHNET_MAP == {
        "cardboard": "Cardboard",
        "glass": "Glass",
        "metal": "Metal",
        "paper": "Paper",
        "plastic": "Plastic",
        "trash": "Trash",
    }


def test_additional_source_mapping_includes_battery_and_rubber():
    assert ADDITIONAL_SOURCE_MAP == {"Battery": "Battery", "Rubber": "Rubber"}


def test_validation_retains_one_same_label_duplicate_and_excludes_corruption(tmp_path):
    source = tmp_path / "source"
    battery = source / "Battery"
    battery.mkdir(parents=True)
    original = battery / "battery.jpg"
    duplicate = battery / "battery-copy.jpg"
    corrupted = battery / "corrupted.jpg"
    Image.new("RGB", (4, 4), color=(20, 40, 60)).save(original)
    duplicate.write_bytes(original.read_bytes())
    corrupted.write_bytes(b"not an image")

    rows = collect_source(source, ADDITIONAL_SOURCE_MAP, "test")
    valid, quality = validate_and_deduplicate(rows)

    assert len(valid) == 1
    assert valid[0]["target_class"] == "Battery"
    assert quality["corrupted"] == 1
    assert quality["exact_duplicate_occurrences_removed"] == 1


def test_validation_excludes_cross_class_duplicate_group(tmp_path):
    source = tmp_path / "source"
    battery = source / "Battery"
    rubber = source / "Rubber"
    battery.mkdir(parents=True)
    rubber.mkdir(parents=True)
    image = battery / "item.jpg"
    Image.new("RGB", (4, 4), color=(100, 120, 140)).save(image)
    (rubber / "same-item.jpg").write_bytes(image.read_bytes())

    rows = collect_source(source, ADDITIONAL_SOURCE_MAP, "test")
    valid, quality = validate_and_deduplicate(rows)

    assert valid == []
    assert quality["duplicate_conflicts_removed"] == 1
    assert quality["duplicate_conflict_occurrences_removed"] == 2


def test_manifest_loader_uses_canonical_ten_class_indices(tmp_path):
    from ml.preprocessing.stream_loader import load_manifest_splits

    image_paths = []
    for index in range(len(CLASSES)):
        path = tmp_path / f"{index}.jpg"
        Image.new("RGB", (2, 2), color=(index, index, index)).save(path)
        image_paths.append(path)

    manifest_path = tmp_path / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "target_class", "split"])
        writer.writeheader()
        for index, (category, path) in enumerate(zip(CLASSES, image_paths)):
            writer.writerow({
                "path": str(path),
                "target_class": category,
                "split": ("train", "validation", "test")[index % 3],
            })

    splits, categories = load_manifest_splits(str(manifest_path))

    assert categories == [category.lower() for category in CLASSES]
    assert sorted(label for _, labels in splits for label in labels.tolist()) == list(range(10))
