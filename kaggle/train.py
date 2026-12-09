import csv
import json
import os
import random
import time
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


STUDENT_ID = "FA23-BCS-058"
SEED = 1816618007
INPUT_ROOT = Path("/kaggle/input")
OUTPUT_ROOT = Path("/kaggle/working")

# Replace these with the owner/slug values of the three private Kaggle datasets.
SPLITS_DATASET_SLUG = "<kaggle-username>/<splits-dataset-slug>"
BATCH_DATASET_SLUG = "<kaggle-username>/<batch-dataset-slug>"
CHECKPOINT_DATASET_SLUG = "<kaggle-username>/<checkpoint-dataset-slug>"

INITIAL_EPOCHS = 15
RETRAIN_EPOCHS = 5
REPLAY_COUNT = 30000
BATCH_SIZE = 64
NUM_WORKERS = 2


def dataset_mount(slug):
    owner, name = slug.split("/", 1)
    candidates = [
        INPUT_ROOT / "datasets" / owner / name,
        INPUT_ROOT / name,
    ]
    return next((path for path in candidates if path.is_dir()), None)


def find_dataset_file(slug, filename):
    root = dataset_mount(slug)
    if root is None:
        return None
    matches = sorted(root.rglob(filename))
    return matches[0] if matches else None


def find_food_root():
    known = [
        INPUT_ROOT / "datasets" / "dansbecker" / "food-101" / "food-101" / "food-101",
        INPUT_ROOT / "food-101" / "food-101",
        INPUT_ROOT / "food-101",
    ]
    for path in known:
        if (path / "meta" / "classes.txt").is_file() and (path / "images").is_dir():
            return path
    food_dataset = INPUT_ROOT / "datasets" / "dansbecker" / "food-101"
    if food_dataset.is_dir():
        for classes_file in food_dataset.rglob("classes.txt"):
            if classes_file.parent.name == "meta":
                root = classes_file.parent.parent
                if (root / "images").is_dir():
                    return root
    raise FileNotFoundError(
        "Could not find Food-101 root containing meta/classes.txt and images/"
    )


class FoodIds(Dataset):
    def __init__(self, rows, food_root, class_to_index, transform):
        self.rows = rows
        self.food_root = food_root
        self.class_to_index = class_to_index
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        image_id, label = self.rows[index]
        image_path = self.food_root / "images" / f"{image_id}.jpg"
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        return self.transform(image), self.class_to_index[label]


def rows_from_ids(path):
    rows = []
    for image_id in path.read_text(encoding="utf-8").splitlines():
        image_id = image_id.strip()
        if image_id:
            rows.append((image_id, image_id.split("/", 1)[0]))
    return rows


def rows_from_batch(path):
    rows = []
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            image_id = row["image_id"].strip()
            label = row["label"].strip()
            if image_id and label:
                rows.append((image_id.removesuffix(".jpg"), label))
    if not rows:
        raise ValueError(f"No labeled rows found in batch file: {path}")
    return rows


def make_loader(rows, food_root, class_to_index, transform, shuffle):
    dataset = FoodIds(rows, food_root, class_to_index, transform)
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=NUM_WORKERS > 0,
    )


def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            predictions = model(images).argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
    return correct / total if total else 0.0


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    gpu_count = torch.cuda.device_count()
    print(f"Visible GPU count: {gpu_count}")
    for index in range(gpu_count):
        print(f"GPU {index}: {torch.cuda.get_device_name(index)}")
    if gpu_count == 0:
        raise RuntimeError("Enable a Kaggle GPU accelerator before running training.")

    food_root = find_food_root()
    train_file = find_dataset_file(SPLITS_DATASET_SLUG, "train.txt")
    test_file = find_dataset_file(SPLITS_DATASET_SLUG, "test.txt")
    if train_file is None or test_file is None:
        raise FileNotFoundError(
            "The private splits dataset must contain train.txt and test.txt. "
            "Set SPLITS_DATASET_SLUG to its owner/slug."
        )

    classes = [
        line.strip()
        for line in (food_root / "meta" / "classes.txt").read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]
    class_to_index = {name: index for index, name in enumerate(classes)}

    train_rows = rows_from_ids(train_file)
    test_rows = rows_from_ids(test_file)
    checkpoint_file = find_dataset_file(CHECKPOINT_DATASET_SLUG, "model.pt")
    old_metrics_file = find_dataset_file(CHECKPOINT_DATASET_SLUG, "metrics.json")
    is_retraining = checkpoint_file is not None

    if is_retraining:
        batch_root = dataset_mount(BATCH_DATASET_SLUG)
        batch_files = (
            sorted(batch_root.rglob("batch_*.csv")) if batch_root is not None else []
        )
        if not batch_files:
            raise FileNotFoundError(
                "Checkpoint exists but no batch_*.csv is mounted from the batch dataset."
            )
        batch_file = batch_files[-1]
        batch_rows = rows_from_batch(batch_file)
        if len(train_rows) > REPLAY_COUNT:
            replay_rows = random.Random(SEED).sample(train_rows, REPLAY_COUNT)
        else:
            replay_rows = train_rows
        training_rows = batch_rows + replay_rows
        epochs = RETRAIN_EPOCHS
        print(
            f"Retraining from {checkpoint_file.name} on {len(batch_rows)} batch "
            f"rows plus {len(replay_rows)} replay rows for {epochs} epochs."
        )
    else:
        batch_file = None
        training_rows = train_rows
        epochs = INITIAL_EPOCHS
        print(f"Initial training on {len(training_rows)} training IDs for {epochs} epochs.")

    unknown_labels = sorted(
        {label for _, label in training_rows + test_rows if label not in class_to_index}
    )
    if unknown_labels:
        raise ValueError(f"Unknown Food-101 labels: {unknown_labels[:10]}")

    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )
    test_transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )
    train_loader = make_loader(
        training_rows, food_root, class_to_index, train_transform, shuffle=True
    )
    test_loader = make_loader(
        test_rows, food_root, class_to_index, test_transform, shuffle=False
    )

    device = torch.device("cuda")
    base_model = models.resnet50(
        weights=None if is_retraining else models.ResNet50_Weights.DEFAULT
    )
    base_model.fc = nn.Linear(base_model.fc.in_features, len(classes))
    if is_retraining:
        state = torch.load(checkpoint_file, map_location="cpu", weights_only=True)
        base_model.load_state_dict(state)
    model = nn.DataParallel(base_model) if gpu_count > 1 else base_model
    model = model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    loss_function = nn.CrossEntropyLoss()
    started = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(images), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        average_loss = total_loss / max(1, len(train_loader))
        print(f"Epoch {epoch + 1}/{epochs} - loss: {average_loss:.4f}")

    accuracy = evaluate(model, test_loader, device)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed_minutes = round((time.perf_counter() - started) / 60, 2)

    unwrapped_model = model.module if isinstance(model, nn.DataParallel) else model
    torch.save(unwrapped_model.state_dict(), OUTPUT_ROOT / "model.pt")
    (OUTPUT_ROOT / "classes.json").write_text(
        json.dumps(classes, indent=2), encoding="utf-8"
    )

    previous_metrics = {}
    if old_metrics_file is not None:
        previous_metrics = json.loads(old_metrics_file.read_text(encoding="utf-8"))
    metrics = {
        "accuracy": round(accuracy, 6),
        "model_version": os.environ.get(
            "MODEL_VERSION", f"kaggle-{int(time.time())}"
        ),
        "trained_on_batch": batch_file.stem if batch_file else "none",
        "gpus": previous_metrics.get("gpus", gpu_count),
        "train_minutes": previous_metrics.get("train_minutes", elapsed_minutes),
        "student_id": STUDENT_ID,
    }
    (OUTPUT_ROOT / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print(f"Test top-1 accuracy: {metrics['accuracy']:.4f}")
    print(f"Saved outputs under {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
