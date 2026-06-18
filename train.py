from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm

from model_utils import ClassInfo, build_model, get_transforms, save_labels


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
CAT_BREEDS = {
    "abyssinian",
    "bengal",
    "birman",
    "bombay",
    "british_shorthair",
    "egyptian_mau",
    "maine_coon",
    "persian",
    "ragdoll",
    "russian_blue",
    "siamese",
    "sphynx",
}


def species_for_breed(breed: str) -> str:
    return "cat" if breed.lower() in CAT_BREEDS else "dog"


def find_split_dir(data_dir: Path, split_name: str) -> Path | None:
    for candidate in (data_dir / split_name, data_dir / split_name.upper()):
        if candidate.exists():
            return candidate
    return None


class PetBreedDataset(Dataset):
    def __init__(self, split_dir: Path, class_to_index: dict[tuple[str, str], int] | None = None, train: bool = True):
        self.split_dir = split_dir
        self.transform = get_transforms(train=train)
        self.samples: list[tuple[Path, int]] = []
        self.classes: list[ClassInfo] = []

        discovered = self._discover_classes()
        if class_to_index is None:
            class_to_index = {key: index for index, key in enumerate(discovered)}

        for (species, breed), index in sorted(class_to_index.items(), key=lambda item: item[1]):
            self.classes.append(ClassInfo(index=index, species=species, breed=breed))
            for breed_dir in self._breed_dirs(species, breed):
                for image_path in breed_dir.rglob("*"):
                    if image_path.suffix.lower() in IMAGE_EXTENSIONS:
                        self.samples.append((image_path, index))

        if not self.samples:
            raise ValueError(f"No images found in {split_dir}")

    def _discover_classes(self) -> list[tuple[str, str]]:
        classes: list[tuple[str, str]] = []
        has_species_dirs = any((self.split_dir / species).is_dir() for species in ("cat", "dog"))

        if not has_species_dirs:
            for breed_dir in sorted(self.split_dir.iterdir()):
                if breed_dir.is_dir():
                    breed = breed_dir.name.lower()
                    classes.append((species_for_breed(breed), breed))
            if classes:
                return classes

        for species_dir in sorted(self.split_dir.iterdir()):
            if not species_dir.is_dir():
                continue
            species = species_dir.name.lower()
            if species not in {"cat", "dog"}:
                continue
            for breed_dir in sorted(species_dir.iterdir()):
                if breed_dir.is_dir():
                    classes.append((species, breed_dir.name.lower()))
        if not classes:
            raise ValueError(
                f"Expected folders like {self.split_dir}/cat/bengal or {self.split_dir}/bengal"
            )
        return classes

    def _breed_dirs(self, species: str, breed: str) -> list[Path]:
        species_breed_dir = self.split_dir / species / breed
        flat_breed_dir = self.split_dir / breed
        return [path for path in (species_breed_dir, flat_breed_dir) if path.exists()]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image_path, label = self.samples[index]
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            return self.transform(image), label


def train_one_epoch(model, loader, criterion, optimizer, device) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in tqdm(loader, desc="train", leave=False):
        inputs = inputs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * inputs.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += inputs.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in tqdm(loader, desc="val", leave=False):
        inputs = inputs.to(device)
        labels = labels.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * inputs.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += inputs.size(0)

    return total_loss / total, correct / total


def make_loaders(data_dir: Path, batch_size: int, val_ratio: float, seed: int):
    train_dir = find_split_dir(data_dir, "train")
    val_dir = find_split_dir(data_dir, "val")
    if train_dir is None:
        raise ValueError(f"Could not find train or TRAIN inside {data_dir}")

    train_dataset = PetBreedDataset(train_dir, train=True)
    class_to_index = {(item.species, item.breed): item.index for item in train_dataset.classes}

    if val_dir is not None:
        val_dataset = PetBreedDataset(val_dir, class_to_index=class_to_index, train=False)
    else:
        val_source = PetBreedDataset(train_dir, class_to_index=class_to_index, train=False)
        if len(train_dataset) < 2:
            raise ValueError("Need at least 2 images when data/val is not provided")
        val_size = max(1, int(len(train_dataset) * val_ratio))
        train_size = len(train_dataset) - val_size
        indices = torch.randperm(len(train_dataset), generator=torch.Generator().manual_seed(seed)).tolist()
        train_dataset = Subset(train_dataset, indices[:train_size])
        val_dataset = Subset(val_source, indices[train_size:])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, val_loader, class_to_index


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, class_to_index = make_loaders(args.data_dir, args.batch_size, args.val_ratio, args.seed)
    classes = [
        ClassInfo(index=index, species=species, breed=breed)
        for (species, breed), index in sorted(class_to_index.items(), key=lambda item: item[1])
    ]

    model = build_model(num_classes=len(classes), pretrained=not args.no_pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    best_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        print(
            f"epoch {epoch:02d}/{args.epochs} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.3f}"
        )

        if val_acc >= best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), args.artifacts_dir / "model.pt")
            save_labels(args.artifacts_dir / "labels.json", classes)

    print(f"Best validation accuracy: {best_acc:.3f}")
    print(f"Saved model to {args.artifacts_dir / 'model.pt'}")


if __name__ == "__main__":
    main()
