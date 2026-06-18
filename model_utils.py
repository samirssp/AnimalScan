from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms


IMAGE_SIZE = 224


@dataclass(frozen=True)
class ClassInfo:
    index: int
    species: str
    breed: str

    @property
    def display_breed(self) -> str:
        return self.breed.replace("_", " ").title()


def get_transforms(train: bool) -> transforms.Compose:
    if train:
        return transforms.Compose(
            [
                transforms.Resize((256, 256)),
                transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.75, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )


def build_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def save_labels(path: Path, classes: list[ClassInfo]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        {"index": item.index, "species": item.species, "breed": item.breed}
        for item in classes
    ]
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_labels(path: Path) -> list[ClassInfo]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [ClassInfo(**item) for item in payload]


def load_image(file_obj) -> Image.Image:
    image = Image.open(file_obj)
    return image.convert("RGB")
