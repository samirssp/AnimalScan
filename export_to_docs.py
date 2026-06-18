from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch

from model_utils import build_model, load_labels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--docs-dir", type=Path, default=Path("docs"))
    args = parser.parse_args()

    model_path = args.artifacts_dir / "model.pt"
    labels_path = args.artifacts_dir / "labels.json"
    if not model_path.exists() or not labels_path.exists():
        raise FileNotFoundError("Expected artifacts/model.pt and artifacts/labels.json")

    labels = load_labels(labels_path)
    model = build_model(num_classes=len(labels), pretrained=False)
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    model.eval()

    args.docs_dir.mkdir(parents=True, exist_ok=True)
    dummy_input = torch.randn(1, 3, 224, 224)
    torch.onnx.export(
        model,
        dummy_input,
        args.docs_dir / "model.onnx",
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    shutil.copy2(labels_path, args.docs_dir / "labels.json")
    print(f"Saved {args.docs_dir / 'model.onnx'}")
    print(f"Saved {args.docs_dir / 'labels.json'}")


if __name__ == "__main__":
    main()
