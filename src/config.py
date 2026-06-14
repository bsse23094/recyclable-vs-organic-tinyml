"""
src/config.py  --  Loads config.yaml and resolves the active preset into a
single flat, validated configuration object used by every script.
"""
import os
from dataclasses import dataclass, field
from typing import List, Optional

import yaml

# Repo root = parent of this file's parent (src/ -> repo/)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.path.join(ROOT, "config.yaml")


@dataclass
class Config:
    preset_name: str
    classes: List[str]
    label_remap: dict
    alpha: float
    input_size: int
    weights: Optional[str]
    fine_tune: bool

    # dataset
    kaggle_slug: str
    raw_dir: str
    processed_dir: str
    splits_dir: str
    split_ratios: dict
    max_per_class: int

    # paths
    models_dir: str
    logs_dir: str

    # train
    seed: int
    batch_size: int
    epochs_head: int
    epochs_finetune: int
    lr_head: float
    lr_finetune: float
    fine_tune_at: int
    early_stopping_patience: int
    reduce_lr_patience: int

    augment: dict = field(default_factory=dict)

    # ---- derived ----
    @property
    def num_classes(self) -> int:
        return len(self.classes)

    @property
    def input_shape(self):
        return (self.input_size, self.input_size, 3)

    def abspath(self, rel: str) -> str:
        return rel if os.path.isabs(rel) else os.path.join(ROOT, rel)

    @property
    def model_stub(self) -> str:
        w = "imagenet" if self.weights else "scratch"
        return f"{self.preset_name}_a{self.alpha}_{self.input_size}px_{w}"


def load_config(preset: Optional[str] = None, path: str = CONFIG_PATH) -> Config:
    with open(path, "r") as f:
        raw = yaml.safe_load(f)

    preset_name = preset or raw["active_preset"]
    if preset_name not in raw["presets"]:
        raise ValueError(
            f"Unknown preset '{preset_name}'. "
            f"Available: {list(raw['presets'])}"
        )
    p = raw["presets"][preset_name]
    ds = raw["dataset"]
    tr = raw["train"]

    cfg = Config(
        preset_name=preset_name,
        classes=raw["classes"],
        label_remap={k.upper(): v for k, v in raw["label_remap"].items()},
        alpha=float(p["alpha"]),
        input_size=int(p["input_size"]),
        weights=p["weights"],            # "imagenet" or None
        fine_tune=bool(p.get("fine_tune", False)),
        kaggle_slug=ds["kaggle_slug"],
        raw_dir=ds["raw_dir"],
        processed_dir=ds["processed_dir"],
        splits_dir=ds["splits_dir"],
        split_ratios=ds["split_ratios"],
        max_per_class=int(ds.get("max_per_class", 0)),
        models_dir=raw["paths"]["models_dir"],
        logs_dir=raw["paths"]["logs_dir"],
        seed=int(tr["seed"]),
        batch_size=int(tr["batch_size"]),
        epochs_head=int(p.get("epochs_head", tr["epochs_head"])),
        epochs_finetune=int(tr["epochs_finetune"]),
        lr_head=float(p.get("lr_head", tr["lr_head"])),
        lr_finetune=float(tr["lr_finetune"]),
        fine_tune_at=int(tr["fine_tune_at"]),
        early_stopping_patience=int(p.get("early_stopping_patience", tr["early_stopping_patience"])),
        reduce_lr_patience=int(p.get("reduce_lr_patience", tr["reduce_lr_patience"])),
        augment=raw["augment"],
    )
    return cfg


if __name__ == "__main__":
    c = load_config()
    print(f"Active preset : {c.preset_name}")
    print(f"Model         : MobileNetV2 alpha={c.alpha}, input={c.input_shape}")
    print(f"Weights       : {c.weights or 'scratch (no ImageNet weights < 0.35)'}")
    print(f"Classes       : {c.classes}")
    print(f"Model stub    : {c.model_stub}")
