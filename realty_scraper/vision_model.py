"""ConvNeXt inference and room aggregation compatible with the team's predict.py."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image

from .config import VisionConfig

ROOMS = ("kitchen", "bathroom", "living_room", "bedroom")
LEVELS = ("1", "2", "3", "4", "5")


class PhotoError(Exception):
    """Retry the whole listing instead of replacing its score with a partial gallery."""


class Prediction(NamedTuple):
    room: str
    confidence: float
    probabilities: tuple
    value: float | None


def checkpoints(folder: Path) -> dict[str, Path]:
    files = {"room": folder / "room.pt"}
    for room in ROOMS:
        file = folder / f"condition_{room}.pt"
        if room != "bedroom" or file.is_file():
            files[room] = file
    missing = [p.name for p in files.values() if not p.is_file()]
    if missing:
        raise RuntimeError(f"В папку {folder} положите обученные модели коллег — " + ", ".join(missing))
    return files


def fingerprint(files, cfg: VisionConfig) -> str:
    # Old scores also expire when aggregation or the inference recipe changes.
    key = hashlib.sha256(f"convnext-v1/{cfg.prob_cutoff}/{cfg.room_conf_min}".encode())
    for name, path in files.items():
        key.update(name.encode())
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                key.update(chunk)
    return key.hexdigest()


def photo_value(probabilities, cutoff):
    p = np.array(probabilities, dtype=float)
    p[p < cutoff] = 0.0
    total = p.sum()
    if not total or not np.isfinite(total):
        return None
    return float((p / total * np.arange(1, 6)).sum())


def aggregate(predictions, rooms, minimum):
    fields, missing = {}, []
    for room in ROOMS:
        found = [p for p in predictions if p.room == room and p.confidence >= minimum]
        used = [p.value for p in found if p.value is not None]
        if room in rooms and not found:
            missing.append(room)
        raw = float(np.mean(used)) if used else None
        fields[f"has_{room}"] = int(bool(found))
        fields[f"n_{room}"] = len(found)
        fields[f"n_used_{room}"] = len(used)
        fields[f"cond_raw_{room}"] = None if raw is None else round(raw, 3)
        # Round the unrounded mean half up, matching aggregation.py even at x.5.
        fields[f"cond_{room}"] = None if raw is None else int(np.floor(raw + 0.5))
    fields["rooms_missing"] = ";".join(missing)
    return fields


class Predictor:
    def __init__(self, files, cfg: VisionConfig):
        # The collector and the statistics command work without PyTorch.
        import torch
        from torchvision import models, transforms as T

        self.cfg = cfg
        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.transform = T.Compose([
            T.Resize((224, 224)), T.ToTensor(),
            T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        self.models = {}
        for task, path in files.items():
            try:
                ckpt = torch.load(path, map_location="cpu", weights_only=True)
                labels = [str(x) for x in ckpt["classes"]]
                if not labels or len(set(labels)) != len(labels):
                    raise ValueError("invalid class list")
                if task == "room":
                    if not (set(files) - {"room"}).issubset(labels):
                        raise ValueError("missing room classes")
                elif set(labels) != set(LEVELS):
                    raise ValueError("expected condition levels 1 to 5")
                # The checkpoint already contains all parameters. No network download.
                # Avoid allocating and randomising a second copy of each full network.
                with torch.device("meta"):
                    net = models.convnext_tiny(weights=None, num_classes=len(labels))
                net.load_state_dict(ckpt["state_dict"], strict=True, assign=True)
                del ckpt
            except Exception as exc:
                raise RuntimeError(f"Не удалось прочитать {path.name}. Проверьте набор весов ConvNeXt Tiny "
                                   "и классы в файле. Точная причина в журнале vision.") from exc
            self.models[task] = (net.eval().to(self.device), labels)

    def _read(self, path):
        try:
            with Image.open(path) as image:
                return self.transform(image.convert("RGB"))
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            raise PhotoError(f"Не удалось прочитать снимок {path}") from exc

    def _probabilities(self, task, images):
        model, labels = self.models[task]
        p = self.torch.softmax(model(images), dim=1).cpu().numpy()
        if not np.isfinite(p).all():
            raise RuntimeError("Модель вернула недопустимые вероятности. Проверьте веса.")
        return labels, p

    def predict(self, paths):
        results = []
        with self.torch.inference_mode():
            for start in range(0, len(paths), self.cfg.batch_size):
                batch = paths[start:start + self.cfg.batch_size]
                images = self.torch.stack([self._read(p) for p in batch]).to(self.device)
                labels, scores = self._probabilities("room", images)
                indices = scores.argmax(axis=1)
                # Select before rounding, then use four decimals for both thresholds.
                rows = [Prediction(labels[j], float(np.round(scores[i, j], 4)), (None,) * 5, None)
                        for i, j in enumerate(indices)]
                for room in ROOMS:
                    selected = [i for i, row in enumerate(rows)
                                if row.room == room and row.confidence >= self.cfg.room_conf_min]
                    if not selected or room not in self.models:
                        continue
                    classes, probs = self._probabilities(room, images[selected])
                    ordered = probs[:, [classes.index(level) for level in LEVELS]]
                    for i, values in zip(selected, np.round(ordered, 4).tolist()):
                        rows[i] = Prediction(room, rows[i].confidence, tuple(values),
                                             photo_value(values, self.cfg.prob_cutoff))
                results.extend(rows)
        return results
