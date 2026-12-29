import io
import json
import os
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

import torch

from src.features import Featurizer
from src.model import FastText, collate

DEFAULT_LABELS = ["billing", "technical", "account", "general"]


class TicketPredictor:

    def __init__(self, model_dir=None):
        project_root = Path(__file__).resolve().parents[1]
        model_dir = Path(model_dir) if model_dir else project_root / "models"
        model_dir.mkdir(parents=True, exist_ok=True)

        self.model_dir = model_dir
        self.degraded_mode = False
        self.model = None
        self.featurizer = None

        config_path = model_dir / "config.json"
        featurizer_path = model_dir / "featurizer.json"
        model_path = model_dir / "model.pt"

        if not (config_path.exists() and featurizer_path.exists() and model_path.exists()):
            artifact_url = os.getenv("TICKETROUTER_MODEL_URL", "").strip()
            if artifact_url:
                try:
                    self._download_and_extract(artifact_url, model_dir)
                except Exception as exc:
                    print(f"[TicketPredictor] Model download failed: {exc}")

        if config_path.exists() and featurizer_path.exists() and model_path.exists():
            with open(config_path, "r") as file:
                self.config = json.load(file)

            self.labels = self.config["labels"]
            self.model_version = self.config.get("mlflow_run_id", "unknown")
            self.featurizer = Featurizer.load(featurizer_path)

            self.model = FastText(
                num_embeddings=self.config["num_embeddings"],
                dim=self.config["dim"],
                num_classes=len(self.labels),
            )

            state_dict = torch.load(
                model_path,
                map_location="cpu",
                weights_only=True,
            )
            self.model.load_state_dict(state_dict)
            self.model.eval()
        else:
            # Degraded fallback so the API stays up when weights are absent
            self.degraded_mode = True
            self.config = {}
            self.labels = DEFAULT_LABELS
            self.model_version = "fallback-no-weights"

    @staticmethod
    def _download_and_extract(url: str, target_dir: Path) -> None:
        req = urllib.request.Request(url, headers={"User-Agent": "TicketRouter/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()

        if url.endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                zf.extractall(target_dir)
        elif url.endswith((".tar.gz", ".tgz")):
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
                tf.extractall(target_dir)
        else:
            # Direct single-file fallback if a raw URL is ever used
            (target_dir / "model.pt").write_bytes(data)

        # If archive extracted into a single subdirectory (e.g. models/config.json), flatten it
        nested = target_dir / "models"
        if nested.is_dir() and (nested / "config.json").exists():
            for item in nested.iterdir():
                dest = target_dir / item.name
                if not dest.exists():
                    item.rename(dest)

    def predict(self, text: str) -> dict:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Ticket text cannot be empty.")

        start_time = time.perf_counter()

        if self.degraded_mode or self.model is None or self.featurizer is None:
            latency_ms = (time.perf_counter() - start_time) * 1000
            top_predictions = [
                {"queue": self.labels[0], "confidence": 0.25},
            ]
            return {
                "predicted_queue": self.labels[0],
                "confidence": 0.25,
                "top_predictions": top_predictions,
                "inference_latency_ms": round(latency_ms, 3),
                "model_version": self.model_version,
                "degraded_mode": True,
            }

        token_ids = self.featurizer.transform_one(text)
        input_ids, offsets = collate([token_ids])

        with torch.inference_mode():
            logits = self.model(input_ids, offsets)
            probabilities = torch.softmax(logits, dim=1)[0]

        top_values, top_indices = torch.topk(
            probabilities,
            k=min(3, len(self.labels)),
        )

        latency_ms = (time.perf_counter() - start_time) * 1000

        top_predictions = [
            {
                "queue": self.labels[index.item()],
                "confidence": round(value.item(), 4),
            }
            for value, index in zip(top_values, top_indices)
        ]

        return {
            "predicted_queue": top_predictions[0]["queue"],
            "confidence": top_predictions[0]["confidence"],
            "top_predictions": top_predictions,
            "inference_latency_ms": round(latency_ms, 3),
            "model_version": self.model_version,
        }
