"""Lazy CLIP backbone loader.

The embedder is only initialised when a trained head needs it, so the service
starts instantly and works fully offline in heuristic mode.
"""

from __future__ import annotations

import logging
import math
import os
import threading

import numpy as np
from PIL import Image

from aiforensics.config import Settings

logger = logging.getLogger(__name__)

CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def clip_preprocess(image: Image.Image) -> np.ndarray:
    width, height = image.size
    scale = 224 / min(width, height)
    new_width = max(224, int(math.floor(width * scale + 0.5)))
    new_height = max(224, int(math.floor(height * scale + 0.5)))
    image = image.convert("RGB").resize((new_width, new_height), Image.Resampling.BICUBIC)
    left = (new_width - 224) // 2
    top = (new_height - 224) // 2
    image = image.crop((left, top, left + 224, top + 224))
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    return ((pixels - CLIP_MEAN) / CLIP_STD).transpose(2, 0, 1)


class CLIPEmbedder:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.loaded = False
        self.load_error: str | None = None
        self._model = None
        self._processor = None
        self._torch = None
        self._device = "cpu"
        self._backend: str | None = None
        self._session = None
        self._onnx_input: str | None = None
        self._onnx_output: str | None = None
        self._lock = threading.Lock()

    def ensure_loaded(self) -> bool:
        if self.loaded:
            return True
        if self.load_error:
            return False
        with self._lock:
            if self.loaded:
                return True
            try:
                import torch
                from transformers import CLIPModel, CLIPProcessor

                if self.settings.clip_device == "auto":
                    self._device = "cuda" if torch.cuda.is_available() else "cpu"
                else:
                    self._device = self.settings.clip_device

                logger.info(
                    "Loading CLIP backbone %s on %s",
                    self.settings.clip_model_name,
                    self._device,
                )
                model = CLIPModel.from_pretrained(self.settings.clip_model_name)
                model.to(self._device).eval()
                processor = CLIPProcessor.from_pretrained(self.settings.clip_model_name)
                self._torch = torch
                self._model = model
                self._processor = processor
                self._backend = "torch"
                self.loaded = True
                return True
            except Exception as exc:
                torch_error = f"{type(exc).__name__}: {exc}"
                logger.warning("Torch CLIP unavailable, trying ONNX: %s", torch_error)

            if not self.settings.clip_onnx_path.exists():
                self.load_error = torch_error
                return False
            try:
                import onnxruntime as ort

                options = ort.SessionOptions()
                options.intra_op_num_threads = min(8, os.cpu_count() or 4)
                options.inter_op_num_threads = 1
                self._session = ort.InferenceSession(
                    str(self.settings.clip_onnx_path),
                    sess_options=options,
                    providers=["CPUExecutionProvider"],
                )
                self._onnx_input = self._session.get_inputs()[0].name
                self._onnx_output = self._session.get_outputs()[0].name
                self._backend = "onnx"
                self.loaded = True
                logger.info("Loaded ONNX CLIP backbone from %s", self.settings.clip_onnx_path)
                return True
            except Exception as exc:
                self.load_error = f"torch: {torch_error}; onnx: {type(exc).__name__}: {exc}"
                logger.warning("CLIP backbone unavailable: %s", self.load_error)
                return False

    def embed(self, image: Image.Image) -> np.ndarray | None:
        if not self.ensure_loaded():
            return None
        return self.embed_batch([image])

    def embed_batch(self, images: list[Image.Image], batch_size: int = 16) -> np.ndarray | None:
        if not self.ensure_loaded():
            return None
        vectors: list[np.ndarray] = []
        if self._backend == "onnx":
            for start in range(0, len(images), batch_size):
                batch = np.stack(
                    [clip_preprocess(image) for image in images[start:start + batch_size]]
                ).astype(np.float32)
                features = self._session.run(
                    [self._onnx_output], {self._onnx_input: batch}
                )[0]
                features = np.asarray(features, dtype=np.float32)
                norms = np.linalg.norm(features, axis=1, keepdims=True)
                vectors.append(features / np.maximum(norms, 1e-12))
        else:
            torch = self._torch
            with torch.no_grad():
                for start in range(0, len(images), batch_size):
                    batch = images[start:start + batch_size]
                    inputs = self._processor(images=batch, return_tensors="pt")
                    pixel_values = inputs["pixel_values"].to(self._device)
                    features = self._model.get_image_features(pixel_values=pixel_values)
                    features = torch.nn.functional.normalize(features, dim=-1)
                    vectors.append(features.float().cpu().numpy())
        if not vectors:
            return None
        return np.concatenate(vectors, axis=0).astype(np.float32)
