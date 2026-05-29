"""
Single-video inference engine for MultiVID.

Handles:
  - Video loading (file / RTSP / HLS / raw frames)
  - Adaptive frame sampling (scene change detection)
  - Batched encoding with stream results
  - Result aggregation and formatting
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import AsyncGenerator, Optional, Union

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import autocast

logger = logging.getLogger(__name__)


class VideoIntelligenceEngine:
    """
    High-level inference engine — loads model, processes video, yields results.

    Thread safety: `process_file` is sync and thread-safe.
    `process_stream_async` is async and must be called from an event loop.
    """

    def __init__(self, cfg: dict, checkpoint: Optional[str] = None):
        self.cfg    = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model  = self._build_model(cfg, checkpoint)
        self.model.eval()
        logger.info("Engine initialized on %s", self.device)

    def _build_model(self, cfg: dict, checkpoint: Optional[str]) -> nn.Module:
        from multivid.models import build_model
        model = build_model(cfg["model"])
        if checkpoint:
            state = torch.load(checkpoint, map_location=self.device)
            model.load_state_dict(state.get("model", state), strict=False)
            logger.info("Loaded checkpoint: %s (epoch=%s)", checkpoint, state.get("epoch", "?"))
        return model.to(self.device)

    @torch.inference_mode()
    def process_file(
        self,
        path: Union[str, Path],
        tasks: list[str] = None,
        config: Optional[dict] = None,
        output_format: str = "json",
    ) -> dict:
        tasks  = tasks or ["detection", "action_recognition"]
        config = config or {}

        frames, audio_mel, metadata = self._load_video(str(path), config)

        results = {"source": str(path), "metadata": metadata, "events": []}

        stride = config.get("output_stride", self.cfg["inference"]["output_stride"])
        batch_size = self.cfg["inference"]["batch_size"]

        for i in range(0, len(frames), stride * batch_size):
            batch_frames = frames[i:i + stride * batch_size:stride]
            if not batch_frames:
                break

            frame_tensor = self._preprocess_frames(batch_frames)
            audio_batch  = self._slice_audio(audio_mel, i, len(batch_frames))

            with autocast(enabled=self.cfg["inference"].get("precision") == "fp16"):
                outputs = self.model(
                    visual_frames=frame_tensor.to(self.device),
                    audio_mel=audio_batch.to(self.device) if audio_batch is not None else None,
                )

            events = self._decode_outputs(outputs, tasks, i, metadata["fps"], config)
            results["events"].extend(events)

        results["n_frames_processed"] = len(frames) // stride
        return results

    async def process_stream_async(
        self,
        source: str,
        tasks: list[str],
        config: dict,
    ) -> AsyncGenerator[dict, None]:
        """Async generator: yields per-frame results as they are computed."""
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video source: {source}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_buffer = []
        frame_idx    = 0

        try:
            while True:
                ret, frame = await asyncio.to_thread(cap.read)
                if not ret:
                    break

                frame_buffer.append(frame)
                frame_idx += 1

                if len(frame_buffer) >= 8:
                    result = await asyncio.to_thread(
                        self._process_frame_batch, frame_buffer, tasks, config, frame_idx, fps
                    )
                    result["progress"] = frame_idx / max(total_frames, 1)
                    yield result
                    frame_buffer = []

            # Flush remaining frames
            if frame_buffer:
                result = await asyncio.to_thread(
                    self._process_frame_batch, frame_buffer, tasks, config, frame_idx, fps
                )
                result["progress"] = 1.0
                yield result
        finally:
            cap.release()

    @torch.inference_mode()
    def _process_frame_batch(
        self, frames: list[np.ndarray], tasks: list[str], config: dict,
        frame_idx: int, fps: float,
    ) -> dict:
        frame_tensor = self._preprocess_frames(frames)
        with autocast(enabled=True):
            outputs = self.model(visual_frames=frame_tensor.to(self.device))
        return self._decode_outputs(outputs, tasks, frame_idx, fps, config)

    def _load_video(self, path: str, config: dict) -> tuple[list[np.ndarray], Optional[np.ndarray], dict]:
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        n   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()

        metadata = {"fps": fps, "width": w, "height": h, "n_frames": n}
        return frames, None, metadata  # audio_mel=None (placeholder)

    def _preprocess_frames(self, frames: list[np.ndarray]) -> torch.Tensor:
        mean = torch.tensor([0.485, 0.456, 0.406])
        std  = torch.tensor([0.229, 0.224, 0.225])

        processed = []
        for frame in frames:
            frame_resized = cv2.resize(frame, (224, 224))
            t = torch.from_numpy(frame_resized).float() / 255.0
            t = (t - mean) / std
            processed.append(t.permute(2, 0, 1))

        stack = torch.stack(processed)   # (T, C, H, W)
        return stack.unsqueeze(0)        # (1, T, C, H, W)

    def _slice_audio(self, audio_mel, frame_idx: int, n_frames: int):
        return None  # placeholder — wire in audio loader

    def _decode_outputs(
        self, outputs: dict, tasks: list[str], frame_idx: int, fps: float, config: dict
    ) -> list[dict]:
        events = []
        ts = frame_idx / max(fps, 1e-3)

        if "detection" in tasks and "det_logits" in outputs:
            threshold = config.get("detection_threshold", 0.45)
            dets = self._decode_detections(outputs, threshold)
            for d in dets:
                events.append({
                    "type":       "detection",
                    "timestamp":  ts,
                    "frame_idx":  frame_idx,
                    "label":      d["label"],
                    "confidence": d["confidence"],
                    "bbox":       d["bbox"],
                    "track_id":   d.get("track_id"),
                })

        if "action_recognition" in tasks and "action_logits" in outputs:
            logits = outputs["action_logits"]
            probs  = logits.softmax(-1)
            top1   = probs.argmax(-1).item()
            conf   = probs.max(-1).values.item()
            events.append({
                "type":       "action",
                "timestamp":  ts,
                "frame_idx":  frame_idx,
                "label":      f"action_{top1}",
                "confidence": conf,
            })

        return events

    def _decode_detections(self, outputs: dict, threshold: float) -> list[dict]:
        return []  # placeholder — wire in RT-DETR decoder

    def shutdown(self):
        del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("Engine shut down.")
