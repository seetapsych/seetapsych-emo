"""Offline video inference and AUCanvas-style facial affect visualization.

On Ubuntu/WSL, MediaPipe needs libGLESv2.so.2 even in headless mode:
    sudo apt install libgles2 libegl1
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NamedTuple, Optional

import cv2
import numpy
from seetapsych_lib.runtime.factory import Factory
from seetapsych_lib.runtime.parallel_runner import ParallelRunner as Runner
from seetapsych_lib.runtime.pipeline import Pipeline

EMOTION_PACKAGE_UID = "2951cff6-46c0-4506-8f6b-ba016a00a35b"
RETINAFACE_PACKAGE_UID = "c938b879-44db-45b0-9a5d-8377f0ace5e5"
FACE_MESH_PACKAGE_UID = "8e646eec-e50f-4102-a658-1449d04296fb"
EXPRESSION_NAMES = ("neutral", "anger", "disgust", "fear", "happy", "sad", "surprise")
EXPRESSION_COLOR = (100, 220, 130)
AU_COLOR = (70, 195, 245)
AU_THRESHOLD = 0.5
VA_NEGATIVE = (205, 145, 75)
VA_NEUTRAL = (170, 170, 170)
VA_POSITIVE = (70, 175, 245)
DEFAULT_TRAIL_SECONDS = 5.0
VAPoint = tuple[float, float]
VATrail = tuple[VAPoint, ...]
PANEL_BACKGROUND = (27, 27, 27)
FACE_COLORS = ((70, 225, 140), (235, 180, 95), (100, 195, 250), (215, 145, 245))

# AU labels, muscle regions and drawing routines adapted from
# AU-Canvas, developed by Awakening AI: https://github.com/awakening-ai/AUCanvas
# AUCanvas Non-Commercial License
# Copyright (c) 2025 Awakening AI
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
# documentation files (the "Software"), to use, copy, modify, and distribute the Software, subject to the
# following conditions:
#
# 1. Non-Commercial Use Only
#    The Software may be used only for research, educational, or personal purposes.
#    Commercial use of the Software, in whole or in part, is strictly prohibited without prior written permission
#    from Awakening AI.
# 2. Attribution
#    Any use, copy, or distribution of the Software must include appropriate credit to:
#    "AU-Canvas, developed by Awakening AI" along with a link to the project's GitHub repository.
# 3. Redistribution
#    Redistribution of the Software, with or without modification, must retain this license, copyright notice,
#    and attribution.
# 4. No Warranty
#    The Software is provided "AS IS", without warranty of any kind, express or implied, including but not limited
#    to warranties of merchantability, fitness for a particular purpose, or non-infringement.
#    In no event shall the authors or copyright holders be liable for any claim, damages, or other liability,
#    arising from the use of the Software.
# 5. Commercial Licensing
#    To obtain rights for commercial use (including, but not limited to, use in products, services, or for-profit
#    research), please contact Awakening AI to arrange a separate licensing agreement.

AU_LABELS = {
    "AU1": "Inner brow raiser",
    "AU2": "Outer brow raiser",
    "AU4": "Brow lowerer",
    "AU5": "Upper lid raiser",
    "AU6": "Cheek raiser",
    "AU7": "Lid tightener",
    "AU9": "Nose wrinkler",
    "AU10": "Upper lip raiser",
    "AU12": "Lip corner puller",
    "AU15": "Lip corner depressor",
    "AU17": "Chin raiser",
    "AU20": "Lip stretcher",
    "AU23": "Lip tightener",
    "AU24": "Lip pressor",
    "AU25": "Lips part",
    "AU26": "Jaw drop",
}


class MusclePair(NamedTuple):
    name: str
    upper: Sequence[int]
    lower: Sequence[int]
    color: tuple[int, int, int] = (0, 0, 255)
    core_alpha: float = 0.60
    edge_alpha: float = 0.38
    inner_w: float = 10
    outer_w: float = 18
    samples: int = 16
    feather: int = 4
    upper_unfilled: Optional[Sequence[int]] = None
    lower_unfilled: Optional[Sequence[int]] = None
    cut_type: str = "poly"
    cut_feather_px: float = 3.0
    cut_dilate_px: float = 0.0
    cut_use_catmull: bool = True
    cut_samples_per_seg: int = 12


# Each pair traces an upper and lower contour using MediaPipe FaceMesh indices.
AU_PATCHES = {
    "1": (
        MusclePair("Left_inner_brow_raiser", (69, 108), (65, 55)),
        MusclePair("Right_inner_brow_raiser", (337, 299), (285, 295), core_alpha=0.55, outer_w=14),
    ),
    "2": (
        MusclePair("Left_outer_brow_raiser", (71, 104), (139, 53), core_alpha=0.55, outer_w=14),
        MusclePair("Right_outer_brow_raiser", (333, 300), (282, 276), core_alpha=0.55, outer_w=14),
    ),
    "4": (
        MusclePair("Left_brow_lowerer", (107, 9), (189, 168), core_alpha=0.55, outer_w=1),
        MusclePair("Right_brow_lowerer", (9, 336), (168, 413), core_alpha=0.55, outer_w=1),
    ),
    "5": (
        MusclePair("Left_upper_lid_raiser", (224, 222), (29, 28), core_alpha=0.55, outer_w=10),
        MusclePair("Right_upper_lid_raiser", (442, 444), (258, 259), core_alpha=0.55, outer_w=10),
    ),
    "6": (
        MusclePair("Left_cheek raiser", (233, 231, 230, 228, 111), (47, 100, 101, 50, 111),
                   core_alpha=0.55, outer_w=10),
        MusclePair("Right_cheek raiser", (453, 451, 450, 448, 340), (277, 329, 330, 280, 340),
                   core_alpha=0.55, outer_w=10),
    ),
    "7": (
        MusclePair(
            "Left_lid tighter", (35, 30, 28, 190, 243), (35, 228, 230, 232, 243),
            core_alpha=0.55, outer_w=10,
            upper_unfilled=(130, 160, 158, 157, 173), lower_unfilled=(7, 163, 472, 153, 154),
            cut_feather_px=2.5, cut_samples_per_seg=14,
        ),
        MusclePair(
            "Right_lid tighter", (464, 413, 258, 259, 446), (464, 452, 450, 448, 446),
            core_alpha=0.55, outer_w=10,
            upper_unfilled=(398, 384, 385, 387, 359), lower_unfilled=(381, 380, 374, 390, 249),
            cut_feather_px=2.5, cut_samples_per_seg=14,
        ),
    ),
    "9": (
        MusclePair("Left_nose_wrinkler", (100, 114, 236), (203, 220, 236), core_alpha=0.55, outer_w=10),
        MusclePair("Right_nose_wrinkler", (456, 343, 329), (456, 440, 423), core_alpha=0.55, outer_w=10),
    ),
    "10": (
        MusclePair("Left_upper_lip_raiser", (206, 203), (185, 39), core_alpha=0.55, outer_w=10),
        MusclePair("Right_upper_lip_raiser", (423, 426), (269, 409), core_alpha=0.55, outer_w=10),
    ),
    "12": (
        MusclePair("Left_Lip_corner_puller", (147, 123), (57, 40), core_alpha=0.55, outer_w=10),
        MusclePair("Right_Lip_corner_puller", (352, 376), (270, 287), core_alpha=0.55, outer_w=10),
    ),
    "15": (
        MusclePair("Left_Lip_corner_depressor", (136, 135, 57), (149, 204, 61), core_alpha=0.55, outer_w=10),
        MusclePair("Right_Lip_corner_depressor", (287, 365, 379), (375, 424, 378), core_alpha=0.55, outer_w=10),
    ),
    "17": (
        MusclePair("Left_chin_raiser", (91, 84, 83), (106, 140, 171, 208, 201), core_alpha=0.55, outer_w=10),
        MusclePair("Right_chin_raiser", (313, 314, 321), (421, 428, 396, 369, 335), core_alpha=0.55, outer_w=10),
    ),
    "20": (
        MusclePair("Left_lip_stretcher", (58, 192, 186, 61), (214, 212, 57, 61), core_alpha=0.55, outer_w=10),
        MusclePair("Right_lip_stretcher", (409, 410, 416, 288), (409, 287, 432, 434), core_alpha=0.55, outer_w=10),
    ),
    "23": (
        MusclePair(
            "Left_lip_tightener", (57, 92, 167, 393, 391, 410, 287), (57, 43, 83, 313, 406, 335, 273, 287),
            core_alpha=0.55, outer_w=10,
            upper_unfilled=(78, 41, 12, 268, 271, 304), lower_unfilled=(78, 179, 14, 316, 403, 319),
            cut_feather_px=2.5, cut_samples_per_seg=2,
        ),
    ),
    "24": (
        MusclePair(
            "Lip_pressor",
            upper=(61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291),
            lower=(61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291),
            upper_unfilled=(78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308),
            lower_unfilled=(78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308),
            core_alpha=0.55, outer_w=4, feather=2,
        ),
    ),
    "25": (
        MusclePair("Left_lips_part", (91, 17), (150, 140, 201, 200), core_alpha=0.55, outer_w=10),
        MusclePair("Right_lips_part", (17, 321), (200, 421, 369, 379), core_alpha=0.55, outer_w=10),
    ),
    "26": (
        MusclePair("Left_jaw_drop", (93, 123, 187, 207), (58, 172, 136), core_alpha=0.55, outer_w=10),
        MusclePair("Right_jaw_drop", (427, 411, 352, 323), (365, 397, 288), core_alpha=0.55, outer_w=10),
    ),
}


def _to_pts(
        face_norm_landmarks: Sequence[Sequence[float]],
        idxs: Sequence[int],
        w: int,
        h: int,
) -> numpy.ndarray:
    pts = numpy.array(
        [(face_norm_landmarks[i][0] * w, face_norm_landmarks[i][1] * h) for i in idxs], dtype=numpy.float32,
    )
    pts[:, 0] = numpy.clip(pts[:, 0], 0, w - 1)
    pts[:, 1] = numpy.clip(pts[:, 1], 0, h - 1)
    return pts


def _catmull_rom_segment(
        p0: numpy.ndarray, p1: numpy.ndarray, p2: numpy.ndarray, p3: numpy.ndarray, n: int = 12,
) -> numpy.ndarray:
    t = numpy.linspace(0.0, 1.0, n, dtype=numpy.float32)[:, None]
    t2, t3 = t * t, t * t * t
    a = -p0 + 3 * p1 - 3 * p2 + p3
    b = 2 * p0 - 5 * p1 + 4 * p2 - p3
    c = -p0 + p2
    d = 2 * p1
    return 0.5 * (a * t3 + b * t2 + c * t + d)


def _catmull_rom_closed(pts: numpy.ndarray, samples_per_seg: int = 12) -> numpy.ndarray:
    pts = numpy.asarray(pts, dtype=numpy.float32)
    n = len(pts)
    if n < 3:
        return pts
    segments = []
    for i in range(n):
        segment = _catmull_rom_segment(pts[i - 1], pts[i], pts[(i + 1) % n], pts[(i + 2) % n], samples_per_seg)
        segments.append(segment[:-1])
    return numpy.vstack(segments)


def draw_muscle_patch(
        img_bgr: numpy.ndarray,
        face_norm_landmarks: Sequence[Sequence[float]],
        upper_indices: Sequence[int],
        lower_indices: Sequence[int],
        *,
        color: tuple[int, int, int] = (0, 0, 255),
        core_alpha: float = 0.65,
        edge_alpha: float = 0.38,
        inner_width_px: int = 10,
        outer_width_px: int = 18,
        samples_per_seg: int = 14,
        feather_extra_px: int = 4,
        cut_upper_indices: Optional[Sequence[int]] = None,
        cut_lower_indices: Optional[Sequence[int]] = None,
        cut_type: str = "poly",
        cut_feather_px: float = 3.0,
        cut_dilate_px: float = 0.0,
        cut_use_catmull: bool = True,
        cut_samples_per_seg: int = 12,
        border_px: float = 0.8,
        border_color: tuple[int, int, int] = (128, 128, 128),
        border_alpha: float = 0.20,
        border_shadow_px: float = 0.1,
        border_shadow_color: tuple[int, int, int] = (0, 0, 0),
        border_scale_by_size: bool = True,
        debug_outline: bool = False,
) -> numpy.ndarray:
    """Blend one muscle region onto a copy of the frame, optionally leaving a hole."""
    if not face_norm_landmarks:
        return img_bgr
    h, w = img_bgr.shape[:2]
    upper = _to_pts(face_norm_landmarks, upper_indices, w, h)
    lower = _to_pts(face_norm_landmarks, lower_indices, w, h)[::-1]
    ring = _catmull_rom_closed(numpy.vstack((upper, lower)), samples_per_seg)

    # Limit the distance transforms and blur to the patch plus its feathered edges.
    x_min, y_min = numpy.floor(ring.min(axis=0)).astype(int)
    x_max, y_max = numpy.ceil(ring.max(axis=0)).astype(int)
    margin = int(max(6, inner_width_px + outer_width_px + feather_extra_px + 6))
    x0, y0 = max(0, x_min - margin), max(0, y_min - margin)
    x1, y1 = min(w, x_max + margin), min(h, y_max + margin)
    if x1 <= x0 or y1 <= y0:
        return img_bgr

    origin = numpy.array((x0, y0), dtype=numpy.float32)
    polygon = (ring - origin).astype(numpy.int32)
    roi = img_bgr[y0:y1, x0:x1]
    mask = numpy.zeros(roi.shape[:2], dtype=numpy.uint8)
    cv2.fillPoly(mask, [polygon], 255, lineType=cv2.LINE_AA)

    if inner_width_px > 0:
        dist_in = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
        t_in = numpy.clip(dist_in / max(1e-6, float(inner_width_px)), 0.0, 1.0)
        alpha_map = edge_alpha + (core_alpha - edge_alpha) * t_in
    else:
        alpha_map = numpy.full(mask.shape, core_alpha, dtype=numpy.float32)

    outside = mask == 0
    if outer_width_px > 0:
        dist_out = cv2.distanceTransform(255 - mask, cv2.DIST_L2, 3)
        t_out = numpy.clip(1.0 - dist_out / max(1e-6, float(outer_width_px)), 0.0, 1.0)
        alpha_map[outside] = numpy.maximum(0.0, edge_alpha * t_out[outside])
    else:
        alpha_map[outside] = 0.0

    if feather_extra_px and feather_extra_px > 0:
        k = 2 * int(3 * feather_extra_px) + 1
        alpha_map = cv2.GaussianBlur(alpha_map, (k, k), feather_extra_px)

    # Subtract the eye or mouth opening after blurring the outer contour.
    if cut_upper_indices is not None and cut_lower_indices is not None:
        upper_cut = _to_pts(face_norm_landmarks, cut_upper_indices, w, h)
        lower_cut = _to_pts(face_norm_landmarks, cut_lower_indices, w, h)[::-1]
        cut_polygon = numpy.vstack((upper_cut, lower_cut)) - origin
        cut_mask = numpy.zeros_like(mask)
        if cut_type == "poly":
            if cut_use_catmull:
                cut_polygon = _catmull_rom_closed(cut_polygon, cut_samples_per_seg)
            cv2.fillPoly(cut_mask, [cut_polygon.astype(numpy.int32)], 255, lineType=cv2.LINE_AA)
        elif len(cut_polygon) >= 5:
            (cx, cy), (diam_a, diam_b), angle = cv2.fitEllipse(cut_polygon.reshape(-1, 1, 2))
            axes = (max(1, int(diam_a / 2.0)), max(1, int(diam_b / 2.0)))
            cv2.ellipse(cut_mask, (int(cx), int(cy)), axes, angle, 0, 360, 255, -1, cv2.LINE_AA)

        if cut_dilate_px and cut_dilate_px > 0:
            k = 2 * int(cut_dilate_px) + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            cut_mask = cv2.dilate(cut_mask, kernel)
        if cut_feather_px and cut_feather_px > 0:
            k = 2 * int(3 * cut_feather_px) + 1
            soft = cv2.GaussianBlur(cut_mask.astype(numpy.float32) / 255.0, (k, k), cut_feather_px)
            alpha_map *= 1.0 - soft
        else:
            alpha_map[cut_mask > 0] = 0.0

    alpha = alpha_map[..., None]
    overlay = numpy.asarray(color, dtype=numpy.float32)
    out_roi = (overlay * alpha + roi.astype(numpy.float32) * (1.0 - alpha)).astype(numpy.uint8)
    if border_px and border_px > 0:
        diag = float(numpy.hypot(x_max - x_min, y_max - y_min))
        thickness = int(max(1, border_px, 0.006 * diag if border_scale_by_size else 0))
        stroke_layer = out_roi.copy()
        # AUCanvas accepts color and shadow options but uses a fixed gray outline.
        cv2.polylines(stroke_layer, [polygon], True, (128, 128, 128), thickness, cv2.LINE_AA)
        out_roi = cv2.addWeighted(stroke_layer, border_alpha, out_roi, 1.0 - border_alpha, 0.0)
    if debug_outline:
        cv2.polylines(out_roi, [polygon], True, (0, 255, 255), 1, cv2.LINE_AA)

    out = img_bgr.copy()
    out[y0:y1, x0:x1] = out_roi
    return out


def _finite_values(values: Any) -> dict[str, float]:
    if not isinstance(values, dict):
        return {}
    result: dict[str, float] = {}
    for key, value in values.items():
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            result[str(key)] = number
    return result


def _face_value(report: dict[str, Any], key: str, index: int, default: Any = None) -> Any:
    values = report.get(key, [])
    if isinstance(values, list) and index < len(values):
        return values[index]
    return default


def _va_sample(report: dict[str, Any], index: int) -> VATrail:
    affect = _finite_values(_face_value(report, "face_dimensional_affect", index))
    if "valence" not in affect or "arousal" not in affect:
        return ()
    return ((affect["valence"], affect["arousal"]),)


class VAHistory:
    """Keep a bounded trail per face, in the current frame's detection order."""

    def __init__(self, fps: float, seconds: float = DEFAULT_TRAIL_SECONDS):
        self._limit = max(1, round(fps * seconds))
        self._boxes = numpy.empty((0, 4))
        self._trails: list[VATrail] = []

    def _matches(self, boxes: numpy.ndarray) -> dict[int, int]:
        if not len(boxes) or not len(self._boxes):
            return {}
        # Match only unambiguous, one-to-one overlaps. A detection index can
        # change from frame to frame as RetinaFace reorders its results.
        previous = self._boxes
        start = numpy.maximum(boxes[:, None, :2], previous[:, :2])
        end = numpy.minimum(boxes[:, None, 2:], previous[:, 2:])
        intersection = numpy.maximum(end - start, 0).prod(axis=2)
        area = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
        old_area = (previous[:, 2:] - previous[:, :2]).prod(axis=1)
        union = area[:, None] + old_area - intersection
        overlaps = (union > 0) & (intersection >= 0.35 * union)
        unique = overlaps & (overlaps.sum(axis=1, keepdims=True) == 1) & (overlaps.sum(axis=0) == 1)
        return dict(zip(*numpy.nonzero(unique), strict=True))

    def update(self, report: dict[str, Any]) -> list[VATrail]:
        detections = report.get("face_detection", [])
        boxes = numpy.asarray([d["xyxy"] for d in detections], dtype=float).reshape(-1, 4)
        matches = self._matches(boxes)
        trails = []
        for index in range(len(boxes)):
            sample = _va_sample(report, index)
            previous = self._trails[matches[index]] if index in matches else ()
            trails.append((previous + sample)[-self._limit:] if sample else ())
        self._boxes, self._trails = boxes, trails
        return trails


def _mesh_points(mesh: Any) -> list[list[float]]:
    if not isinstance(mesh, dict):
        return []
    raw = mesh.get("normalized_3d_landmarks", [])
    try:
        values = numpy.asarray(raw, dtype=numpy.float32)
    except (TypeError, ValueError):
        return []
    if values.shape != (478 * 3,) or not numpy.isfinite(values).all():
        return []
    return values.reshape(-1, 3).tolist()


def _draw_active_au_regions(
        frame: numpy.ndarray,
        action_units: dict[str, float],
        landmarks: list[list[float]],
) -> numpy.ndarray:
    output = frame
    # AUCanvas uses fixed pixel widths. Reduce the blur on small faces so it
    # doesn't spill across the eyelids and lips in group shots.
    face_width = abs(landmarks[454][0] - landmarks[234][0]) * frame.shape[1]
    edge_scale = min(1.0, face_width / 480.0)
    for au_name, score in action_units.items():
        if score < AU_THRESHOLD:
            continue
        au_code = au_name.upper().removeprefix("AU")
        for pair in AU_PATCHES.get(au_code, ()):
            output = draw_muscle_patch(
                output,
                landmarks,
                upper_indices=pair.upper,
                lower_indices=pair.lower,
                color=pair.color,
                core_alpha=pair.core_alpha,
                edge_alpha=pair.edge_alpha,
                inner_width_px=round(pair.inner_w * edge_scale),
                outer_width_px=round(pair.outer_w * edge_scale),
                samples_per_seg=pair.samples,
                feather_extra_px=round(pair.feather * edge_scale),
                cut_upper_indices=pair.upper_unfilled,
                cut_lower_indices=pair.lower_unfilled,
                cut_type=pair.cut_type,
                cut_feather_px=pair.cut_feather_px * edge_scale,
                cut_dilate_px=pair.cut_dilate_px,
                cut_use_catmull=pair.cut_use_catmull,
                cut_samples_per_seg=pair.cut_samples_per_seg,
            )
    return output


def _put_text(
        image: numpy.ndarray,
        text: str,
        x: int,
        y: int,
        color: tuple[int, int, int],
        scale: float,
        *,
        max_width: Optional[int] = None,
        thickness: Optional[int] = None,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    if thickness is None:
        thickness = max(1, round(scale * 2))
    if max_width is not None:
        text_width = cv2.getTextSize(text, font, scale, thickness)[0][0]
        if text_width > max_width:
            scale *= max_width / max(1, text_width)
    cv2.putText(image, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


def _draw_bar(
        image: numpy.ndarray,
        x: int,
        y: int,
        width: int,
        height: int,
        value: float,
        color: tuple[int, int, int],
        threshold: Optional[float] = None,
) -> None:
    value = float(numpy.clip(value, 0.0, 1.0))
    cv2.rectangle(image, (x, y), (x + width, y + height), (57, 57, 57), -1)
    fill = int(round(width * value))
    if fill:
        fill_color = color if threshold is None or value >= threshold else (105, 135, 115)
        cv2.rectangle(image, (x, y), (x + fill, y + height), fill_color, -1)
    if threshold is not None:
        tick = x + int(round(width * threshold))
        cv2.line(image, (tick, y - 2), (tick, y + height + 2), (210, 210, 210), max(1, height // 6), cv2.LINE_AA)


def _valence_color(value: float) -> tuple[int, int, int]:
    value = float(numpy.clip(value, -1.0, 1.0))
    endpoint = VA_NEGATIVE if value < 0 else VA_POSITIVE
    return tuple(
        int(round(start + abs(value) * (end - start)))
        for start, end in zip(VA_NEUTRAL, endpoint, strict=True)
    )


def _draw_va_plot(
        panel: numpy.ndarray,
        x: int,
        y: int,
        width: int,
        height: int,
        trail: VATrail,
        scale: float,
) -> None:
    cv2.rectangle(panel, (x, y), (x + width, y + height), (39, 39, 39), -1)
    tick_scale = 0.41 * scale
    tick_color = (189, 189, 189)
    for i, label in enumerate(("-1", "-0.5", "0", "+0.5", "+1")):
        px = x + round(i * width / 4)
        py = y + height - round(i * height / 4)
        color = (112, 112, 112) if i == 2 else (63, 63, 63)
        thickness = max(1, round(scale if i == 2 else scale * 0.5))
        cv2.line(panel, (px, y), (px, y + height), color, thickness, cv2.LINE_AA)
        cv2.line(panel, (x, py), (x + width, py), color, thickness, cv2.LINE_AA)
        horizontal = f"V {label}" if i in (0, 4) else label
        vertical = f"A {label}" if i in (0, 4) else label
        tw = cv2.getTextSize(horizontal, cv2.FONT_HERSHEY_SIMPLEX, tick_scale, thickness)[0][0]
        _put_text(panel, horizontal, px - tw // 2, y + height + round(18 * scale), tick_color, tick_scale)
        _put_text(panel, vertical, x - round(38 * scale), py + round(4 * scale), tick_color, tick_scale)

    if not trail:
        return

    # Store VA in model coordinates so a change of panel size also rescales the history.
    va = numpy.clip(numpy.asarray(trail), -1.0, 1.0)
    pixels = numpy.rint((va * (1, -1) + 1) * (width / 2, height / 2) + (x, y)).astype(int).tolist()
    for step, (start, end) in enumerate(zip(pixels[:-1], pixels[1:], strict=True), start=1):
        recency = step / (len(pixels) - 1)
        color = (round(94 + 160 * recency), round(85 + 143 * recency), round(50 + 45 * recency))
        cv2.line(panel, start, end, color, max(1, round(2 * scale)), cv2.LINE_AA)

    center = pixels[-1]
    cv2.circle(panel, center, round(8 * scale), (20, 20, 20), -1, cv2.LINE_AA)
    cv2.circle(panel, center, round(7 * scale), (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(panel, center, round(5 * scale), _valence_color(trail[-1][0]), -1, cv2.LINE_AA)


def _draw_face_panel(
        panel: numpy.ndarray,
        report: dict[str, Any],
        face_index: int,
        frame_index: int,
        total_frames: int,
        trail: VATrail,
) -> None:
    height, panel_width = panel.shape[:2]
    scale = min(height / 720.0, panel_width / 300.0)
    pad = max(8, round(16 * scale))
    text_scale = max(0.32, 0.58 * scale)
    text_thickness = max(1, round(scale))
    content_width = panel_width - 2 * pad
    x = pad
    y = round(27 * scale)

    title = f"SEETAPSYCH  /  Face {face_index + 1}" if report.get("face_detection") else "SEETAPSYCH"
    color = FACE_COLORS[face_index % len(FACE_COLORS)]
    total_text = f"Frame {frame_index + 1}" + (f" / {total_frames}" if total_frames else "")
    frame_width = round(119 * scale)
    _put_text(panel, title, x, y, color, text_scale * 1.1, max_width=content_width - frame_width - pad)
    _put_text(panel, total_text, panel_width - pad - frame_width, y, (195, 195, 195), text_scale * 0.8,
              max_width=frame_width)
    y = round(38 * scale)
    cv2.line(panel, (x, y), (panel_width - pad, y), (82, 82, 82), max(1, round(scale)), cv2.LINE_AA)
    y = round(58 * scale)
    if not report.get("face_detection"):
        _put_text(panel, "No face detected", x, y, (165, 165, 165), text_scale)
        return

    expressions = _finite_values(_face_value(report, "face_expression", face_index, {}))
    best_expression = max(expressions, key=expressions.get) if expressions else None
    _put_text(panel, "Expression", x, y, (220, 220, 220), text_scale, thickness=text_thickness)
    column_width = (content_width - pad) // 2
    label_width = min(round(85 * scale), round(column_width * 0.46))
    value_width = round(42 * scale)
    bar_width = column_width - label_width - value_width - round(5 * scale)
    for index, name in enumerate(EXPRESSION_NAMES):
        column, row = divmod(index, 4)
        left = x + column * (column_width + pad)
        y = round((78 + 19 * row) * scale)
        value = float(numpy.clip(expressions.get(name, 0.0), 0.0, 1.0))
        color = EXPRESSION_COLOR if name == best_expression else (185, 185, 185)
        _put_text(panel, name.capitalize(), left, y, color, text_scale * 0.88, max_width=label_width - round(4 * scale))
        _draw_bar(panel, left + label_width, y - round(8 * scale), bar_width, round(6 * scale), value, color)
        value_x = left + column_width - value_width
        _put_text(panel, f"{value:.0%}" if name in expressions else "--", value_x, y, color, text_scale * 0.8,
                  max_width=value_width)

    # Reserve space for the configured AUs even when some scores are missing.
    scores = _finite_values(_face_value(report, "face_action_units", face_index, {}))
    action_units = {name: scores[name] for name in AU_LABELS if name in scores}
    columns = 2 if panel_width >= 480 * scale else 1
    rows = math.ceil(len(AU_LABELS) / columns)
    row_height = 19 if columns == 2 else 17
    au_top = height - round((39 + (rows - 1) * row_height) * scale)

    y = round(162 * scale)
    readout_width = round(70 * scale)
    readout_x = panel_width - pad - 2 * readout_width
    _put_text(panel, "Valence / Arousal", x, y, (220, 220, 220), text_scale,
              max_width=readout_x - x - round(8 * scale), thickness=text_thickness)
    valence, arousal = trail[-1] if trail else (0.0, 0.0)
    _put_text(panel, f"V {valence:+.2f}" if trail else "V --", readout_x, y, _valence_color(valence),
              text_scale * 0.9, max_width=readout_width - round(6 * scale))
    _put_text(panel, f"A {arousal:+.2f}" if trail else "A --", readout_x + readout_width, y, AU_COLOR,
              text_scale * 0.9, max_width=readout_width)
    plot_y = round(181 * scale)
    plot_width = content_width - round(48 * scale)
    plot_height = au_top - round(40 * scale) - plot_y
    _draw_va_plot(panel, x + round(38 * scale), plot_y, plot_width, plot_height, trail, scale)

    _put_text(panel, "Action Units", x, au_top, (220, 220, 220), text_scale, thickness=text_thickness)
    if columns == 1:
        column_width = content_width
    au_label_width = round(column_width * 0.54)
    au_bar_width = column_width - au_label_width - value_width - round(5 * scale)
    for index, (au_name, value) in enumerate(action_units.items()):
        column, row = divmod(index, rows)
        left = x + column * (column_width + pad)
        y = au_top + round((21 + row * row_height) * scale)
        label = f"{au_name} {AU_LABELS[au_name]}"
        color = AU_COLOR if value >= AU_THRESHOLD else (190, 190, 190)
        _put_text(panel, label, left, y, color, text_scale * 0.82, max_width=au_label_width - round(5 * scale))
        _draw_bar(panel, left + au_label_width, y - round(8 * scale), au_bar_width, round(6 * scale), value,
                  AU_COLOR, AU_THRESHOLD)
        _put_text(panel, f"{value:.2f}", left + column_width - value_width, y, color, text_scale * 0.78)

    if not action_units:
        _put_text(panel, "--", x, au_top + round(21 * scale), (165, 165, 165), text_scale * 0.85)


def draw_info_panel(
        frame_height: int,
        report: dict[str, Any],
        frame_index: int,
        total_frames: int,
        *,
        width: int = 520,
        va_trails: Sequence[VATrail] = (),
) -> numpy.ndarray:
    # VideoWriter needs the same dimensions even as people enter or leave.
    panel_width = max(300, round(width * min(2.0, frame_height / 720.0)))
    panel_width += panel_width % 2
    panel = numpy.full((frame_height, panel_width, 3), PANEL_BACKGROUND, dtype=numpy.uint8)
    count = max(1, len(report.get("face_detection", [])))
    # Aim for a 0.55 width/height ratio per face to keep the VA axes readable.
    columns = min(count, max(1, round(math.sqrt(count * panel_width / (0.55 * frame_height)))))
    rows = math.ceil(count / columns)
    cell_w, cell_h = panel_width // columns, frame_height // rows
    # Draw small panels at a legible working resolution without stretching the text.
    zoom = max(1.0, 432 / cell_h, 300 / cell_w)
    for index in range(count):
        row, col = divmod(index, columns)
        x, y = col * cell_w, row * cell_h
        cell = panel[y:y + cell_h, x:x + cell_w]
        trail = va_trails[index] if index < len(va_trails) else _va_sample(report, index)
        if zoom == 1.0:
            _draw_face_panel(cell, report, index, frame_index, total_frames, trail)
        else:
            large = numpy.full((round(cell_h * zoom), round(cell_w * zoom), 3), PANEL_BACKGROUND, dtype=numpy.uint8)
            _draw_face_panel(large, report, index, frame_index, total_frames, trail)
            cv2.resize(large, (cell_w, cell_h), dst=cell, interpolation=cv2.INTER_AREA)
    return panel


def draw_video_frame(
        frame: numpy.ndarray,
        report: dict[str, Any],
        frame_index: int,
        total_frames: int,
        *,
        panel_width: int = 520,
        show_panel: bool = True,
        va_trails: Sequence[VATrail] = (),
) -> numpy.ndarray:
    output = frame.copy()
    detections = report.get("face_detection", [])
    for index, detection in enumerate(detections):
        if not isinstance(detection, dict) or "xyxy" not in detection:
            continue
        # RetinaFace, FaceMesh, and EmoNet preserve the shared detection order.
        action_units = _finite_values(_face_value(report, "face_action_units", index, {}))
        expression = _finite_values(_face_value(report, "face_expression", index, {}))
        mesh = _face_value(report, "face_mesh", index, {})
        landmarks = _mesh_points(mesh)
        if landmarks and action_units:
            output = _draw_active_au_regions(output, action_units, landmarks)

        x1, y1, x2, y2 = (int(round(float(value))) for value in detection["xyxy"])
        x1 = max(0, min(output.shape[1] - 1, x1))
        x2 = max(0, min(output.shape[1] - 1, x2))
        y1 = max(0, min(output.shape[0] - 1, y1))
        y2 = max(0, min(output.shape[0] - 1, y2))
        color = FACE_COLORS[index % len(FACE_COLORS)]
        scale = max(0.65, min(frame.shape[0] / 720.0, (x2 - x1) / 140.0))
        thickness = max(1, round(scale))
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2 * thickness, cv2.LINE_AA)
        label = f"Face {index + 1}"
        if expression:
            label += f": {max(expression, key=expression.get).capitalize()}"
        label_width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55 * scale, thickness)[0][0]
        label_x = max(0, min(x1, output.shape[1] - label_width - thickness))
        label_y = max(round(19 * scale), y1 - round(7 * scale))
        _put_text(output, label, label_x, label_y, (20, 20, 20), 0.55 * scale, thickness=3 * thickness)
        _put_text(output, label, label_x, label_y, color, 0.55 * scale, thickness=thickness)

    if not show_panel:
        return output
    panel = draw_info_panel(frame.shape[0], report, frame_index, total_frames, width=panel_width, va_trails=va_trails)
    return numpy.concatenate((output, panel), axis=1)


def build_runner() -> Runner:
    import seetapsych_face_hub

    emo_modules = Path(__file__).resolve().parents[1] / "seetapsych_emo" / "modules"
    face_hub_modules = Path(seetapsych_face_hub.__file__).resolve().parent / "modules"
    factory = Factory(disable_default=True)
    factory.load_file_modules(
        [
            str(emo_modules / "emonet.yml"),
            str(face_hub_modules / "insightface" / "retinaface.yml"),
            str(face_hub_modules / "mediapipe.yml"),
        ]
    )
    pipeline = Pipeline(
        factory,
        packages=[RETINAFACE_PACKAGE_UID, FACE_MESH_PACKAGE_UID, EMOTION_PACKAGE_UID],
        attributes=[],
    )
    pipeline.solve()
    pipeline.install_requirements()
    pipeline.cache_models()
    return Runner(pipeline)


def _default_output_path(video_path: Path) -> Path:
    return video_path.with_name(f"{video_path.stem}_seetapsych.mp4")


def _infer_frame(runner: Runner, frame: numpy.ndarray) -> dict[str, Any]:
    report = runner.run(data={"default": frame})
    if report.get("face_detection"):
        return report

    # Extreme close-ups can exceed RetinaFace's detection scale. Retry the same
    # frame at half size, centered on a black canvas, using the same pipeline.
    height, width = frame.shape[:2]
    transform = numpy.array([[0.5, 0, width / 4], [0, 0.5, height / 4]])
    padded = cv2.warpAffine(frame, transform, (width, height))
    report = runner.run(data={"default": padded})

    # RetinaFace uses pixels, whereas FaceMesh returns full-frame normalized XYZ.
    for key, field in (("face_detection", "xyxy"), ("face_landmarks", "landmarks")):
        for item in report.get(key, []):
            xy = numpy.asarray(item[field], dtype=float).reshape(-1, 2)
            item[field] = ((xy - transform[:, 2]) * 2).ravel().tolist()
    for mesh in report.get("face_mesh", []):
        points = _mesh_points(mesh)
        if points:
            xyz = numpy.asarray(points)
            xyz[:, :2] = (xyz[:, :2] - 0.25) * 2
            mesh["normalized_3d_landmarks"] = xyz.ravel().tolist()
    return report


def process_video(
        video_path: Path,
        output_path: Optional[Path],
        *,
        display: bool = True,
        start_seconds: float = 0.0,
        panel_width: int = 520,
        trail_seconds: float = DEFAULT_TRAIL_SECONDS,
) -> int:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(fps) or fps <= 0:
        fps = 25.0
    history = VAHistory(fps, trail_seconds)
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    start_frame = max(0, int(round(start_seconds * fps)))
    if total_frames > 0:
        start_frame = min(start_frame, total_frames - 1)
    capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    runner: Optional[Runner] = None
    writer: Optional[cv2.VideoWriter] = None
    window_name = "SeetaPsych Emotion Video"
    paused = False
    processed = 0
    try:
        runner = build_runner()
        if display:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

        while True:
            if not paused:
                ok, frame = capture.read()
                if not ok:
                    break
                report = _infer_frame(runner, frame)
                source_frame_index = start_frame + processed
                rendered = draw_video_frame(
                    frame, report, source_frame_index, total_frames,
                    panel_width=panel_width, va_trails=history.update(report),
                )
                if output_path is not None:
                    if writer is None:
                        output_path.parent.mkdir(parents=True, exist_ok=True)
                        suffix = output_path.suffix.lower()
                        codec = "MJPG" if suffix == ".avi" else "mp4v"
                        writer = cv2.VideoWriter(
                            str(output_path),
                            cv2.VideoWriter_fourcc(*codec),
                            fps,
                            (rendered.shape[1], rendered.shape[0]),
                        )
                        if not writer.isOpened():
                            raise RuntimeError(f"Could not create output video: {output_path}")
                    writer.write(rendered)
                processed += 1
                if display:
                    cv2.imshow(window_name, rendered)

            if not display:
                continue
            key = cv2.waitKey(30 if paused else 1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key == ord(" "):
                paused = not paused

    finally:
        if writer is not None:
            writer.release()
        capture.release()
        if runner is not None:
            runner.dispose()
        if display:
            cv2.destroyAllWindows()

    return processed


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SeetaPsych emotion, AU, and VA inference on an offline video.")
    parser.add_argument("--video", required=True, type=Path, help="Input video path")
    parser.add_argument("--output", type=Path, help="Annotated output path (default: <video>_seetapsych.mp4)")
    parser.add_argument("--headless", action="store_true", help="Process without opening an OpenCV window")
    parser.add_argument("--start", type=float, default=0.0, help="Start time in seconds")
    parser.add_argument("--panel-width", type=int, default=520, help="Base width of the information panel")
    parser.add_argument("--trail-seconds", type=float, default=DEFAULT_TRAIL_SECONDS,
                        help="VA trail duration in seconds (default: %(default)s; 0 shows the current point only)")
    args = parser.parse_args()

    video_path = args.video.expanduser().resolve()
    if not video_path.is_file():
        parser.error(f"Input video does not exist: {video_path}")
    if args.start < 0:
        parser.error("--start must be non-negative")
    if args.panel_width < 300:
        parser.error("--panel-width must be at least 300")
    if not math.isfinite(args.trail_seconds) or args.trail_seconds < 0:
        parser.error("--trail-seconds must be finite and non-negative")

    output_path = (args.output.expanduser().resolve() if args.output else _default_output_path(video_path))
    if output_path == video_path:
        parser.error("Output path must differ from input video path")
    print(f"Saving annotated video to: {output_path}")
    count = process_video(
        video_path,
        output_path,
        display=not args.headless,
        start_seconds=args.start,
        panel_width=args.panel_width,
        trail_seconds=args.trail_seconds,
    )
    print(f"Processed {count} frame(s).")


if __name__ == "__main__":
    main()
