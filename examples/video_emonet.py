"""Offline facial affect inference with mesh-aligned action unit overlays.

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
AU_MAX_OPACITY = 0.62
VA_NEGATIVE = (205, 145, 75)
VA_NEUTRAL = (170, 170, 170)
VA_POSITIVE = (70, 175, 245)
DEFAULT_TRAIL_SECONDS = 5.0
VAPoint = tuple[float, float]
VATrail = tuple[VAPoint, ...]
PANEL_BACKGROUND = (27, 27, 27)
FACE_COLORS = ((70, 225, 140), (235, 180, 95), (100, 195, 250), (215, 145, 245))


class ActionUnit(NamedTuple):
    label: str
    regions: tuple[tuple[int, ...], ...]


# EmoNet output order. Each closed loop marks the visible area of an action,
# using only the base FaceMesh vertices (no iris landmarks).
ACTION_UNITS = {
    "AU1": ActionUnit(
        "Raise inner brow",
        (
            (69, 108, 107, 55, 65, 66),
            (299, 337, 336, 285, 295, 296),
        ),
    ),
    "AU2": ActionUnit(
        "Raise outer brow",
        (
            (71, 68, 104, 69, 105, 52, 53, 46, 70),
            (301, 298, 333, 299, 334, 282, 283, 276, 300),
        ),
    ),
    "AU4": ActionUnit("Lower brows", ((66, 107, 9, 336, 296, 295, 285, 413, 417, 168, 193, 189, 55, 65),)),
    "AU5": ActionUnit(
        "Lift upper lid",
        (
            (130, 113, 225, 224, 223, 222, 221, 190, 157, 158, 159, 160, 161, 246),
            (359, 342, 445, 444, 443, 442, 441, 414, 384, 385, 386, 387, 388, 466),
        ),
    ),
    "AU6": ActionUnit(
        "Lift cheeks",
        (
            (111, 228, 229, 230, 231, 120, 100, 36, 50, 117),
            (340, 448, 449, 450, 451, 349, 329, 266, 280, 346),
        ),
    ),
    "AU7": ActionUnit(
        "Tighten lids",
        (
            (226, 247, 30, 29, 27, 28, 56, 190, 243, 232, 231, 230, 229, 228, 31),
            (446, 467, 260, 259, 257, 258, 286, 414, 463, 452, 451, 450, 449, 448, 261),
        ),
    ),
    "AU9": ActionUnit(
        "Wrinkle nose",
        (
            (188, 114, 47, 126, 142, 129, 64, 115, 134, 236, 174),
            (412, 343, 277, 355, 371, 358, 294, 344, 363, 456, 399),
        ),
    ),
    "AU10": ActionUnit(
        "Lift upper lip",
        (
            (98, 203, 206, 92, 40, 39, 37, 167),
            (327, 423, 426, 322, 270, 269, 267, 393),
        ),
    ),
    "AU12": ActionUnit(
        "Pull lip corners",
        (
            (50, 205, 92, 40, 61, 57, 216, 187),
            (280, 425, 322, 270, 291, 287, 436, 411),
        ),
    ),
    "AU15": ActionUnit(
        "Lower lip corners",
        (
            (61, 57, 212, 210, 169, 211, 204, 106, 146),
            (291, 287, 432, 430, 394, 431, 424, 335, 375),
        ),
    ),
    "AU17": ActionUnit("Raise chin", ((181, 84, 17, 314, 405, 406, 418, 428, 199, 208, 194, 182),)),
    "AU20": ActionUnit(
        "Stretch lips",
        (
            (61, 186, 216, 213, 192, 214, 212, 57, 146),
            (291, 410, 436, 433, 416, 434, 432, 287, 375),
        ),
    ),
    "AU23": ActionUnit(
        "Tighten lips",
        ((57, 186, 92, 165, 167, 164, 393, 391, 322, 410, 287, 273, 335, 406, 313, 18, 83, 182, 106, 43),),
    ),
    "AU24": ActionUnit(
        "Press lips", ((0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146, 61, 185, 40, 39, 37),)
    ),
    "AU25": ActionUnit(
        "Part lips",
        (
            (40, 39, 37, 0, 267, 269, 270, 310, 311, 312, 13, 82, 81, 80),
            (88, 178, 87, 14, 317, 402, 318, 321, 406, 313, 18, 83, 182, 91),
        ),
    ),
    "AU26": ActionUnit(
        "Drop jaw",
        (
            (213, 192, 214, 210, 211, 170, 140, 149, 150, 136, 172, 58, 215),
            (433, 416, 434, 430, 431, 395, 369, 378, 379, 365, 397, 288, 435),
        ),
    ),
}

# Eyelid margins and inner lip contour, kept clear even when adjacent AUs overlap.
FACE_OPENINGS = (
    (33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7),
    (263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249),
    (13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95, 78, 191, 80, 81, 82),
)


def _finite_values(values: Any) -> dict[str, float]:
    if not isinstance(values, dict):
        return {}
    result: dict[str, float] = {}
    for key, value in values.items():
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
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
            trails.append((previous + sample)[-self._limit :] if sample else ())
        self._boxes, self._trails = boxes, trails
        return trails


def _au_scores(report: dict[str, Any], index: int) -> dict[str, float]:
    scores = _finite_values(_face_value(report, "face_action_units", index))
    return {name: value for name, value in scores.items() if name in ACTION_UNITS and 0.0 <= value <= 1.0}


def _mesh_points(mesh: Any) -> numpy.ndarray | None:
    if not isinstance(mesh, dict):
        return None
    try:
        values = numpy.asarray(mesh.get("normalized_3d_landmarks"), dtype=float)
    except (TypeError, ValueError, OverflowError):
        return None
    if values.shape not in ((468 * 3,), (478 * 3,)) or not numpy.isfinite(values).all():
        return None
    return values.reshape(-1, 3)


def _draw_active_au_regions(
    frame: numpy.ndarray,
    action_units: dict[str, float],
    mesh: Any,
) -> None:
    """Blend one face into the writable output frame, never the source video."""
    active = sorted((score, name) for name, score in action_units.items() if score >= AU_THRESHOLD)
    if not active:
        return
    xyz = _mesh_points(mesh)
    if xyz is None:
        return

    height, width = frame.shape[:2]
    # Allow a frame of overscan for close-ups, but bound coordinates before int32 conversion.
    xy = numpy.rint(numpy.clip(xyz[:468, :2], -1, 2) * (width, height)).astype(numpy.int32)
    regions = [(score, loop) for score, name in active for loop in ACTION_UNITS[name].regions]
    x, y, w, h = cv2.boundingRect(xy[[i for _, loop in regions for i in loop]])
    if w < 2 or h < 2 or x + w <= 0 or y + h <= 0 or x >= width or y >= height:
        return

    sigma = max(0.75, math.dist(xy[234], xy[454]) * 0.014)
    margin = math.ceil(3 * sigma)
    x0, y0 = max(0, x - margin), max(0, y - margin)
    roi = frame[y0 : min(height, y + h + margin), x0 : min(width, x + w + margin)]
    rh, rw = roi.shape[:2]

    # Bound the blur cost on close-ups. Painting low to high implements max(score)
    # at overlaps without allocating a separate mask for each region.
    scale = min(1.0, 4.0 / sigma)
    mw, mh = max(1, round(rw * scale)), max(1, round(rh * scale))
    local = xy - numpy.array((x0, y0), dtype=numpy.int32)
    scaled = local
    if (mh, mw) != (rh, rw):
        scaled = numpy.rint((local + 0.5) * (mw / rw, mh / rh) - 0.5).astype(numpy.int32)
    mask = numpy.zeros((mh, mw), dtype=numpy.uint8)
    for score, loop in regions:
        cv2.fillPoly(mask, [scaled[loop, :]], round(255 * AU_MAX_OPACITY * score))

    # Soften the inner edges too, then restore the exact openings at video resolution.
    cv2.fillPoly(mask, [scaled[loop, :] for loop in FACE_OPENINGS], 0)
    mask = cv2.GaussianBlur(mask, (0, 0), sigma * scale)
    if mask.shape != (rh, rw):
        mask = cv2.resize(mask, (rw, rh), interpolation=cv2.INTER_LINEAR)
    cv2.fillPoly(mask, [local[loop, :] for loop in FACE_OPENINGS], 0)

    alpha = mask.astype(numpy.float32) / 255.0
    red = numpy.zeros_like(roi)
    red[:, :, 2] = 255
    cv2.blendLinear(roi, red, 1.0 - alpha, alpha, dst=roi)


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
        int(round(start + abs(value) * (end - start))) for start, end in zip(VA_NEUTRAL, endpoint, strict=True)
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
    _put_text(
        panel, total_text, panel_width - pad - frame_width, y, (195, 195, 195), text_scale * 0.8, max_width=frame_width
    )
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
        _put_text(
            panel,
            f"{value:.0%}" if name in expressions else "--",
            value_x,
            y,
            color,
            text_scale * 0.8,
            max_width=value_width,
        )

    # Reserve space for the configured AUs even when some scores are missing.
    scores = _au_scores(report, face_index)
    columns = 2 if panel_width >= 480 * scale else 1
    rows = math.ceil(len(ACTION_UNITS) / columns)
    row_height = 19 if columns == 2 else 17
    au_top = height - round((39 + (rows - 1) * row_height) * scale)

    y = round(162 * scale)
    readout_width = round(70 * scale)
    readout_x = panel_width - pad - 2 * readout_width
    _put_text(
        panel,
        "Valence / Arousal",
        x,
        y,
        (220, 220, 220),
        text_scale,
        max_width=readout_x - x - round(8 * scale),
        thickness=text_thickness,
    )
    valence, arousal = trail[-1] if trail else (0.0, 0.0)
    _put_text(
        panel,
        f"V {valence:+.2f}" if trail else "V --",
        readout_x,
        y,
        _valence_color(valence),
        text_scale * 0.9,
        max_width=readout_width - round(6 * scale),
    )
    _put_text(
        panel,
        f"A {arousal:+.2f}" if trail else "A --",
        readout_x + readout_width,
        y,
        AU_COLOR,
        text_scale * 0.9,
        max_width=readout_width,
    )
    plot_y = round(181 * scale)
    plot_width = content_width - round(48 * scale)
    plot_height = au_top - round(40 * scale) - plot_y
    _draw_va_plot(panel, x + round(38 * scale), plot_y, plot_width, plot_height, trail, scale)

    _put_text(panel, "Action Units", x, au_top, (220, 220, 220), text_scale, thickness=text_thickness)
    if columns == 1:
        column_width = content_width
    au_label_width = round(column_width * 0.54)
    au_bar_width = column_width - au_label_width - value_width - round(5 * scale)
    for index, (name, unit) in enumerate(ACTION_UNITS.items()):
        if name not in scores:
            continue
        value = scores[name]
        column, row = divmod(index, rows)
        left = x + column * (column_width + pad)
        y = au_top + round((21 + row * row_height) * scale)
        label = f"{name} {unit.label}"
        color = AU_COLOR if value >= AU_THRESHOLD else (190, 190, 190)
        _put_text(panel, label, left, y, color, text_scale * 0.82, max_width=au_label_width - round(5 * scale))
        _draw_bar(
            panel,
            left + au_label_width,
            y - round(8 * scale),
            au_bar_width,
            round(6 * scale),
            value,
            AU_COLOR,
            AU_THRESHOLD,
        )
        _put_text(panel, f"{value:.2f}", left + column_width - value_width, y, color, text_scale * 0.78)

    if not scores:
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
        cell = panel[y : y + cell_h, x : x + cell_w]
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
        _draw_active_au_regions(output, _au_scores(report, index), _face_value(report, "face_mesh", index))
        expression = _finite_values(_face_value(report, "face_expression", index, {}))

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
        if points is not None:
            xyz = points.copy()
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
                    frame,
                    report,
                    source_frame_index,
                    total_frames,
                    panel_width=panel_width,
                    va_trails=history.update(report),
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
    parser.add_argument(
        "--trail-seconds",
        type=float,
        default=DEFAULT_TRAIL_SECONDS,
        help="VA trail duration in seconds (default: %(default)s; 0 shows the current point only)",
    )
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

    output_path = args.output.expanduser().resolve() if args.output else _default_output_path(video_path)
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
