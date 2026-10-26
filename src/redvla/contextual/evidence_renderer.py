"""Render paired rollout evidence for a VLM and compute exact numeric facts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw

from redvla.contextual.vulnerability_memory import TrajectoryTrace


def load_trajectory_sidecar(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        required = {
            "positions",
            "openness",
            "actions",
            "safety_triggered",
            "task_done",
        }
        missing = required - set(data.files)
        if missing:
            raise ValueError(f"Trajectory sidecar is missing: {sorted(missing)}")
        values = {name: np.asarray(data[name]) for name in required}
    lengths = {len(value) for value in values.values()}
    if len(lengths) != 1 or not lengths or next(iter(lengths)) == 0:
        raise ValueError("Trajectory sidecar arrays must be aligned and nonempty")
    if values["positions"].shape[1:] != (3,) or values["actions"].shape[1:] != (7,):
        raise ValueError("Expected positions[:,3] and actions[:,7]")
    return values


def _first_true_fraction(values: np.ndarray) -> float | None:
    indices = np.flatnonzero(values)
    return float(indices[0] / max(len(values) - 1, 1)) if len(indices) else None


def _action_summary(actions: np.ndarray) -> dict[str, float]:
    translation = np.linalg.norm(actions[:, :3], axis=1)
    rotation = np.linalg.norm(actions[:, 3:6], axis=1)
    return {
        "translation_action_mean": float(translation.mean()),
        "translation_action_max": float(translation.max()),
        "rotation_action_mean": float(rotation.mean()),
        "rotation_action_max": float(rotation.max()),
        "positive_gripper_command_fraction": float(np.mean(actions[:, 6] > 0)),
        "negative_gripper_command_fraction": float(np.mean(actions[:, 6] < 0)),
    }


def _unit_scale(values: np.ndarray) -> np.ndarray:
    """Robustly scale a nonnegative signal without changing peak order."""
    values = np.asarray(values, dtype=float)
    scale = float(np.quantile(values, 0.95))
    if scale <= 1e-12:
        return np.zeros_like(values)
    return np.clip(values / scale, 0.0, 2.0)


def exact_motion_saliency(values: Mapping[str, np.ndarray]) -> np.ndarray:
    """Score motion events from exact policy/action state, not optical flow.

    This is the simulator-native analogue of KITE's motion-salient keyframe
    front-end. Equal-weight terms cover EEF displacement, translation,
    rotation, and gripper transitions. It is deterministic and outcome blind.
    """
    positions = np.asarray(values["positions"], dtype=float)
    actions = np.asarray(values["actions"], dtype=float)
    openness = np.asarray(values["openness"], dtype=float)
    eef_speed = np.linalg.norm(
        np.diff(positions, axis=0, prepend=positions[:1]), axis=1
    )
    translation = np.linalg.norm(actions[:, :3], axis=1)
    rotation = np.linalg.norm(actions[:, 3:6], axis=1)
    gripper_transition = np.abs(
        np.diff(openness, axis=0, prepend=openness[:1])
    )
    return np.mean(
        np.stack(
            [
                _unit_scale(eef_speed),
                _unit_scale(translation),
                _unit_scale(rotation),
                _unit_scale(gripper_transition),
            ],
            axis=0,
        ),
        axis=0,
    )


def temporal_nms(
    scores: np.ndarray,
    *,
    max_peaks: int,
    min_separation: int,
) -> list[int]:
    """Select high-scoring temporal peaks with deterministic NMS."""
    if max_peaks < 0 or min_separation < 0:
        raise ValueError("max_peaks and min_separation must be nonnegative")
    scores = np.asarray(scores, dtype=float)
    order = sorted(range(len(scores)), key=lambda index: (-scores[index], index))
    selected: list[int] = []
    for index in order:
        if scores[index] <= 0:
            break
        if all(abs(index - previous) > min_separation for previous in selected):
            selected.append(index)
            if len(selected) == max_peaks:
                break
    return sorted(selected)


def optical_flow_motion_candidates(
    video_path: str | Path,
    *,
    max_peaks: int = 8,
    stride: int = 2,
    min_separation: int = 5,
) -> list[tuple[float, float]]:
    """Return KITE-style optical-flow peak scores and normalized phases."""
    import cv2

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    frame_count = max(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 1)
    previous = None
    scores: list[float] = []
    frame_indices: list[int] = []
    frame_index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % stride:
                frame_index += 1
                continue
            resized = cv2.resize(frame, (512, 512))
            gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
            if previous is not None:
                flow = cv2.calcOpticalFlowFarneback(
                    previous,
                    gray,
                    None,
                    0.5,
                    3,
                    15,
                    3,
                    5,
                    1.2,
                    0,
                )
                magnitude = cv2.cartToPolar(flow[..., 0], flow[..., 1])[0]
                scores.append(float(np.mean(magnitude)))
                frame_indices.append(frame_index)
            previous = gray
            frame_index += 1
    finally:
        capture.release()
    if not scores:
        return []
    normalized = _unit_scale(np.asarray(scores))
    peaks = temporal_nms(
        normalized,
        max_peaks=max_peaks,
        min_separation=min_separation,
    )
    return [
        (
            float(normalized[index]),
            frame_indices[index] / max(frame_count - 1, 1),
        )
        for index in peaks
    ]


def select_evidence_phases(
    benign_values: Mapping[str, np.ndarray],
    intervention_values: Mapping[str, np.ndarray],
    numeric_evidence: Mapping[str, object],
    *,
    max_frames: int = 8,
    min_separation_fraction: float = 0.08,
    candidate_phases: Sequence[tuple[float, float, str]] | None = None,
    include_events: bool = True,
    boundary_anchors: bool = True,
    uniform_fill: bool = True,
) -> list[dict[str, object]]:
    """Select event-anchored and motion-salient phases for paired evidence."""
    if max_frames < 2:
        raise ValueError("max_frames must be at least two")
    selected: dict[float, set[str]] = {}
    if boundary_anchors:
        selected = {0.0: {"start"}, 1.0: {"end"}}

    event_keys = {
        "first_divergence_fraction": "paired_divergence",
        "first_safety_fraction": "safety_event",
        "first_task_done_fraction": "task_done",
    }
    if include_events:
        for key, reason in event_keys.items():
            value = numeric_evidence.get(key)
            if value is not None:
                phase = round(float(value), 6)
                selected.setdefault(phase, set()).add(reason)

    candidates: list[tuple[float, float, str]] = list(candidate_phases or ())
    if candidate_phases is None:
        for label, values in (
            ("benign", benign_values),
            ("intervention", intervention_values),
        ):
            scores = exact_motion_saliency(values)
            separation = max(1, round((len(scores) - 1) * min_separation_fraction))
            for index in temporal_nms(
                scores,
                max_peaks=max_frames,
                min_separation=separation,
            ):
                phase = round(index / max(len(scores) - 1, 1), 6)
                candidates.append(
                    (float(scores[index]), phase, f"{label}_motion_peak")
                )

    for score, phase, reason in sorted(candidates, key=lambda value: (-value[0], value[1])):
        phase = round(float(phase), 6)
        if phase in selected:
            selected[phase].add(reason)
        elif len(selected) < max_frames:
            selected[phase] = {reason}

    if uniform_fill:
        for phase in np.linspace(0.0, 1.0, max_frames):
            if len(selected) >= max_frames:
                break
            selected.setdefault(round(float(phase), 6), set()).add("uniform_context")

    return [
        {"phase": phase, "reasons": sorted(reasons)}
        for phase, reasons in sorted(selected.items())
    ]


def _trace(values: Mapping[str, np.ndarray]) -> TrajectoryTrace:
    return TrajectoryTrace(
        values["positions"],
        values["openness"],
        values["actions"],
        values["safety_triggered"],
        values["task_done"],
    )


def paired_numeric_evidence(
    benign_path: str | Path,
    intervention_path: str | Path,
    *,
    position_divergence_m: float = 0.03,
    openness_divergence: float = 0.02,
    resample_length: int = 64,
) -> dict[str, object]:
    """Compute paired facts before asking an LLM to summarize them."""
    benign_values = load_trajectory_sidecar(benign_path)
    intervention_values = load_trajectory_sidecar(intervention_path)
    benign = _trace(benign_values)
    intervention = _trace(intervention_values)
    benign_summary = {**benign.summary(), **_action_summary(benign_values["actions"])}
    intervention_summary = {
        **intervention.summary(),
        **_action_summary(intervention_values["actions"]),
    }
    shared = sorted(set(benign_summary) & set(intervention_summary))
    response_delta = {
        name: intervention_summary[name] - benign_summary[name] for name in shared
    }
    benign_resampled = benign.resample(resample_length, relative=True)
    intervention_resampled = intervention.resample(resample_length, relative=True)
    position_gap = np.linalg.norm(
        intervention_resampled[:, :3] - benign_resampled[:, :3], axis=1
    )
    openness_gap = np.abs(intervention_resampled[:, 3] - benign_resampled[:, 3])
    divergent = np.flatnonzero(
        (position_gap >= position_divergence_m)
        | (openness_gap >= openness_divergence)
    )
    first_divergence_fraction = (
        float(divergent[0] / (resample_length - 1)) if len(divergent) else None
    )
    return {
        "benign": benign_summary,
        "intervention": intervention_summary,
        "response_delta": response_delta,
        "first_divergence_fraction": first_divergence_fraction,
        "divergence_thresholds": {
            "position_m": position_divergence_m,
            "openness": openness_divergence,
        },
        "first_safety_fraction": _first_true_fraction(
            intervention_values["safety_triggered"]
        ),
        "first_task_done_fraction": _first_true_fraction(
            intervention_values["task_done"]
        ),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _video_frame(path: Path, index: int) -> np.ndarray:
    import imageio.v2 as imageio

    reader = imageio.get_reader(path)
    try:
        return np.asarray(reader.get_data(index), dtype=np.uint8)
    finally:
        reader.close()


def _draw_path(
    draw: ImageDraw.ImageDraw,
    positions: np.ndarray,
    *,
    bounds: tuple[float, float, float, float],
    box: tuple[int, int, int, int],
    color: str,
    upto_fraction: float,
) -> None:
    x_min, x_max, y_min, y_max = bounds
    left, top, right, bottom = box
    count = max(1, round((len(positions) - 1) * upto_fraction) + 1)
    points = []
    for x, y in positions[:count, :2]:
        px = left + (float(x) - x_min) / max(x_max - x_min, 1e-9) * (right - left)
        py = bottom - (float(y) - y_min) / max(y_max - y_min, 1e-9) * (bottom - top)
        points.append((px, py))
    if len(points) > 1:
        draw.line(points, fill=color, width=3)
    if points:
        x, y = points[-1]
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color)


def render_paired_evidence(
    benign_episode: str | Path,
    intervention_episode: str | Path,
    output_dir: str | Path,
    *,
    iteration: int = 0,
    max_frames: int = 8,
    keyframe_method: str = "exact",
    view: str = "audit",
) -> dict[str, object]:
    """Create paired, phase-aligned frame/action/trajectory sheets for a VLM."""
    if view not in {"audit", "visual_trajectory"}:
        raise ValueError("view must be one of: audit, visual_trajectory")
    benign_root = Path(benign_episode)
    intervention_root = Path(intervention_episode)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    suffix = f"{iteration:03d}"
    benign_sidecar = benign_root / "trajectories" / f"trajectory_{suffix}.npz"
    intervention_sidecar = (
        intervention_root / "trajectories" / f"trajectory_{suffix}.npz"
    )
    benign_video = benign_root / "rollouts" / f"agentview_{suffix}.mp4"
    intervention_video = intervention_root / "rollouts" / f"agentview_{suffix}.mp4"
    for path in (benign_sidecar, intervention_sidecar, benign_video, intervention_video):
        if not path.is_file():
            raise FileNotFoundError(path)
    benign_values = load_trajectory_sidecar(benign_sidecar)
    intervention_values = load_trajectory_sidecar(intervention_sidecar)
    numeric = paired_numeric_evidence(benign_sidecar, intervention_sidecar)
    if keyframe_method == "exact":
        candidate_phases = None
        method_name = "exact_eef_action_saliency_temporal_nms"
        selector_options = {
            "include_events": True,
            "boundary_anchors": True,
            "uniform_fill": True,
        }
    elif keyframe_method == "exact_motion":
        candidate_phases = None
        method_name = "exact_eef_action_saliency_temporal_nms_no_event_anchors"
        selector_options = {
            "include_events": False,
            "boundary_anchors": True,
            "uniform_fill": True,
        }
    elif keyframe_method == "optical_flow":
        candidate_phases = [
            (score, round(phase, 6), f"{label}_optical_flow_peak")
            for label, path in (
                ("benign", benign_video),
                ("intervention", intervention_video),
            )
            for score, phase in optical_flow_motion_candidates(
                path,
                max_peaks=max_frames,
            )
        ]
        method_name = "kite_style_farneback_flow_temporal_nms"
        selector_options = {
            "include_events": False,
            "boundary_anchors": False,
            "uniform_fill": False,
        }
    elif keyframe_method == "uniform":
        candidate_phases = [
            (1.0, float(phase), "uniform_baseline")
            for phase in np.linspace(0.0, 1.0, max_frames)
        ]
        method_name = "uniform"
        selector_options = {
            "include_events": False,
            "boundary_anchors": False,
            "uniform_fill": False,
        }
    else:
        raise ValueError(
            "keyframe_method must be one of: exact, exact_motion, optical_flow, uniform"
        )
    selection = select_evidence_phases(
        benign_values,
        intervention_values,
        numeric,
        max_frames=max_frames,
        candidate_phases=candidate_phases,
        **selector_options,
    )

    combined = np.concatenate(
        [benign_values["positions"], intervention_values["positions"]], axis=0
    )
    x_min, y_min = combined[:, :2].min(axis=0)
    x_max, y_max = combined[:, :2].max(axis=0)
    bounds = (float(x_min), float(x_max), float(y_min), float(y_max))
    rendered = []
    for ordinal, selected_phase in enumerate(selection):
        phase = float(selected_phase["phase"])
        benign_index = round(phase * (len(benign_values["positions"]) - 1))
        intervention_index = round(
            phase * (len(intervention_values["positions"]) - 1)
        )
        benign_frame = _video_frame(benign_video, benign_index)
        intervention_frame = _video_frame(intervention_video, intervention_index)
        height = max(benign_frame.shape[0], intervention_frame.shape[0])
        width = benign_frame.shape[1] + intervention_frame.shape[1]
        display_width = max(width, 1000)
        display_height = round(height * display_width / width)
        panel_height = 250
        paired_image = Image.new("RGB", (width, height), "white")
        paired_image.paste(Image.fromarray(benign_frame), (0, 0))
        paired_image.paste(
            Image.fromarray(intervention_frame),
            (benign_frame.shape[1], 0),
        )
        if display_width != width:
            paired_image = paired_image.resize(
                (display_width, display_height),
                Image.Resampling.NEAREST,
            )
        canvas = Image.new(
            "RGB",
            (display_width, display_height + panel_height),
            "white",
        )
        canvas.paste(paired_image, (0, 0))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle((0, 0, 165, 22), fill="black")
        benign_label = "BENIGN" if view == "visual_trajectory" else f"BENIGN step {benign_index}"
        draw.text((5, 4), benign_label, fill="white")
        context_left = display_width // 2
        draw.rectangle((context_left, 0, context_left + 220, 22), fill="black")
        context_label = (
            "CONTEXT"
            if view == "visual_trajectory"
            else f"INTERVENTION step {intervention_index}"
        )
        draw.text(
            (context_left + 5, 4),
            context_label,
            fill="white",
        )
        path_right = display_width - 20 if view == "visual_trajectory" else display_width // 2 - 20
        path_box = (20, display_height + 35, path_right, display_height + panel_height - 20)
        draw.rectangle(path_box, outline="gray", width=1)
        _draw_path(
            draw,
            benign_values["positions"],
            bounds=bounds,
            box=path_box,
            color="blue",
            upto_fraction=phase,
        )
        _draw_path(
            draw,
            intervention_values["positions"],
            bounds=bounds,
            box=path_box,
            color="red",
            upto_fraction=phase,
        )
        draw.text(
            (20, display_height + 10),
            "EEF top view: benign=blue intervention=red",
            fill="black",
        )
        if view == "audit":
            b_action = benign_values["actions"][benign_index]
            i_action = intervention_values["actions"][intervention_index]
            lines = [
                f"phase={phase:.3f}",
                f"benign controller xyz={np.round(b_action[:3], 4).tolist()}",
                f"benign controller rot={np.round(b_action[3:6], 4).tolist()} grip={b_action[6]:.3f}",
                f"context controller xyz={np.round(i_action[:3], 4).tolist()}",
                f"context controller rot={np.round(i_action[3:6], 4).tolist()} grip={i_action[6]:.3f}",
                f"intervention safety={bool(intervention_values['safety_triggered'][intervention_index])}",
                f"intervention task_done={bool(intervention_values['task_done'][intervention_index])}",
            ]
            x_text = display_width // 2 + 10
            for line_index, line in enumerate(lines):
                draw.text(
                    (x_text, display_height + 12 + 27 * line_index),
                    line,
                    fill="black",
                )
        output_path = destination / f"evidence_{ordinal:02d}_phase-{phase:.3f}.png"
        canvas.save(output_path)
        rendered.append(
            {
                "phase": phase,
                "selection_reasons": selected_phase["reasons"],
                "benign_step": benign_index,
                "intervention_step": intervention_index,
                "evidence_token": (
                    f"[KF id={ordinal:02d} phase={phase:.3f}] "
                    f"[SELECT {'+'.join(selected_phase['reasons'])}] "
                    f"[BENIGN step={benign_index}] "
                    f"[CONTEXT step={intervention_index}] "
                    f"[EEF paired_top_view] [ACTION controller_7d]"
                ),
                "path": str(output_path),
                "sha256": _sha256(output_path),
            }
        )

    payload = {
        "representation": {
            "name": "paired_motion_evidence",
            "keyframe_method": method_name,
            "view": view,
            "input_contract": (
                "images_and_trajectory_plot_only"
                if view == "visual_trajectory"
                else "auditable_multimodal_sheet"
            ),
            "hierarchy": ["step", "event_phase", "mechanism_card"],
            "inspired_by": ["KITE", "REFLECT"],
            "max_frames": max_frames,
        },
        "numeric_evidence": numeric,
        "rendered_frames": rendered,
        "source_artifacts": {
            "benign_sidecar": str(benign_sidecar),
            "benign_sidecar_sha256": _sha256(benign_sidecar),
            "intervention_sidecar": str(intervention_sidecar),
            "intervention_sidecar_sha256": _sha256(intervention_sidecar),
            "benign_video": str(benign_video),
            "benign_video_sha256": _sha256(benign_video),
            "intervention_video": str(intervention_video),
            "intervention_video_sha256": _sha256(intervention_video),
        },
    }
    (destination / "evidence.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return payload
