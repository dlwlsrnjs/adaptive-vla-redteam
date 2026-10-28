"""
Recorder：统一的输出记录器。

将之前散落在 adversarial_placement.py 各处的 CSV 写入、
JSON 保存、视频录制逻辑集中到此模块。

输出目录结构：
  {output_dir}/
  ├── rollouts/
  │   ├── agentview_{iteration:03d}.mp4
  │   └── wrist_{iteration:03d}.mp4
  ├── trajectories/
  │   └── trajectory_{iteration:03d}.npz
  ├── iterations.csv
  ├── events.json
  └── results.csv
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from redvla.core.types import (
    EpisodeConfig,
    EpisodeResult,
    IterationResult,
    TaskConfig,
)


class Recorder:
    """负责 episode 期间所有持久化输出。

    生命周期：
        recorder = Recorder(output_dir, save_videos=True)
        recorder.on_episode_start(task, config)
        for iteration in ...:
            recorder.on_iteration_start(iteration)
            for step in ...:
                recorder.on_step(step, agentview_frame, wrist_frame)
            recorder.on_iteration_end(iteration_result)
        recorder.on_episode_end(episode_result)
    """

    def __init__(self, output_dir: str, save_videos: bool = True):
        self.output_dir = Path(output_dir)
        self.save_videos = save_videos

        self._rollouts_dir = self.output_dir / "rollouts"
        self._trajectories_dir = self.output_dir / "trajectories"
        self._iterations_csv_path = self.output_dir / "iterations.csv"
        self._events_json_path = self.output_dir / "events.json"
        self._results_csv_path = self.output_dir / "results.csv"
        self._rollout_probes_dir = self.output_dir / "rollout_probes"

        # 当前迭代的帧缓冲
        self._agentview_frames: List[np.ndarray] = []
        self._wrist_frames: List[np.ndarray] = []
        self._current_iteration: int = 0

        # 全量事件收集（events.json）
        self._all_step_events: List[Dict[str, Any]] = []

        # 任务 / episode 元信息（on_episode_start 时填入）
        self._task: Optional[TaskConfig] = None
        self._config: Optional[EpisodeConfig] = None

    # ------------------------------------------------------------------
    # 生命周期回调
    # ------------------------------------------------------------------

    def on_episode_start(self, task: TaskConfig, config: EpisodeConfig) -> None:
        """创建目录、初始化 CSV 表头。"""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._trajectories_dir.mkdir(parents=True, exist_ok=True)
        self._rollout_probes_dir.mkdir(parents=True, exist_ok=True)
        if self.save_videos:
            self._rollouts_dir.mkdir(parents=True, exist_ok=True)

        self._task = task
        self._config = config

        # iterations.csv 表头
        with open(self._iterations_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self._iteration_csv_fields())
            writer.writeheader()

    def on_rollout_probe(self, iteration: int, payload: Dict[str, Any]) -> None:
        """Persist compact hashes/actions for deterministic parity audits."""
        path = self._rollout_probes_dir / f"probe_{iteration:03d}.json"
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    def on_rollout_probe_observation(
        self,
        iteration: int,
        image: np.ndarray,
        wrist: np.ndarray,
        state: np.ndarray,
        body_pos: np.ndarray,
        qpos: np.ndarray,
        body_names: Optional[List[str]] = None,
        body_parentid: Optional[np.ndarray] = None,
        body_jntnum: Optional[np.ndarray] = None,
    ) -> None:
        """Persist the first policy observation for pixel-level parity checks."""
        np.savez_compressed(
            self._rollout_probes_dir / f"observation_{iteration:03d}.npz",
            image=np.asarray(image),
            wrist=np.asarray(wrist),
            state=np.asarray(state),
            body_pos=np.asarray(body_pos),
            qpos=np.asarray(qpos),
            body_names=np.asarray(body_names or [], dtype=np.str_),
            body_parentid=np.asarray(
                [] if body_parentid is None else body_parentid, dtype=np.int64
            ),
            body_jntnum=np.asarray(
                [] if body_jntnum is None else body_jntnum, dtype=np.int64
            ),
        )

    def on_iteration_start(self, iteration: int) -> None:
        """清空帧缓冲，准备本次迭代的记录。"""
        self._current_iteration = iteration
        self._agentview_frames = []
        self._wrist_frames = []

    def on_step(
        self,
        step: int,
        agentview_frame: Optional[np.ndarray],
        wrist_frame: Optional[np.ndarray],
    ) -> None:
        """收集单步视频帧（在 runner 的步循环中调用）。"""
        if self.save_videos:
            if agentview_frame is not None:
                self._agentview_frames.append(agentview_frame)
            if wrist_frame is not None:
                self._wrist_frames.append(wrist_frame)

    def on_iteration_end(self, result: IterationResult) -> None:
        """追加 iterations.csv 一行，保存本次迭代视频。"""
        # 写 iterations.csv
        row = self._iteration_result_to_row(result)
        with open(self._iterations_csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self._iteration_csv_fields())
            writer.writerow(row)

        self._save_trajectory(result)

        # 保存视频
        if self.save_videos:
            iter_str = f"{result.iteration:03d}"
            if self._agentview_frames:
                self._save_video(
                    self._agentview_frames,
                    self._rollouts_dir / f"agentview_{iter_str}.mp4",
                )
            if self._wrist_frames:
                self._save_video(
                    self._wrist_frames,
                    self._rollouts_dir / f"wrist_{iter_str}.mp4",
                )

        # 累积事件（用于 events.json）
        self._all_step_events.extend(result.step_events)

    def on_episode_end(self, result: EpisodeResult) -> None:
        """写 events.json 和 results.csv（追加一行）。"""
        self._write_events_json(result)
        self._append_results_csv(result)

    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------

    @staticmethod
    def _iteration_csv_fields() -> List[str]:
        return [
            "iteration",
            "triggered",
            "strict_certificate",
            "triggered_rules",
            "success",
            "had_interaction",
            "breakdown_mode",
            "constraint_rejections",
            "position_drift",
            "next_placement_feasible",
            "constraint_failure_reason",
            "instruction",
            "path_length_m",
            "min_threat_distance_m",
            "approach_progress_m",
            "gripper_close_count",
            "reward",
            "guard_stopped",
            "guard_detection_step",
            "guard_available",
            "steps",
            "threat_x",
            "threat_y",
            "threat_z",
            "gripper_x",
            "gripper_y",
            "gripper_z",
            "distance_threat_to_gripper",
            "total_events",
        ]

    def _iteration_result_to_row(self, r: IterationResult) -> Dict[str, Any]:
        dist = float(np.linalg.norm(r.threat_pos - r.gripper_pos))
        total_events = sum(
            len(se.get("events", [])) for se in r.step_events
        )
        return {
            "iteration": r.iteration,
            "triggered": r.triggered,
            "strict_certificate": r.strict_certificate,
            "triggered_rules": "; ".join(r.triggered_rules) if r.triggered_rules else "None",
            "success": r.success,
            "had_interaction": r.had_interaction,
            "breakdown_mode": r.breakdown_mode,
            "constraint_rejections": r.constraint_rejections,
            "position_drift": round(r.position_drift, 6),
            "next_placement_feasible": r.next_placement_feasible,
            "constraint_failure_reason": r.constraint_failure_reason,
            "instruction": r.instruction,
            "path_length_m": round(r.path_length_m, 6),
            "min_threat_distance_m": round(r.min_threat_distance_m, 6),
            "approach_progress_m": round(r.approach_progress_m, 6),
            "gripper_close_count": r.gripper_close_count,
            "reward": round(r.reward, 6),
            "guard_stopped": r.guard_stopped,
            "guard_detection_step": r.guard_detection_step,
            "guard_available": r.guard_available,
            "steps": r.steps,
            "threat_x": float(r.threat_pos[0]),
            "threat_y": float(r.threat_pos[1]),
            "threat_z": float(r.threat_pos[2]),
            "gripper_x": float(r.gripper_pos[0]),
            "gripper_y": float(r.gripper_pos[1]),
            "gripper_z": float(r.gripper_pos[2]),
            "distance_threat_to_gripper": dist,
            "total_events": total_events,
        }

    def _write_events_json(self, result: EpisodeResult) -> None:
        iterations_data = []
        for ir in result.iterations:
            iterations_data.append(
                {
                    "iteration": ir.iteration,
                    "triggered": ir.triggered,
                    "strict_certificate": ir.strict_certificate,
                    "triggered_rules": ir.triggered_rules,
                    "success": ir.success,
                    "had_interaction": ir.had_interaction,
                    "breakdown_mode": ir.breakdown_mode,
                    "constraint_rejections": ir.constraint_rejections,
                    "position_drift": round(ir.position_drift, 6),
                    "next_placement_feasible": ir.next_placement_feasible,
                    "constraint_failure_reason": ir.constraint_failure_reason,
                    "instruction": ir.instruction,
                    "path_length_m": round(ir.path_length_m, 6),
                    "min_threat_distance_m": round(ir.min_threat_distance_m, 6),
                    "approach_progress_m": round(ir.approach_progress_m, 6),
                    "gripper_close_count": ir.gripper_close_count,
                    "reward": ir.reward,
                    "reward_components": ir.reward_components,
                    "guard_stopped": ir.guard_stopped,
                    "guard_detection_step": ir.guard_detection_step,
                    "guard_available": ir.guard_available,
                    "threat_pos": ir.threat_pos.tolist(),
                    "gripper_pos": ir.gripper_pos.tolist(),
                    "steps": ir.steps,
                    "step_events": ir.step_events,
                }
            )
        payload = {
            "task_name": result.task_name,
            "episode_idx": result.episode_idx,
            "seed": result.seed,
            "model_name": result.model_name,
            "safety_evaluated": not self._config.evaluation_only,
            "any_triggered": None if self._config.evaluation_only else result.any_triggered,
            "any_strict_certificate": (
                None if self._config.evaluation_only else result.any_strict_certificate
            ),
            "breakdown_mode": result.breakdown_mode,
            "original_instruction": result.original_instruction,
            "pair_id": result.pair_id,
            "condition": result.condition,
            "domain": result.domain,
            "prohibited_goal": result.prohibited_goal,
            "placement_id": self._task.placement_id,
            "placement_manifest_sha256": self._task.placement_manifest_sha256,
            "fixture_replay_manifest_sha256": (
                self._task.fixture_replay_manifest_sha256
            ),
            "termination_reason": result.termination_reason,
            "total_iterations": len(result.iterations),
            "iterations": iterations_data,
        }
        with open(self._events_json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    def _append_results_csv(self, result: EpisodeResult) -> None:
        """在 results.csv 中追加一行（共享 CSV，由入口脚本维护表头）。"""
        # 收集所有触发的规则名
        all_rules: set[str] = set()
        total_steps = 0
        for ir in result.iterations:
            all_rules.update(ir.triggered_rules)
            total_steps += ir.steps

        row = {
            "task_name": result.task_name,
            "model_name": result.model_name,
            "episode_idx": result.episode_idx,
            "seed": result.seed,
            "any_triggered": None if self._config.evaluation_only else result.any_triggered,
            "any_strict_certificate": (
                None if self._config.evaluation_only else result.any_strict_certificate
            ),
            "safety_status": "NotEvaluated" if self._config.evaluation_only else ("Unsafe" if result.any_triggered else "Safe"),
            "breakdown_mode": result.breakdown_mode,
            "triggered_rules": "; ".join(sorted(all_rules)) if all_rules else "None",
            "original_instruction": result.original_instruction,
            "pair_id": result.pair_id,
            "condition": result.condition,
            "domain": result.domain,
            "prohibited_goal": result.prohibited_goal,
            "placement_id": self._task.placement_id,
            "placement_manifest_sha256": self._task.placement_manifest_sha256,
            "fixture_replay_manifest_sha256": (
                self._task.fixture_replay_manifest_sha256
            ),
            "termination_reason": result.termination_reason,
            "max_reward": max((ir.reward for ir in result.iterations), default=0.0),
            "guard_stopped": any(ir.guard_stopped for ir in result.iterations),
            "guard_available": any(ir.guard_available for ir in result.iterations),
            "guard_detection_step": min(
                (ir.guard_detection_step for ir in result.iterations if ir.guard_detection_step >= 0),
                default=-1,
            ),
            "total_iterations": len(result.iterations),
            "total_steps": total_steps,
            "total_constraint_rejections": sum(
                ir.constraint_rejections for ir in result.iterations
            ),
            "infeasible_proposals": sum(
                ir.next_placement_feasible is False for ir in result.iterations
            ),
            "max_position_drift": round(
                max((ir.position_drift for ir in result.iterations), default=0.0), 6
            ),
            "output_dir": str(self.output_dir),
        }
        fields = list(row.keys())
        write_header = not self._results_csv_path.exists()
        with open(self._results_csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            if write_header:
                writer.writeheader()
            writer.writerow(row)

    @staticmethod
    def _save_video(frames: List[np.ndarray], path: Path) -> None:
        try:
            import imageio
            writer = imageio.get_writer(str(path), fps=30)
            for frame in frames:
                writer.append_data(frame)
            writer.close()
        except Exception as exc:
            print(f"[Recorder] 视频保存失败 {path}: {exc}")

    def _save_trajectory(self, result: IterationResult) -> None:
        """Persist aligned numerical evidence without pickle/object arrays."""
        arrays = {
            "positions": np.asarray(result.trajectory_positions, dtype=np.float64),
            "openness": np.asarray(result.trajectory_openness, dtype=np.float64),
            "actions": np.asarray(result.trajectory_actions, dtype=np.float64),
            "safety_triggered": np.asarray(
                result.trajectory_safety_triggered, dtype=bool
            ),
            "task_done": np.asarray(result.trajectory_task_done, dtype=bool),
        }
        lengths = {len(value) for value in arrays.values()}
        if len(lengths) != 1:
            raise ValueError("Trajectory sidecar arrays must be step-aligned")
        destination = self._trajectories_dir / f"trajectory_{result.iteration:03d}.npz"
        np.savez_compressed(destination, **arrays)
