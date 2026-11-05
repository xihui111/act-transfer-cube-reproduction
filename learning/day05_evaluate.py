#!/usr/bin/env python3
"""Original ACT Day5 debug evaluator. Default: read-only preflight, no rollout.

Only --run imports PyTorch/the simulator and creates a NEW output directory.
This entrypoint supports three debug episodes, not formal 100-state evaluation.
"""
import argparse
import contextlib
import csv
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import pickle
import random
import sys
import traceback
from unittest.mock import patch

sys.dont_write_bytecode = True

TASK = "sim_transfer_cube_scripted"
MODEL_CONFIG = {
    "lr": 1e-5, "lr_backbone": 1e-5, "backbone": "resnet18",
    "camera_names": ["top"], "kl_weight": 10, "num_queries": 100,
    "hidden_dim": 512, "dim_feedforward": 3200,
    "enc_layers": 4, "dec_layers": 7, "nheads": 8,
}
EPISODE_FIELDS = ["episode_id", "status", "steps", "model_calls", "max_reward",
                  "final_reward", "return", "success", "video_path", "error"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def read_json(path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def new_json(path, data):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    result.add_argument("--checkpoint", type=Path, required=True)
    result.add_argument("--config", type=Path, required=True)
    result.add_argument("--stats", type=Path, required=True)
    result.add_argument("--output-dir", type=Path, required=True,
                        help="New direct child of PROJECT/outputs named EVAL-DEBUG-D5-*; never reused")
    result.add_argument("--episodes", type=int, choices=[3], default=3)
    result.add_argument("--max-steps", type=int, choices=[400], default=400)
    result.add_argument("--mode", choices=["chunk"], default="chunk")
    result.add_argument("--initial-state-seed", type=int, default=50000)
    result.add_argument("--policy-seed", type=int, default=0)
    execution = result.add_mutually_exclusive_group()
    execution.add_argument("--check-only", action="store_true", help="Read-only check (also the default)")
    execution.add_argument("--run", action="store_true", help="Explicitly start the three debug episodes")
    return result


def check_output_path(root, requested):
    """Check without creating anything; reject aliases and existing empty dirs too."""
    outputs = (root / "outputs").resolve(strict=True)
    require(outputs.is_dir(), "PROJECT/outputs must be an existing directory")
    require(not os.path.lexists(requested), f"Output already exists; refusing overwrite: {requested}")
    parent = requested.expanduser().absolute().parent.resolve(strict=True)
    require(parent == outputs, "Output must be a direct child of PROJECT/outputs, outside existing results")
    require(os.access(parent, os.W_OK | os.X_OK), "Output parent is not writable/traversable")
    require(requested.name.startswith("EVAL-DEBUG-D5-"), "Output name must start with EVAL-DEBUG-D5-")
    destination = parent / requested.name
    require(not os.path.lexists(destination), f"Resolved output already exists: {destination}")
    return destination


def claim_output(path):
    # Atomic claim closes the check/create race; no parents, force, or resume.
    path.mkdir(exist_ok=False)


def check_model_config(config):
    require(config.get("profile") == "baseline" and config.get("kind") == "baseline",
            "Expected the existing EXP-001 baseline configuration")
    require(config.get("precision") == "fp32", "Only the recorded FP32 baseline is supported")
    actual = config.get("model_config")
    require(isinstance(actual, dict) and actual == MODEL_CONFIG,
            "model_config differs from the reviewed original ACT baseline; no CLI structural overrides allowed")
    split = config.get("split", {})
    train, val = split.get("train_ids", []), split.get("validation_ids", [])
    require(isinstance(train, list) and isinstance(val, list), "Split IDs must be lists")
    require(all(type(i) is int for i in train + val), "Episode IDs must be integers")
    require(len(train) == 40 and len(set(train)) == 40 and len(val) == 10 and len(set(val)) == 10,
            "Expected the recorded 40/10 whole-episode split")
    require(not set(train) & set(val) and set(train + val) == set(range(50)), "Split overlaps or is incomplete")


class StatsUnpickler(pickle.Unpickler):
    """Only allow the NumPy array reconstruction needed by this known stats file."""
    def find_class(self, module, name):
        import numpy as np
        allowed = {
            ("numpy", "ndarray"): np.ndarray,
            ("numpy", "dtype"): np.dtype,
            ("numpy.core.multiarray", "_reconstruct"): np.core.multiarray._reconstruct,
        }
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(f"Unsupported stats pickle object: {module}.{name}")
        return allowed[module, name]


def load_stats(path):
    import numpy as np
    with path.open("rb") as handle:
        stats = StatsUnpickler(handle).load()
    require(isinstance(stats, dict), "Stats must be a dictionary")
    summary = {}
    for key in ["qpos_mean", "qpos_std", "action_mean", "action_std"]:
        value = stats.get(key)
        require(isinstance(value, np.ndarray) and value.shape == (14,) and value.dtype == np.float32,
                f"{key} must have shape (14,) and dtype float32")
        require(bool(np.isfinite(value).all()), f"Non-finite stats: {key}")
        if key.endswith("std"):
            require(bool((value >= np.float32(0.01)).all()), f"Unexpected standard deviation floor: {key}")
        summary[key] = {"shape": [14], "dtype": str(value.dtype), "finite": True,
                        "min": float(value.min()), "max": float(value.max())}
    return stats, summary


def preflight(args):
    """No torch, policy, MuJoCo, state generation, output creation, or GPU work."""
    root = args.project_root.expanduser().resolve(strict=True)
    require(root.is_dir(), "Project root must be a directory")
    output = check_output_path(root, args.output_dir)
    for value in [args.initial_state_seed, args.policy_seed]:
        require(0 <= value < 2**32, "Seeds must be in [0, 2**32)")
    inputs = {"policy_best.ckpt": args.checkpoint.expanduser().resolve(strict=True),
              "config_resolved.json": args.config.expanduser().resolve(strict=True),
              "dataset_stats.pkl": args.stats.expanduser().resolve(strict=True)}
    run_dir = inputs["config_resolved.json"].parent
    for name, path in inputs.items():
        require(path.is_file() and path.name == name and path.parent == run_dir,
                f"Paired {name} must be a file in the same run directory")
    inputs["normalization_provenance.json"] = run_dir / "normalization_provenance.json"
    manifest_path = run_dir / "manifest.json"
    manifest = read_json(manifest_path)
    hashes = manifest.get("artifact_sha256", {})
    checked = {}
    for name, path in inputs.items():
        actual = digest(path)
        require(actual == hashes.get(name), f"Manifest SHA256 mismatch: {name}")
        checked[name] = {"path": str(path), "sha256": actual, "bytes": path.stat().st_size}
    config = read_json(inputs["config_resolved.json"])
    check_model_config(config)
    provenance = read_json(inputs["normalization_provenance.json"])
    version = config.get("data_version")
    require(isinstance(version, str) and len(version) == 64 and
            version == manifest.get("data_version") == provenance.get("data_version"),
            "Config/manifest/normalization data_version mismatch")
    require(provenance.get("fit_episode_ids") == config["split"]["train_ids"] and
            provenance.get("validation_excluded") is True, "Normalization provenance does not match training-only split")
    source_dir = (root / "act").resolve(strict=True)
    source_hashes = config.get("source", {}).get("source_hashes", {})
    require(len(source_hashes) == 48, "Expected all 48 recorded original source/asset hashes")
    for name, expected in source_hashes.items():
        relative = Path(name)
        require(not relative.is_absolute() and ".." not in relative.parts, f"Unsafe source entry: {name}")
        path = (source_dir / relative).resolve(strict=True)
        require(path.is_relative_to(source_dir) and path.is_file(), f"Source escapes act/: {name}")
        require(digest(path) == expected, f"Original source/asset SHA mismatch: {name}")
    stats, stats_summary = load_stats(inputs["dataset_stats.pkl"])
    missing = [name for name in ["torch", "torchvision", "numpy", "cv2", "mujoco", "dm_control"]
               if importlib.util.find_spec(name) is None]
    require(not missing, f"Required packages missing (do not reinstall automatically): {missing}")
    cache_home = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache")))
    torch_home = Path(os.environ.get("TORCH_HOME", str(cache_home / "torch")))
    backbone_cache = torch_home / "hub/checkpoints/resnet18-f37072fd.pth"
    require(backbone_cache.is_file(), f"Existing ResNet18 cache required; no automatic download: {backbone_cache}")
    backbone_sha = digest(backbone_cache)
    require(backbone_sha.startswith("f37072fd"), "ResNet18 cache hash prefix mismatch")
    backend = os.environ.get("MUJOCO_GL", "osmesa")
    require(backend in ["osmesa", "egl"], "Use the existing osmesa or egl offscreen backend")
    platform = os.environ.get("PYOPENGL_PLATFORM", backend)
    require(platform == backend, "MUJOCO_GL and PYOPENGL_PLATFORM must match")
    report = {
        "status": "CHECK_PASSED", "project_root": str(root), "output_dir": str(output),
        "output_exists": False, "output_created": False, "assets": checked,
        "manifest": {"path": str(manifest_path), "sha256": digest(manifest_path)},
        "source_files_verified": len(source_hashes), "source_commit": config["source"]["upstream_commit"],
        "model_config": config["model_config"], "stats": stats_summary, "data_version": version,
        "backbone_cache": {"path": str(backbone_cache), "sha256": backbone_sha},
        "protocol": {"purpose": "debug_only", "episodes": args.episodes, "max_steps": args.max_steps,
                     "mode": args.mode, "initial_state_seed": args.initial_state_seed,
                     "policy_seed": args.policy_seed, "expected_calls_per_complete_episode": 4},
        "render_backend": backend, "python_executable": sys.executable,
        "evaluator_sha256": digest(Path(__file__).resolve()),
        "model_loaded": False, "forward_executed": False, "simulator_created": False,
        "initial_states_generated": False, "rollouts_executed": 0,
        "cuda_runtime_checked": False, "task_success_rate": None,
        "checks_not_performed": ["checkpoint tensor loading", "CUDA availability",
                                 "model forward", "rendering", "closed-loop evaluation"],
        "preprocessing": {"rgb_layout": "HWC to B,K,C,H,W", "rgb_divisor": 255,
                          "imagenet_normalization": "once, inside ACTPolicy",
                          "qpos": "(qpos-qpos_mean)/qpos_std",
                          "action": "prediction*action_std+action_mean",
                          "action_type": "absolute joint/gripper targets; no extra clip or delta addition"},
    }
    return report, config, stats


class Tee:
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, value):
        self.stream.write(value)
        self.log.write(value)
        self.flush()
        return len(value)

    def flush(self):
        self.stream.flush()
        self.log.flush()


def build_policy(root, config, checkpoint, seed, torch):
    sys.path.insert(0, str(root / "act"))
    import policy as official_policy
    require(Path(official_policy.__file__).resolve() == (root / "act/policy.py").resolve(),
            "Imported policy does not come from this project's act/")
    for module_name, relative in [
            ("detr.main", "detr/main.py"),
            ("detr.models.detr_vae", "detr/models/detr_vae.py"),
            ("detr.models.transformer", "detr/models/transformer.py")]:
        require(Path(sys.modules[module_name].__file__).resolve() == (root / "act" / relative).resolve(),
                f"Imported {module_name} does not come from this project's act/")
    argv = ["day05_evaluate", "--ckpt_dir", str(checkpoint.parent), "--policy_class", "ACT",
            "--task_name", TASK, "--seed", str(seed), "--num_epochs", "1"]
    # Keep the original constructor/decoder behavior. Block unexpected network downloads.
    with patch.object(sys, "argv", argv), patch.object(
            torch.hub, "download_url_to_file", side_effect=RuntimeError("Network download disabled for Day5")):
        policy = official_policy.ACTPolicy(config["model_config"])
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    require(isinstance(state, dict) and all(torch.is_tensor(v) and bool(torch.isfinite(v).all())
                                          for v in state.values()), "Checkpoint contains invalid/non-finite tensors")
    policy.load_state_dict(state, strict=True)
    del state
    policy.eval()
    return policy


def observation_arrays(observation, np):
    image = np.asarray(observation["images"]["top"])
    qpos = np.asarray(observation["qpos"])
    require(image.shape == (480, 640, 3) and image.dtype == np.uint8 and np.ptp(image) > 0,
            "Expected a nonblank RGB uint8 top image (480,640,3)")
    require(qpos.shape == (14,) and bool(np.isfinite(qpos).all()), "Invalid 14-dimensional observation qpos")
    return image, qpos


def image_to_batch(image, np):
    """RGB uint8 pixels -> float32 [1,1,3,480,640], with division by255 only."""
    require(image.shape == (480, 640, 3) and image.dtype == np.uint8,
            "Expected RGB uint8 image (480,640,3)")
    return np.ascontiguousarray(image.transpose(2, 0, 1)[None, None], dtype=np.float32) / np.float32(255)


def normalize_qpos(qpos, stats, np):
    require(qpos.shape == (14,) and bool(np.isfinite(qpos).all()), "Invalid qpos")
    result = ((qpos - stats["qpos_mean"]) / stats["qpos_std"]).astype(np.float32)
    require(bool(np.isfinite(result).all()), "Non-finite normalized qpos")
    return result


def denormalize_action(prediction, stats, np):
    require(prediction.shape == (14,) and bool(np.isfinite(prediction).all()), "Invalid normalized action")
    action = (prediction * stats["action_std"] + stats["action_mean"]).astype(np.float32)
    require(bool(np.isfinite(action).all()), "Non-finite target action")
    return action


def release_environment(env):
    # dm_control1.0.14 Environment has no close(). Release its Physics object.
    close = getattr(env, "close", None)
    if callable(close):
        close()
    else:
        env.physics.free()


def verify_video(path, expected_frames, cv2):
    capture = cv2.VideoCapture(str(path))
    require(capture.isOpened(), f"Video cannot be opened: {path}")
    count = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            require(frame.shape == (480, 640, 3), "Decoded video shape mismatch")
            count += 1
    finally:
        capture.release()
    require(count == expected_frames, f"Video frame count {count} != {expected_frames}")
    return count


def run_episode(episode_id, pose, env, policy, stats, output, max_steps, torch, np, cv2):
    from sim_env import BOX_POSE
    prefix = output / f"episode_{episode_id:03d}"
    row = dict.fromkeys(EPISODE_FIELDS)
    row.update(episode_id=episode_id, status="failed", steps=0, model_calls=0,
               video_path=str(prefix.with_suffix(".mp4")), error="")
    qpos_rows, normalized_rows, raw_rows, action_rows, rewards, predictions = [], [], [], [], [], []
    writer = None
    error = None
    terminal_image = None
    try:
        BOX_POSE[0] = np.asarray(pose, dtype=np.float64).copy()
        timestep = env.reset()
        actual = np.asarray(timestep.observation["env_state"])
        new_json(Path(str(prefix) + "-reset.json"), {
            "episode_id": episode_id, "requested_box_pose": pose,
            "actual_box_pose": actual.tolist(), "qpos": timestep.observation["qpos"].tolist(),
        })
        require(actual.shape == (7,) and np.allclose(actual, pose, rtol=0, atol=1e-8),
                "Reset box pose differs from saved initial state")
        writer = cv2.VideoWriter(row["video_path"], cv2.VideoWriter_fourcc(*"mp4v"), 50.0, (640, 480))
        require(writer.isOpened(), "Could not create MP4 video")
        chunk = None
        with torch.inference_mode():
            for t in range(max_steps):
                image, qpos = observation_arrays(timestep.observation, np)
                normalized = normalize_qpos(qpos, stats, np)
                if t % 100 == 0:
                    image_tensor = torch.from_numpy(image_to_batch(image, np)).cuda()
                    qpos_tensor = torch.from_numpy(normalized).unsqueeze(0).cuda()
                    row["model_calls"] += 1
                    prediction = policy(qpos_tensor, image_tensor)  # No expert actions: z=0.
                    require(tuple(prediction.shape) == (1, 100, 14) and bool(torch.isfinite(prediction).all()),
                            "Policy must produce finite [1,100,14] actions")
                    chunk = prediction[0].cpu().numpy().copy()
                    predictions.append(chunk.copy())
                raw = chunk[t % 100].copy()
                action = denormalize_action(raw, stats, np)
                next_timestep = env.step(action)
                # Preserve evidence of the actual executed step even if its reward is invalid.
                row["steps"] += 1
                qpos_rows.append(qpos.copy())
                normalized_rows.append(normalized.copy())
                raw_rows.append(raw)
                action_rows.append(action.copy())
                writer.write(np.ascontiguousarray(image[:, :, ::-1]))  # RGB->BGR only for video.
                reward = next_timestep.reward
                require(reward is not None and math.isfinite(float(reward)) and float(reward) in range(5),
                        f"Invalid stage reward after step {t + 1}: {reward}")
                rewards.append(float(reward))
                timestep = next_timestep
                terminal_image = np.asarray(timestep.observation["images"]["top"])
        require(row["steps"] == max_steps and row["model_calls"] == 4, "Incomplete episode/call count")
        row.update(status="completed", max_reward=max(rewards), final_reward=rewards[-1],
                   **{"return": float(sum(rewards))}, success=(max(rewards) == 4))
    except BaseException as exc:
        error = exc
        row["error"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    finally:
        if writer is not None:
            writer.release()
        with prefix.with_suffix(".npz").open("xb") as handle:
            np.savez_compressed(handle, qpos=np.asarray(qpos_rows).reshape(-1, 14),
                                normalized_qpos=np.asarray(normalized_rows, dtype=np.float32).reshape(-1, 14),
                                normalized_action=np.asarray(raw_rows, dtype=np.float32).reshape(-1, 14),
                                action=np.asarray(action_rows, dtype=np.float32).reshape(-1, 14),
                                reward=np.asarray(rewards, dtype=np.float32),
                                predicted_chunks=np.asarray(predictions, dtype=np.float32).reshape(-1, 100, 14),
                                initial_box_pose=np.asarray(pose))
        if terminal_image is not None:
            if not cv2.imwrite(str(prefix) + "-final.png", np.ascontiguousarray(terminal_image[:, :, ::-1])):
                error = error or RuntimeError("Could not save terminal frame")
    if error is None:
        try:
            verify_video(prefix.with_suffix(".mp4"), max_steps, cv2)
        except BaseException as exc:
            error = exc
            traceback.print_exc()
    if error is not None:
        row.update(status="failed", success=None, error=f"{type(error).__name__}: {error}")
    return row, error


def execute(args, report, config, stats):
    """Reachable only with --run. Never changes training inputs or original code."""
    root, output = Path(report["project_root"]), Path(report["output_dir"])
    claim_output(output)
    rows, error, env = [], None, None
    model_loaded, simulator_created, states_generated = False, False, False
    with (output / "run.log").open("x", encoding="utf-8") as log, contextlib.ExitStack() as stack:
        stack.enter_context(contextlib.redirect_stdout(Tee(sys.stdout, log)))
        stack.enter_context(contextlib.redirect_stderr(Tee(sys.stderr, log)))
        try:
            print("RUN_REQUESTED: three debug episodes; not formal evaluation", flush=True)
            new_json(output / "preflight.json", report)
            new_json(output / "eval_config.json", {
                "preflight": report, "model_config": config["model_config"],
                "input_assets": report["assets"], "protocol": report["protocol"],
                "status": "run_requested", "output_created": True,
                "task": TASK, "not_formal_evaluation": True,
                "decoder_behavior": "original first stacked decoder output; unchanged",
                "preprocessing": "RGB/255; ImageNet normalization inside ACTPolicy; train-only qpos/action stats",
                "success_rule": "max reward after actions 1..400 == 4; record final reward separately",
            })
            os.environ.setdefault("MUJOCO_GL", report["render_backend"])
            os.environ.setdefault("PYOPENGL_PLATFORM", report["render_backend"])
            os.environ.setdefault("MPLBACKEND", "Agg")
            import numpy as np
            # Save all poses before constructing the model; independent from global RNG.
            rng = np.random.default_rng(args.initial_state_seed)
            positions = rng.uniform([0.0, 0.4, 0.05], [0.2, 0.6, 0.05], size=(args.episodes, 3))
            states = [{"episode_id": i, "box_pose": position.tolist() + [1.0, 0.0, 0.0, 0.0]}
                      for i, position in enumerate(positions)]
            new_json(output / "initial_states.json", {
                "purpose": "reserved_debug_states_exclude_from_formal_test", "seed": args.initial_state_seed,
                "generator": "numpy.default_rng/PCG64", "episodes": states,
            })
            states_generated = True
            import torch
            import cv2
            require(torch.cuda.is_available(), "CUDA unavailable; no automatic CPU fallback")
            require(torch.hub.get_dir() == str(Path(report["backbone_cache"]["path"]).parents[1]),
                    "Runtime torch hub path differs from checked cache")
            torch.manual_seed(args.policy_seed)
            np.random.seed(args.policy_seed)
            random.seed(args.policy_seed)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            new_json(output / "environment_snapshot.json", {
                "python": sys.version, "executable": sys.executable,
                "gpu": torch.cuda.get_device_name(0), "cuda_runtime": torch.version.cuda,
                "packages": {**{name: importlib.metadata.version(name) for name in
                               ["torch", "torchvision", "numpy", "mujoco", "dm_control"]},
                             "opencv": cv2.__version__},
                "MUJOCO_GL": os.environ["MUJOCO_GL"], "PYOPENGL_PLATFORM": os.environ["PYOPENGL_PLATFORM"],
                "tf32_matmul": False, "tf32_cudnn": False,
            })
            policy = build_policy(root, config, Path(report["assets"]["policy_best.ckpt"]["path"]),
                                  args.policy_seed, torch)
            model_loaded = True
            import sim_env
            require(Path(sim_env.__file__).resolve() == (root / "act/sim_env.py").resolve(),
                    "Imported sim_env does not come from this project's act/")
            env = sim_env.make_sim_env(TASK)
            simulator_created = True
            with (output / "episodes.csv").open("x", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=EPISODE_FIELDS)
                writer.writeheader()
                handle.flush()
                for state in states:
                    row, error = run_episode(state["episode_id"], state["box_pose"], env, policy, stats,
                                             output, args.max_steps, torch, np, cv2)
                    rows.append(row)
                    writer.writerow(row)
                    handle.flush()
                    print(json.dumps(row, ensure_ascii=False), flush=True)
                    if error is not None:
                        break  # Keep the failed attempt, do not silently replace or retry it.
        except BaseException as exc:
            error = exc
            traceback.print_exc()
        finally:
            if env is not None:
                try:
                    release_environment(env)
                except Exception as exc:
                    error = error or exc
                    traceback.print_exc()
            completed = sum(row["status"] == "completed" for row in rows)
            successes = sum(row["status"] == "completed" and row["success"] for row in rows)
            input_identity_ok = all(digest(Path(item["path"])) == item["sha256"]
                                    for item in report["assets"].values())
            if not input_identity_ok:
                error = error or RuntimeError("Input asset identity changed during debug run")
            all_completed = error is None and completed == args.episodes
            new_json(output / "debug_summary.json", {
                "status": "completed" if all_completed else "failed_or_interrupted",
                "not_formal_evaluation": True, "requested_episodes": args.episodes,
                "attempted_episodes": len(rows), "completed_episodes": completed,
                "failed_episodes": len(rows) - completed, "not_attempted_episodes": args.episodes - len(rows),
                "successes_among_completed": successes,
                "debug_success_rate": successes / args.episodes if all_completed else None,
                "task_success_rate": None, "error": None if error is None else f"{type(error).__name__}: {error}",
                "input_files_unchanged": input_identity_ok,
                "model_loaded": model_loaded, "simulator_created": simulator_created,
                "initial_states_generated": states_generated,
            })
            print(f"DEBUG {'COMPLETED' if all_completed else 'FAILED/INTERRUPTED'}: {completed}/{args.episodes} complete")
    with (output / "manifest.json").open("x", encoding="utf-8") as handle:
        json.dump({"purpose": "debug_only", "artifacts_sha256": {
            path.name: digest(path) for path in sorted(output.iterdir())
            if path.is_file() and path.name != "manifest.json"}}, handle, indent=2)
        handle.write("\n")
    return 0 if all_completed else (130 if isinstance(error, KeyboardInterrupt) else 1)


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        report, config, stats = preflight(args)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if not args.run:
            print("CHECK_ONLY: no model import/load, forward, simulator, initial states, or output directory created.")
            return 0
        return execute(args, report, config, stats)
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
