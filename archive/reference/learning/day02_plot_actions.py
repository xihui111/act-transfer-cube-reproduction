"""Plot ACT demonstration states/commands and verify action-block pairing.

Read-only source data. Create a NEW output directory on every run.
No model training, GPU operation, or fitted normalization statistics.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from constants import DT
from utils import EpisodicDataset


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def make_action_block(actions, start, length):
    # Each row is a 14-dimensional absolute target command.
    assert 0 <= start < len(actions) and length > 0
    valid = min(length, len(actions) - start)
    targets = np.zeros((length, actions.shape[1]), dtype=np.float32)
    targets[:valid] = actions[start:start + valid]
    is_pad = np.ones(length, dtype=bool)
    is_pad[:valid] = False
    source_indices = np.full(length, -1, dtype=np.int64)
    source_indices[:valid] = np.arange(start, start + valid)
    return targets, is_pad, source_indices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.input.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    original_sha = sha256(source)
    with h5py.File(source, "r") as root:
        assert bool(root.attrs["sim"])
        qpos = root["observations/qpos"][:]
        actions = root["action"][:]
        assert qpos.shape == actions.shape == (400, 14)
        assert np.isfinite(qpos).all() and np.isfinite(actions).all()
        observation_images = {t: root["observations/images/top"][t] for t in [100, 395]}
    n = len(actions)
    time = np.arange(n) * DT
    dimensions = [(6, "Left gripper", "Normalized opening"),
                  (13, "Right gripper", "Normalized opening"),
                  (1, "Left shoulder", "Angle (rad)"),
                  (8, "Right shoulder", "Angle (rad)")]
    colors = {"qpos": "#1769AA", "action": "#CC6600"}
    figure, axes = plt.subplots(2, 2, figsize=(12.6, 8), sharex=True)
    for axis, (dim, label, units) in zip(axes.flat, dimensions):
        axis.plot(time, qpos[:, dim], color=colors["qpos"], linewidth=1.7, label="qpos: measured state")
        axis.plot(time, actions[:, dim], color=colors["action"], linewidth=1.7,
                  linestyle="--", label="action: target command")
        axis.axvspan(100 * DT, 110 * DT, color="#409B8A", alpha=0.12)
        axis.axvline(4.0, color="0.55", linewidth=0.8, linestyle=":")
        axis.set(title=f"{label} | dimension {dim}", ylabel=units, xlabel="Simulation time (s)")
        axis.set_xlim(0, 8)
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8, loc="best")
    figure.suptitle("One expert demonstration: measured states and target commands", fontsize=14)
    figure.tight_layout()
    for suffix in ["png", "svg"]:
        figure.savefig(output / f"qpos_action_timeseries.{suffix}", dpi=160)
    plt.close(figure)

    # Identity statistics isolate index/padding checks; they are NOT training statistics.
    identity = {"qpos_mean": np.zeros(14, dtype=np.float32),
                "qpos_std": np.ones(14, dtype=np.float32),
                "action_mean": np.zeros(14, dtype=np.float32),
                "action_std": np.ones(14, dtype=np.float32)}
    episode_id = int(source.stem.split("_")[-1])
    examples = []
    figure, axes = plt.subplots(2, 2, figsize=(13, 7.4), gridspec_kw={"width_ratios": [1.05, 1.6]})
    rows = []
    for row, start in enumerate([100, 395]):
        length = 10
        block, is_pad, indices = make_action_block(actions, start, length)
        # Force the random start only within this context; leave upstream files untouched.
        with patch("utils.np.random.choice", return_value=start):
            dataset = EpisodicDataset([episode_id], str(source.parent), ["top"], identity)
            image_tensor, state_tensor, action_tensor, mask_tensor = dataset[0]
        assert np.array_equal(state_tensor.numpy(), qpos[start])
        assert np.array_equal(action_tensor[:length].numpy(), block)
        assert np.array_equal(mask_tensor[:length].numpy(), is_pad)
        expected_image = observation_images[start].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        assert np.allclose(image_tensor.numpy(), expected_image, atol=1e-7)
        valid = int((~is_pad).sum())
        np.savez_compressed(output / f"sample_t{start}_K{length}.npz",
            image_rgb=observation_images[start], qpos=qpos[start], actions=block,
            is_pad=is_pad, source_action_indices=indices)
        examples.append({"start_index": start, "time_seconds": start * DT,
            "K": length, "observation_image_index": start, "observation_qpos_index": start,
            "source_action_indices": indices.tolist(), "valid_actions": valid,
            "padding_actions": int(is_pad.sum()), "is_pad": is_pad.tolist(),
            "official_loader_matches": True, "normalization_for_check": "identity only; no fitted statistics",
            "sample_shapes_after_loader": {"image": list(image_tensor.shape),
                "qpos": list(state_tensor.shape), "full_actions": list(action_tensor.shape),
                "K_actions": list(action_tensor[:length].shape), "K_is_pad": list(mask_tensor[:length].shape)},
            "raw_action_block": block.tolist()})
        axes[row, 0].imshow(observation_images[start])
        axes[row, 0].axis("off")
        axes[row, 0].set_title(f"Current observation: image[{start}] + qpos[{start}]\nt = {start * DT:.2f} s")
        axis = axes[row, 1]
        offsets = np.arange(valid)
        axis.plot(offsets, block[:valid, 6], "o-", color="#1769AA", label="Left gripper target")
        axis.plot(offsets, block[:valid, 13], "s--", color="#CC6600", label="Right gripper target")
        if valid < length:
            axis.axvspan(valid - 0.5, length - 0.5, color="0.9")
            axis.text((valid + length - 1) / 2, 0.5, "PAD\nis_pad = True", ha="center", va="center", color="0.35")
        axis.set(title=f"Target action block: K={length}, valid={valid}, pad={length - valid}",
            xlabel="Block offset j: target is action[t + j]", ylabel="Gripper command",
            xlim=(-0.4, length - 0.5), ylim=(-0.08, 1.08))
        axis.set_xticks(range(length))
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8, loc="best")
        for j in range(length):
            rows.append({"observation_index": start, "observation_time_s": start * DT,
                "block_offset": j, "source_action_index": int(indices[j]) if not is_pad[j] else "",
                "source_action_time_s": float(indices[j] * DT) if not is_pad[j] else "",
                "is_pad": bool(is_pad[j]), "left_gripper_raw_target": float(block[j, 6]),
                "right_gripper_raw_target": float(block[j, 13])})
    figure.suptitle("Current observation paired with expert actions from the SAME index onward\nOnly two of 14 target dimensions are drawn", fontsize=13)
    figure.tight_layout()
    for suffix in ["png", "svg"]:
        figure.savefig(output / f"observation_action_blocks.{suffix}", dpi=150)
    plt.close(figure)
    with (output / "action_block_mapping.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    with (output / "timeseries.csv").open("x", newline="", encoding="utf-8") as stream:
        header = ["index", "time_s"]
        for dim, _, _ in dimensions:
            header.extend([f"qpos_dim{dim}", f"action_dim{dim}"])
        writer = csv.writer(stream); writer.writerow(header)
        for i in range(n):
            values = [i, float(time[i])]
            for dim, _, _ in dimensions:
                values.extend([float(qpos[i, dim]), float(actions[i, dim])])
            writer.writerow(values)
    assert sha256(source) == original_sha, "Source changed"
    report = {"source": str(source), "source_sha256": original_sha, "source_unchanged": True,
        "script_sha256": sha256(Path(__file__)), "dt_seconds": DT, "steps": n,
        "plotted_dimensions": [{"index": d, "label": label, "unit": unit} for d, label, unit in dimensions],
        "event_rows": [{"index": i, "time_s": i * DT, "left_gripper_qpos": float(qpos[i,6]),
            "left_gripper_action": float(actions[i,6]), "right_gripper_qpos": float(qpos[i,13]),
            "right_gripper_action": float(actions[i,13])} for i in [0,100,150,170,200,250,300,310,350,395,399]],
        "examples": examples, "official_loader_checks_passed": True,
        "notes": ["K=10 is a teaching example, not a frozen formal configuration",
            "Identity statistics only validate data indexing; formal normalization must use training episodes",
            "qpos minus command is not ACT prediction loss or a measured latency",
            "Raw zero padding is masked; after non-identity normalization its values need not remain zero",
            "Upstream masked L1 averages over the full tensor, not only valid elements",
            "No model optimization, forward pass, GPU operation, or cloud resource use"]}
    with (output / "audit.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2); stream.write("\n")
    print("Curves: left/right gripper (6/13), left/right shoulder (1/8)")
    print("Official EpisodicDataset: current image/state, action block and padding checks PASS")
    for example in examples:
        print(f"t={example['start_index']}, K=10: valid={example['valid_actions']}, pad={example['padding_actions']}, indices={example['source_action_indices']}")
    print("Saved to:", output)


if __name__ == "__main__":
    main()
