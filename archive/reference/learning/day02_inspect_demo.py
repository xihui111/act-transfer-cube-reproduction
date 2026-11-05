"""Read-only numeric audit, frame extraction, and video export for one ACT demo.

Run from /home/xihui/ACT-2 using the existing act environment.
All generated files go into a NEW output directory; the HDF5 stays read-only.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import cv2
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from constants import DT, SIM_TASK_CONFIGS


def sha256(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def save_contact_sheet(images, indices, dt, destination, columns):
    rows = (len(indices) + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, figsize=(5 * columns, 3.9 * rows), squeeze=False)
    for axis in axes.flat:
        axis.axis("off")
    for axis, index in zip(axes.flat, indices):
        axis.imshow(images[index])  # HDF5 stores RGB; matplotlib expects RGB.
        axis.set_title(f"Frame {index} | t = {index * dt:.2f} s")
    figure.tight_layout()
    figure.savefig(destination, dpi=140, bbox_inches="tight")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.input.resolve(strict=True)
    output = args.output.resolve()
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required; no packages are installed by this script")
    # exist_ok=False stops a second run from overwriting existing results.
    output.mkdir(parents=True, exist_ok=False)
    original_sha256 = sha256(source)
    report = {"input": str(source), "input_sha256": original_sha256,
              "input_size_bytes": source.stat().st_size, "dt_seconds": DT,
              "numeric": {}, "visual_review": "pending", "strict_reward_audit": "pending"}

    with h5py.File(source, "r") as root:
        assert bool(root.attrs["sim"]), "Expected simulation data"
        images = root["observations/images/top"]
        n, height, width, channels = images.shape
        expected_n = SIM_TASK_CONFIGS["sim_transfer_cube_scripted"]["episode_len"]
        assert (n, height, width, channels) == (expected_n, 480, 640, 3)
        assert images.dtype == np.uint8
        for name in ["observations/qpos", "observations/qvel", "action"]:
            values = root[name][:]  # These arrays are small: 400 x 14 numbers each.
            checks = {"shape": list(values.shape), "dtype": str(values.dtype),
                      "all_finite": bool(np.isfinite(values).all()),
                      "nan_count": int(np.isnan(values).sum()),
                      "inf_count": int(np.isinf(values).sum())}
            report["numeric"][name] = checks
            assert values.shape == (n, 14) and values.dtype == np.float32
            assert checks["all_finite"], f"Non-finite values in {name}"
        report["qpos_at_100"] = root["observations/qpos"][100].tolist()
        report["action_at_100"] = root["action"][100].tolist()
        report["images"] = {"shape": list(images.shape), "dtype": str(images.dtype)}
        selected = [0, n // 2, n - 1]
        report["selected_frames"] = []
        for index in selected:
            rgb = images[index]
            destination = output / f"frame_{index:03d}.png"
            # OpenCV's image writer expects BGR; PNG itself preserves the RGB colors.
            assert cv2.imwrite(str(destination), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            decoded = cv2.cvtColor(cv2.imread(str(destination)), cv2.COLOR_BGR2RGB)
            assert np.array_equal(decoded, rgb), "PNG did not preserve original pixels"
            report["selected_frames"].append({"index": index, "time_seconds": index * DT,
                "path": destination.name, "sha256": sha256(destination),
                "pixel_range": [int(rgb.min()), int(rgb.max())]})
        save_contact_sheet(images, selected, DT, output / "frames_overview.png", columns=3)
        timeline = np.linspace(0, n - 1, 12, dtype=int).tolist()
        save_contact_sheet(images, timeline, DT, output / "timeline.png", columns=4)

        fps = 1.0 / DT
        video = output / "episode_0_top.mp4"
        command = [ffmpeg, "-hide_banner", "-loglevel", "warning", "-n",
            "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
            "-framerate", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
            "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(video)]
        report["video_encode_command"] = command
        with (output / "ffmpeg.log").open("xb") as encoding_log:
            process = subprocess.Popen(command, stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL, stderr=encoding_log)
            try:
                for index in range(n):
                    process.stdin.write(np.ascontiguousarray(images[index]).tobytes())
            finally:
                process.stdin.close()
                return_code = process.wait()
        assert return_code == 0, "Video encoding failed; inspect ffmpeg.log"

    # Read every encoded frame back, rather than trusting an output filename.
    capture = cv2.VideoCapture(str(video))
    assert capture.isOpened(), "Encoded video cannot be opened"
    decoded_fps = capture.get(cv2.CAP_PROP_FPS)
    decoded_count = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        assert frame.shape == (height, width, 3)
        decoded_count += 1
    capture.release()
    assert decoded_count == n, f"Expected {n} frames, decoded {decoded_count}"
    assert abs(decoded_fps - fps) < 1e-6
    assert sha256(source) == original_sha256, "Source HDF5 changed during inspection"
    report["numeric_audit_passed"] = True
    report["source_unchanged"] = True
    report["png_pixel_roundtrip_passed"] = True
    report["script_sha256"] = sha256(Path(__file__))
    report["video"] = {"path": video.name, "codec": "H.264/libx264", "pixel_format": "yuv420p",
        "fps": decoded_fps, "decoded_frames": decoded_count, "duration_seconds": decoded_count / decoded_fps,
        "width": width, "height": height, "size_bytes": video.stat().st_size,
        "sha256": sha256(video), "all_frames_decoded": True, "human_playback_confirmed": False}
    with (output / "audit.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print("Numeric audit: PASS; source HDF5 unchanged")
    print("Selected frames:", selected)
    print(f"Video: {decoded_count} frames, {decoded_fps:g} FPS, {decoded_count / decoded_fps:g} seconds")
    print("Saved to:", output)


if __name__ == "__main__":
    main()
