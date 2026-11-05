"""Prepare an offline ACT migration snapshot; never connects to a cloud service."""
import argparse
import csv
import ctypes.util
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def query(command, timeout=40):
    try:
        p = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
        return {"exit_code": p.returncode, "stdout": p.stdout.strip(), "stderr": p.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"exit_code": None, "error": type(error).__name__}


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def archive(output, entries):
    expected = {}
    with tarfile.open(output, "x:gz", compresslevel=1) as target:
        for source, member in entries:
            assert source.is_file() and not source.is_symlink()
            assert not member.startswith("/") and ".." not in Path(member).parts
            target.add(source, arcname=member, recursive=False)
            expected[member] = sha256(source)
    # Inspect every packed file without extracting over the workspace.
    with tarfile.open(output, "r:gz") as source:
        actual = {}
        for member in source.getmembers():
            assert member.isfile() and member.name in expected
            checksum = hashlib.sha256()
            with source.extractfile(member) as stream:
                for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                    checksum.update(block)
            actual[member.name] = checksum.hexdigest()
    assert actual == expected, "Archive contents differ from source files"
    return {"file": output.name, "size_bytes": output.stat().st_size,
            "sha256": sha256(output), "members_sha256": expected,
            "member_count": len(expected), "all_members_verified": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.workspace.resolve(strict=True)
    output = args.output.resolve()
    assert root == Path("/home/xihui/ACT-2")
    output.mkdir(parents=True, exist_ok=False)
    commit = query(["git", "-C", str(root / "act"), "rev-parse", "HEAD"])
    status = query(["git", "-C", str(root / "act"), "status", "--porcelain"])
    assert commit["exit_code"] == 0 and status["stdout"] == "" and status["exit_code"] == 0
    source_files = subprocess.check_output(
        ["git", "-C", str(root / "act"), "ls-files", "-z"]
    ).decode().strip("\0").split("\0")
    versions = sorted(
        [{"name": d.metadata["Name"], "version": d.version} for d in metadata.distributions()],
        key=lambda row: row["name"].lower()
    )
    write_json(output / "installed_python_packages.json", versions)
    # Audit only: editable DETR and platform dependencies need a separate cloud recipe.
    with (output / "packages-audit-only.txt").open("x", encoding="utf-8") as stream:
        stream.write("# Installed versions for comparison; not a cloud installation script.\n")
        stream.writelines(f"{p['name']}=={p['version']}\n" for p in versions)
    conda_records = []
    for path in sorted((Path(sys.prefix) / "conda-meta").glob("*.json")):
        item = json.loads(path.read_text())
        conda_records.append({k: item.get(k) for k in ["name", "version", "build", "subdir"]})
    write_json(output / "conda_package_records.json", conda_records)
    import torch
    cuda = {"available": torch.cuda.is_available(), "torch_cuda_runtime": torch.version.cuda}
    if cuda["available"]:
        p = torch.cuda.get_device_properties(0)
        cuda.update(device_name=p.name, memory_bytes=p.total_memory,
                    compute_capability=[p.major, p.minor])
    site_packages = Path(sys.prefix) / f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"
    pth = site_packages / "act_source.pth"
    snapshot = {
        "review_date": "2026-10-30", "timezone": "Asia/Shanghai", "scope": "local snapshot; no cloud connection",
        "workspace": str(root), "python_executable": sys.executable, "python_version": sys.version,
        "python_prefix": sys.prefix, "os_release": Path("/etc/os-release").read_text(),
        "kernel": platform.release(), "machine": platform.machine(),
        "packages": {name: metadata.version(name) for name in
                     ["torch", "torchvision", "numpy", "mujoco", "dm_control", "h5py", "opencv-python", "matplotlib"]},
        "cuda": cuda, "driver": query(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]),
        "tools": {name: shutil.which(name) for name in ["git", "ssh", "scp", "sftp", "rsync", "tar", "ffmpeg"]},
        "osmesa_library": ctypes.util.find_library("OSMesa"),
        "pip_check": query([sys.executable, "-m", "pip", "check"]),
        "conda_version": query(["/home/xihui/miniforge3/bin/conda", "--version"]),
        "source_commit": commit["stdout"], "source_worktree_clean": True,
        "public_source_repository": "https://github.com/tonyzhaozh/act.git",
        "act_source_pth": pth.read_text() if pth.is_file() else None,
        "detr_source_expected": str(root / "act/detr"),
        "local_render_backend": "OSMesa; command-scoped variables, not a global shell setting",
        "cloud_render_backend": "EGL candidate; not verified on a cloud instance",
        "cloud_validation_complete": False,
        "installation_performed": False,
        "notes": ["nvidia-smi driver and torch.version.cuda describe different software layers",
                  "The upstream aloha conda_env.yaml differs from this verified act environment",
                  "No shell environment dump, SSH keys, credentials, or Conda installation directory included"]
    }
    write_json(output / "environment_snapshot.json", snapshot)
    shutil.copyfile(root / "requirements-act.txt", output / "requirements-act.copy.txt")
    git_bundle = output / "act-source.bundle"
    result = query(["git", "-C", str(root / "act"), "bundle", "create", str(git_bundle), "--all"])
    assert result["exit_code"] == 0, result
    verify = query(["git", "-C", str(root / "act"), "bundle", "verify", str(git_bundle)])
    assert verify["exit_code"] == 0, verify
    code_entries = [(root / "act" / rel, "ACT-2/act/" + rel) for rel in source_files]
    code_entries += [(p, "ACT-2/learning/" + p.name) for p in sorted((root / "learning").glob("*.py"))]
    code_entries += [(root / rel, "ACT-2/" + rel) for rel in ["README.md", "requirements-act.txt"]]
    code_entries += [(root / "docs" / rel, "ACT-2/docs/" + rel) for rel in
                     ["07-day02-timeseries-action-chunks.md", "08-day02-cloud-preparation.md"]]
    code_archive = archive(output / "act-code.tar.gz", code_entries)
    demo_path = root / "data/day02_demo_raw/episode_0.hdf5"
    demo_archive = archive(output / "one-demo.tar.gz", [(demo_path, "ACT-2/data/day02_demo_raw/episode_0.hdf5")])
    cached_weight = Path.home() / ".cache/torch/hub/checkpoints/resnet18-f37072fd.pth"
    weight_archive = None
    if cached_weight.is_file() and not cached_weight.is_symlink():
        weight_archive = archive(output / "resnet18-cache.tar.gz", [
            (cached_weight, "torch-cache/hub/checkpoints/" + cached_weight.name)
        ])
    write_json(output / "transfer_manifest.json", {
        "snapshot_id": "CLOUD-000-LOCAL-20261030", "prepared_on": "2026-10-30",
        "source_commit": commit["stdout"], "source_worktree_clean": True,
        "packages": [v for v in [code_archive, demo_archive, weight_archive] if v],
        "git_history_bundle": {"file": git_bundle.name, "sha256": sha256(git_bundle), "verified": True},
        "backbone_cache_available": weight_archive is not None,
        "backbone_cache_note": "Optional ImageNet backbone weights, not an ACT task checkpoint",
        "excluded": ["Conda environment directory", "SSH keys/credentials", "Day 1 teaching checkpoints",
                     "all outputs and caches except this explicitly selected backbone weight", ".git directory and hooks"],
        "doc_scope": "only lessons 07/08; canonical state/progress/handoff stay in local ACT-2/docs",
        "raw_demo_size_bytes": demo_path.stat().st_size,
        "raw_demo_sha256": sha256(demo_path), "raw_demo_count": 1,
        "cloud_transferred": False, "cloud_instance_created": False,
        "formal_50_episode_dataset_prepared": False,
        "restore_note": "act-code contains tracked files without .git; act-source.bundle preserves Git history separately"
    })
    write_json(output / "cloud_quote_to_fill.json", {
        "status": "template; no quote or instance verified", "provider": "zhixingyun",
        "instance_id": None, "image_id": None, "gpu_model": None, "gpu_memory_gib": None,
        "cpu_cores": None, "ram_gib": None, "free_disk_gib": None,
        "ssh_host": None, "ssh_port": None, "ssh_user": None,
        "persistent_mount_path": None, "disk_retention_rule": None,
        "full_running_price_cny_per_hour": None, "extra_disk_price": None,
        "retained_disk_price": None, "bandwidth_price": None, "billing_granularity": None,
        "minimum_charge": None, "auto_renew_enabled": None,
        "first_test_window_hours_planned": 2, "environment_stage_cap_cny": 40,
        "total_cap_cny": 400, "stop_new_exploration_at_recorded_cny": 300,
        "do_not_store_passwords_or_tokens": True
    })
    with (output / "cost_ledger_template.csv").open("x", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerow(["date", "experiment_id", "instance_id", "image_id", "gpu_model",
            "start_at_Asia_Shanghai", "end_at_Asia_Shanghai", "running_hours", "full_hourly_price_cny",
            "compute_cost_cny", "extra_disk_cost_cny", "retained_disk_cost_cny", "bandwidth_cost_cny",
            "other_cost_cny", "discount_or_refund_cny", "actual_total_cny", "cumulative_cny",
            "billing_state", "provider_bill_verified", "evidence_path"])
    readme = """Offline migration preparation only. No cloud connection or rental occurred.
environment_snapshot.json records the known local software, driver and source versions.
packages-audit-only.txt is for comparison, NOT an installation command.
act-code.tar.gz contains tracked source, learning scripts and lessons 07/08, without .git.
act-source.bundle preserves the source Git history separately; bundle verification passed.
one-demo.tar.gz contains ONE raw teaching episode, not the planned formal dataset.
resnet18-cache.tar.gz, when present, contains optional ImageNet backbone weights only.
Unpack weights under a verified persistent directory and set TORCH_HOME to its torch-cache child.
Keep source/data packages separate so later code changes do not require reuploading data.
Transfer into a new staging directory; run sha256sum -c SHA256SUMS there before unpacking.
Archives were read back and every member hash was checked without overwriting any source.
Cloud mount paths, quote, retention rules and hardware remain unverified. Fill the quote template later.
Do not copy local act_source.pth absolute paths blindly to the cloud; register actual cloud paths there.
No Conda directory, private keys, shell configuration or account credentials are included.
"""
    with (output / "README.txt").open("x", encoding="utf-8") as stream:
        stream.write(readme)
    with (output / "SHA256SUMS").open("x", encoding="utf-8") as stream:
        for p in sorted(output.iterdir()):
            if p.is_file() and p.name != "SHA256SUMS":
                stream.write(f"{sha256(p)}  {p.name}\n")
    check = subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=output, capture_output=True, text=True)
    assert check.returncode == 0, check.stdout + check.stderr
    assert sha256(demo_path) == demo_archive["members_sha256"]["ACT-2/data/day02_demo_raw/episode_0.hdf5"]
    assert query(["git", "-C", str(root / "act"), "status", "--porcelain"])["stdout"] == ""
    print(json.dumps({"output": str(output), "packages": [
        {"file": v["file"], "size_bytes": v["size_bytes"], "verified": True}
        for v in [code_archive, demo_archive, weight_archive] if v],
        "cuda_available": cuda["available"], "pip_check_exit_code": snapshot["pip_check"]["exit_code"],
        "checksum_check": "passed", "cloud_connected": False, "installation_performed": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
