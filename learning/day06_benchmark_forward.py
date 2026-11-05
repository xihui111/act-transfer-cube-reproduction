#!/usr/bin/env python3
"""Prepare a shared ACT forward microbenchmark; only explicit --run loads Torch or measures time."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys
import numpy as np
import day05_formal_common as common

RUN = 'outputs/EVAL-D5-TRAINED-CHUNK-100-v1'
C3_SHA = '8d0efb27cfaa2a509c6f81385bb53a225e65ba8771363339fbebd55623663f56'

def latency_stats(values):
    values = np.asarray(values, dtype=np.float64)
    common.require(values.ndim == 1 and len(values) > 0 and np.isfinite(values).all() and (values > 0).all(), 'Expected positive finite latency samples')
    return {name: float(value) for name, value in [('median_ms', np.median(values)),
        ('p95_ms', np.percentile(values, 95, method='linear')), ('mean_ms', values.mean()), ('min_ms', values.min()), ('max_ms', values.max())]}

def measure_backend(backend, warmup, samples, now_ns, state):
    """Shared loop; injected fake backend/clock exercise this without actual inference/timing."""
    for _ in range(warmup):
        state['warmup_attempted'] += 1
        backend.forward()
        state['warmup_completed'] += 1
    backend.sync()
    backend.validate_last()
    for _ in range(samples):
        backend.sync()
        start = now_ns()
        state['measured_attempted'] += 1
        backend.forward()
        backend.sync()
        stop = now_ns()
        value = (stop - start) / 1e6
        common.require(math.isfinite(value) and value > 0, 'Nonpositive/nonfinite measurement')
        state['latencies_ms'].append(value)
    backend.validate_last()

def preflight(args):
    common.require(type(args.warmup) is int and args.warmup >= 20 and type(args.samples) is int and args.samples >= 100, 'At least20 warmup and100 measured calls required')
    root = args.project_root.resolve(strict=True)
    bundle, config, stats = common.asset_bundle(root, root / 'outputs/outputs/outputs/EXP-001')
    target = common.new_output(root, args.output_dir, 'BENCH-D6-FORWARD-')
    audit_path = root / 'outputs/ANALYSIS-D5-C3-v1/audit.json'
    common.require(common.digest(audit_path) == C3_SHA, 'Day5 input audit changed')
    accepted = common.read_json(audit_path)['input_run_files_sha256']['trained_best']
    run = root / RUN
    sources = [run / name for name in ['episode_000.mp4', 'episode_000.npz', 'environment_snapshot.json']]
    for path in sources: common.require(common.digest(path) == accepted[path.name], 'Benchmark source changed')
    import cv2  # Offline decode only. No simulator, render context, Torch or CUDA.
    capture = cv2.VideoCapture(str(run / 'episode_000.mp4'))
    try: ok, bgr = capture.read()
    finally: capture.release()
    common.require(ok and bgr.shape == (480, 640, 3), 'Invalid saved first frame')
    rgb = np.ascontiguousarray(bgr[:, :, ::-1])
    with np.load(run / 'episode_000.npz', allow_pickle=False) as data: qpos = data['qpos'][0].copy()
    image = np.ascontiguousarray(common.debug.image_to_batch(rgb, np))
    normalized = common.debug.normalize_qpos(qpos, stats, np)[None]
    common.require(image.shape == (1, 1, 3, 480, 640) and normalized.shape == (1, 14), 'Wrong prepared input shape')
    protected = {str(path): common.digest(path) for path in sources + [audit_path, Path(__file__)]}
    protected.update({v['path']: v['sha256'] for v in bundle['assets'].values()})
    protected.update({str(root / 'learning' / name): value for name, value in bundle['tool_sha256'].items()})
    protected[bundle['backbone_cache']['path']] = bundle['backbone_cache']['sha256']
    protected.update({str(root / 'act' / name): value for name, value in config['source']['source_hashes'].items()})
    contract = {'warmup_calls': args.warmup, 'measured_calls': args.samples, 'batch_size': 1,
        'input_image_shape': list(image.shape), 'input_qpos_shape': list(normalized.shape),
        'prediction_shape': [1, 100, 14], 'dtype': 'float32', 'tf32_matmul': False, 'tf32_cudnn': False,
        'inference': 'ACTPolicy.eval; inference_mode; latent z=0; no optimizer',
        'timer': 'perf_counter_ns; CUDA synchronize immediately before start and before stop',
        'scope_includes': ['ACTPolicy call including internal ImageNet normalization', 'Python dispatch', 'waiting for CUDA completion'],
        'scope_excludes': ['model load', 'video decode', 'external preprocessing', 'host/device input copies',
            'output CPU copy', 'NumPy temporal aggregation', 'action denormalization', 'simulator', 'rendering', 'file writes'],
        'input_provenance': 'One fixed first decoded MP4 frame (lossy) and pre-action qpos from accepted chunk episode000; microbenchmark input, not original RGB bitwise replay',
        'single_shared_forward_for_both_modes': True,
        'projections': '4*median and400*median are estimated forward-only budgets, not measured episode walltime or episode p95'}
    import hashlib
    report = {'status': 'DAY6_BENCH_CHECK_PASSED', 'output_dir': str(target), 'output_created': False,
        'project_root': str(root), 'contract': contract, 'checkpoint': bundle['assets']['policy_best.ckpt'],
        'input_decoded_rgb_sha256': hashlib.sha256(rgb.tobytes()).hexdigest(),
        'input_image_batch_sha256': hashlib.sha256(image.tobytes()).hexdigest(),
        'input_normalized_qpos_sha256': hashlib.sha256(normalized.tobytes()).hexdigest(),
        'reference_environment': common.read_json(run / 'environment_snapshot.json'),
        'environment': common.environment_snapshot(), 'protected_files_sha256': protected,
        'model_imported_or_loaded': False, 'checkpoint_tensor_loading': False, 'forward_executed': False,
        'cuda_runtime_checked': False, 'simulator_created': False, 'rollouts_executed': 0,
        'warmup_executed': 0, 'timing_measured': False, 'latency_ms': None}
    return report, config, (image, normalized)

def real_backend(report, config, inputs):
    import torch  # Reached only by explicit --run, never preflight or result inspection.
    root = Path(report['project_root'])
    common.require(torch.cuda.is_available(), 'CUDA required; no CPU fallback')
    common.require(torch.cuda.get_device_name(0) == report['reference_environment']['gpu'], 'Different GPU from the reference run')
    common.seed_cpu(torch)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    policy = common.construct_cpu_policy(root, config, torch)
    weights = torch.load(report['checkpoint']['path'], map_location='cpu', weights_only=True)
    common.require(all(torch.is_tensor(v) and bool(torch.isfinite(v).all()) for v in weights.values()), 'Invalid checkpoint tensors')
    policy.load_state_dict(weights, strict=True)
    del weights
    policy.cuda().eval()
    image = torch.from_numpy(inputs[0]).cuda()
    qpos = torch.from_numpy(inputs[1]).cuda()
    class Backend:
        def __init__(self):
            self.last = None
            self.context = torch.inference_mode()
            self.context.__enter__()
            self.environment = {**common.environment_snapshot(), 'gpu': torch.cuda.get_device_name(0),
                'cuda_runtime': torch.version.cuda, 'tf32_matmul': False, 'tf32_cudnn': False}
        def forward(self): self.last = policy(qpos, image)
        def sync(self): torch.cuda.synchronize()
        def validate_last(self):
            common.require(tuple(self.last.shape) == (1, 100, 14) and self.last.dtype == torch.float32 and bool(torch.isfinite(self.last).all()), 'Invalid policy prediction')
        def close(self):
            try: torch.cuda.synchronize()
            finally: self.context.__exit__(None, None, None)
    return Backend()

def execute(report, config, inputs, backend_factory=real_backend, now_ns=None):
    """Complete success/error finalization is tested with fake backend and fake clock."""
    output = Path(report['output_dir'])
    common.require(not output.exists() and not output.is_symlink(), 'Output exists')
    output.mkdir(exist_ok=False)
    common.new_json(output / 'preflight.json', report)
    common.new_json(output / 'config_resolved.json', report['contract'])
    state = {'warmup_attempted': 0, 'warmup_completed': 0, 'measured_attempted': 0, 'latencies_ms': []}
    backend, error, inputs_ok, predictions_ok = None, None, False, False
    with (output / 'run.log').open('x') as log:
        def event(message):
            log.write(message + '\n'); log.flush(); print(message, flush=True)
        try:
            event('DAY6_BENCH_RUN_REQUESTED: shared ACT forward; no simulator or rollouts')
            backend = backend_factory(report, config, inputs)
            common.new_json(output / 'environment_snapshot.json', backend.environment)
            if now_ns is None:
                from time import perf_counter_ns
                now_ns = perf_counter_ns
            measure_backend(backend, report['contract']['warmup_calls'], report['contract']['measured_calls'], now_ns, state)
            predictions_ok = True
        except BaseException as exc:
            error = exc
        finally:
            if backend is not None:
                try: backend.close()
                except BaseException as exc: error = error or exc
            try:
                inputs_ok = all(common.digest(Path(name)) == value for name, value in report['protected_files_sha256'].items())
                common.require(inputs_ok, 'Protected files changed during benchmark')
            except BaseException as exc: error = error or exc
            completed = error is None and len(state['latencies_ms']) == report['contract']['measured_calls']
            statistics = latency_stats(state['latencies_ms']) if completed else None
            summary = {'status': 'completed' if completed else 'failed_or_interrupted',
                'warmup_attempted': state['warmup_attempted'], 'warmup_completed': state['warmup_completed'],
                'measured_attempted': state['measured_attempted'], 'measured_completed': len(state['latencies_ms']),
                'policy_forward_calls_attempted': state['warmup_attempted'] + state['measured_attempted'],
                'latency': statistics, 'prediction_validated': predictions_ok, 'input_files_unchanged': inputs_ok,
                'timing_measured': bool(state['latencies_ms']), 'rollouts_executed': 0,
                'estimated_forward_only_episode_budget_ms': {mode: count * statistics['median_ms'] for mode, count in [('chunk4_queries', 4), ('temporal400_queries', 400)]} if completed else None,
                'measured_episode_walltime': False, 'error': None if error is None else f'{type(error).__name__}: {error}'}
            with (output / 'latency_samples.csv').open('x', newline='') as stream:
                writer = csv.writer(stream); writer.writerow(['sample_id', 'latency_ms'])
                writer.writerows(enumerate(state['latencies_ms']))
            common.new_json(output / 'summary.json', summary)
            event('DAY6_BENCH_COMPLETED' if completed else 'DAY6_BENCH_FAILED_OR_INTERRUPTED: ' + summary['error'])
    common.save_manifest(output, 'day6_independent_policy_forward_benchmark')
    return summary

def check_results(root, directory):
    directory = common.resolve(root, directory)
    names = ['preflight.json', 'config_resolved.json', 'environment_snapshot.json', 'latency_samples.csv', 'summary.json', 'run.log']
    common.verify_manifest(directory, 'day6_independent_policy_forward_benchmark', names)
    report, summary = common.read_json(directory / 'preflight.json'), common.read_json(directory / 'summary.json')
    contract = common.read_json(directory / 'config_resolved.json')
    common.require(contract == report['contract'], 'Benchmark contract changed')
    common.require(summary['status'] == 'completed' and summary['error'] is None, 'Incomplete benchmark')
    warmup, samples = contract['warmup_calls'], contract['measured_calls']
    common.require(summary['warmup_attempted'] == summary['warmup_completed'] == warmup >= 20 and summary['measured_attempted'] == summary['measured_completed'] == samples >= 100, 'Wrong call counts')
    common.require(summary['policy_forward_calls_attempted'] == warmup + samples and summary['prediction_validated'] is True and summary['input_files_unchanged'] is True, 'Runtime/input checks failed')
    common.require(summary['timing_measured'] is True and summary['rollouts_executed'] == 0 and summary['measured_episode_walltime'] is False, 'Wrong measurement scope')
    with (directory / 'latency_samples.csv').open(newline='') as stream: rows = list(csv.DictReader(stream))
    common.require([r['sample_id'] for r in rows] == [str(i) for i in range(samples)], 'Wrong sample IDs')
    expected = latency_stats([float(r['latency_ms']) for r in rows])
    common.require(expected == summary['latency'], 'Latency summary mismatch')
    for name, value in report['protected_files_sha256'].items(): common.require(common.digest(Path(name)) == value, 'Protected input changed')
    common.require(summary['estimated_forward_only_episode_budget_ms'] == {mode: count * expected['median_ms'] for mode, count in [('chunk4_queries', 4), ('temporal400_queries', 400)]}, 'Wrong projection')
    return {'status': 'DAY6_BENCH_RESULTS_CHECK_PASSED', 'warmup_completed': warmup, 'measured_completed': samples,
        'latency': expected, 'new_forward_calls_by_checker': 0, 'new_rollouts_executed': 0}

def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[1])
    result.add_argument('--output-dir', type=Path, default=Path('outputs/BENCH-D6-FORWARD-v1'))
    result.add_argument('--warmup', type=int, default=20)
    result.add_argument('--samples', type=int, default=100)
    modes = result.add_mutually_exclusive_group()
    modes.add_argument('--check-only', action='store_true')
    modes.add_argument('--run', action='store_true')
    modes.add_argument('--check-results', type=Path)
    return result

def main():
    args = parser().parse_args()
    try:
        if args.check_results:
            print(json.dumps(check_results(args.project_root.resolve(strict=True), args.check_results), indent=2)); return 0
        report, config, inputs = preflight(args)
        if not args.run:
            print(json.dumps(report, indent=2)); print('CHECK_ONLY: offline input decode; no Torch/model/CUDA/warmup/timing/output creation/rollouts.'); return 0
        result = execute(report, config, inputs)
        print(json.dumps(result, indent=2)); return 0 if result['status'] == 'completed' else 1
    except Exception as exc:
        print(f'ERROR: {type(exc).__name__}: {exc}', file=sys.stderr); return 2

if __name__ == '__main__': raise SystemExit(main())
