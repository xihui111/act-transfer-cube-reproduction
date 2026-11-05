#!/usr/bin/env python3
"""Read existing Day6 temporal results and reconstruct actions; never runs a model or simulator."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import pickle
import sys
import numpy as np

CONDITION = 'trained_best_temporal_agg'
CHECKPOINT_SHA = '37b92778dc3b607b8327c4c416b484d1ca3b800781c5d1cd151abc81d6fe8e6c'
STATES_SHA = 'ef2c9bdd1e1c3fb4760341fa8791b6b759d2ca3c6e3fc39c0c8378f5273de53a'
PROTOCOL_SHA = '7ee8cf1e2fa9b22a7467c5dd2b11f90498367e0bdb201b2647aa33795d23b769'
KNOWN_FINALIZATION_ERROR = "AttributeError: 'str' object has no attribute 'open'"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(path.read_text())


def wilson(successes):
    z, n, p = 1.959963984540054, 100, successes / 100
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return [max(0., center - radius), min(1., center + radius)]


def check_summary(summary):
    require(summary.get('status') == 'completed', f"Incomplete run: {summary.get('error')}")
    require(summary.get('condition') == CONDITION and summary.get('mode') == 'temporal_agg', 'Wrong condition/mode')
    require(all(type(summary.get(key)) is int and summary[key] == 100 for key in
                ['requested_episodes', 'attempted_episodes', 'completed_episodes', 'recorded_rows']), 'Exactly100 complete rows required')
    require(summary.get('failed_episodes') == summary.get('not_attempted_episodes') == 0, 'Technical failure/unattempted rows present')
    require(summary.get('control_steps') == summary.get('model_calls') == 40000, 'Expected40000 steps and model calls')
    require(summary.get('error') is None and all(summary.get(key) is True for key in
                ['input_files_unchanged', 'model_loaded', 'simulator_created']), 'Runtime/input integrity failed')
    require(summary.get('baseline_reexecuted') is False and summary.get('timing_measured') is False, 'Unexpected baseline rerun/timing claim')
    require(summary.get('initial_states_sha256') == STATES_SHA and summary.get('day6_protocol_sha256') == PROTOCOL_SHA, 'Frozen states/method mismatch')
    require(summary.get('checkpoint', {}).get('sha256') == CHECKPOINT_SHA, 'Wrong checkpoint')
    successes = summary.get('successes_among_completed')
    require(type(successes) is int and 0 <= successes <= 100, 'Invalid success numerator')
    require(summary.get('task_success_rate') == successes / 100, 'Success-rate mismatch')
    require(np.allclose(summary.get('wilson_95_interval'), wilson(successes), rtol=0, atol=1e-12), 'Wilson interval mismatch')


def finalization_audit_view(original):
    """Validate the narrowly identified failure; never edit or silently pass the raw summary.

    This view alone accepts no results. inspect() still verifies every frozen input,
    result hash, reset, trajectory and independently reconstructed aggregation step.
    """
    require(original.get('status') == 'failed_or_interrupted', 'Recovery requires the original failed status')
    require(original.get('error') == KNOWN_FINALIZATION_ERROR, 'Unrecognized error; recovery forbidden')
    require(original.get('task_success_rate') is None and original.get('wilson_95_interval') is None,
            'Expected original withheld metrics')
    successes = original.get('successes_among_completed')
    require(type(successes) is int and 0 <= successes <= 100, 'Invalid recovery numerator')
    view = dict(original)
    view.update(status='completed', error=None, task_success_rate=successes / 100,
                wilson_95_interval=wilson(successes))
    check_summary(view)
    return view


class StatsUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        allowed = {('numpy', 'ndarray'): np.ndarray, ('numpy', 'dtype'): np.dtype,
                   ('numpy.core.multiarray', '_reconstruct'): np.core.multiarray._reconstruct}
        require((module, name) in allowed, 'Unsupported stats pickle object')
        return allowed[module, name]


def check_episode(data, stats, pose):
    # NpzFile.__getitem__ decompresses a member on every lookup. Materialize once
    # so the400-step reconstruction reads each saved array only once.
    data = {name: data[name] for name in data}
    shapes = {'qpos': (400, 14), 'normalized_qpos': (400, 14), 'normalized_action': (400, 14),
              'action': (400, 14), 'reward': (400,), 'predicted_chunks': (400, 100, 14), 'initial_box_pose': (7,),
              'aggregation_counts': (400,), 'aggregation_origin_steps': (400, 100),
              'aggregation_offsets': (400, 100), 'aggregation_weights': (400, 100)}
    require(set(data) == set(shapes), 'Wrong temporal NPZ fields')
    for name, shape in shapes.items():
        require(data[name].shape == shape and bool(np.isfinite(data[name]).all()), f'Invalid shape/nonfinite: {name}')
    for name in ['normalized_qpos', 'normalized_action', 'action', 'reward', 'predicted_chunks']:
        require(data[name].dtype == np.float32, 'Expectedfloat32: ' + name)
    require(data['aggregation_weights'].dtype == np.float64, 'Expectedfloat64 aggregation weights')
    for name in ['aggregation_counts', 'aggregation_origin_steps', 'aggregation_offsets']:
        require(data[name].dtype == np.int32, 'Expectedint32: ' + name)
    require(np.array_equal(data['initial_box_pose'], pose), 'Wrong initial pose')
    normalized = ((data['qpos'] - stats['qpos_mean']) / stats['qpos_std']).astype(np.float32)
    action = (data['normalized_action'] * stats['action_std'] + stats['action_mean']).astype(np.float32)
    require(np.array_equal(normalized, data['normalized_qpos']), 'qpos normalization mismatch')
    require(np.array_equal(action, data['action']), 'Action denormalization mismatch')
    for t in range(400):
        origins = np.arange(max(0, t - 99), t + 1, dtype=np.int32)
        offsets = t - origins
        n = len(origins)
        require(int(data['aggregation_counts'][t]) == n, f'Wrong candidate count at{t}')
        require(np.array_equal(data['aggregation_origin_steps'][t, :n], origins) and
                np.all(data['aggregation_origin_steps'][t, n:] == -1), f'Wrong origins/future/expired candidate at{t}')
        require(np.array_equal(data['aggregation_offsets'][t, :n], offsets) and
                np.all(data['aggregation_offsets'][t, n:] == -1), f'Wrong chunk offsets at{t}')
        weights = np.exp(-.01 * np.arange(n, dtype=np.float64)); weights /= weights.sum()
        require(np.array_equal(data['aggregation_weights'][t, :n], weights) and
                np.all(data['aggregation_weights'][t, n:] == 0), f'Wrong weights/direction at{t}')
        candidates = data['predicted_chunks'][origins, offsets]
        combined = (candidates.astype(np.float64) * weights[:, None]).sum(axis=0).astype(np.float32)
        require(np.array_equal(combined, data['normalized_action'][t]), f'Aggregated action mismatch at{t}')
    reward = data['reward']
    require(bool(np.isin(reward, [0, 1, 2, 3, 4]).all()), 'Invalid stage reward')
    indices = np.flatnonzero(reward == 4)
    first = int(indices[0]) + 1 if len(indices) else None
    last_segment = 400
    while last_segment > 0 and reward[last_segment - 1] == 4: last_segment -= 1
    return {'max_reward': float(reward.max()), 'final_reward': float(reward[-1]), 'return': float(reward.sum()),
            'success': bool(len(indices)), 'first_success_step_1_based': first, 'reward4_steps': int(len(indices)),
            'reward_dips_after_first_success': int(np.sum(reward[first - 1:] < 4)) if first else None,
            'final_reward4_segment_start_step': last_segment + 1 if reward[-1] == 4 else None}


def inspect(root, directory, protocol_dir, *, audit_finalization_failure=False):
    directory = (directory if directory.is_absolute() else root / directory).expanduser().resolve(strict=True)
    protocol_dir = (protocol_dir if protocol_dir.is_absolute() else root / protocol_dir).expanduser().resolve(strict=True)
    require(digest(protocol_dir / 'protocol.json') == PROTOCOL_SHA, 'Wrong frozen Day6 protocol')
    protocol = read(protocol_dir / 'protocol.json')
    raw_summary = read(directory / 'summary.json')
    raw_summary_sha = digest(directory / 'summary.json')
    raw_manifest_sha = digest(directory / 'manifest.json')
    summary = finalization_audit_view(raw_summary) if audit_finalization_failure else raw_summary
    check_summary(summary)
    manifest = read(directory / 'manifest.json')
    require(manifest.get('purpose') == 'day6_temporal_evaluation' and manifest.get('schema_version') == 1, 'Wrong result manifest')
    hashes = manifest['artifacts_sha256']
    require({p.name for p in directory.iterdir()} == set(hashes) | {'manifest.json'}, 'Missing/unregistered result entries')
    for name, value in hashes.items():
        require(Path(name).name == name and not (directory / name).is_symlink(), 'Unsafe result path')
        require(digest(directory / name) == value, 'Result SHA mismatch: ' + name)
    preflight, config = read(directory / 'preflight.json'), read(directory / 'eval_config.json')
    require(preflight['status'] == 'DAY6_CHECK_PASSED' and preflight['condition'] == CONDITION, 'Wrong preflight condition')
    require(preflight['protocol'] == config == protocol, 'Frozen protocol records disagree')
    require(preflight['day6_protocol_sha256'] == PROTOCOL_SHA and preflight['initial_states']['sha256'] == STATES_SHA, 'Identity records disagree')
    require(preflight['checkpoint'] == summary['checkpoint'] == protocol['checkpoint'], 'Checkpoint records disagree')
    reuse = protocol['baseline_reuse']
    baseline = Path(reuse['baseline_run'])
    audit = read(Path(reuse['accepted_audit']['path']))
    require(digest(Path(reuse['accepted_audit']['path'])) == reuse['accepted_audit']['sha256'], 'Accepted baseline audit changed')
    require({p.name: digest(p) for p in baseline.iterdir() if p.is_file()} == audit['input_run_files_sha256']['trained_best'], 'Reused chunk artifacts changed')
    expected_protected = dict(read(baseline / 'preflight.json')['protected_files_sha256'])
    expected_protected.update({str(root / 'learning' / k): v for k, v in protocol['implementation_sha256'].items()})
    expected_protected.update({str(p): digest(p) for p in protocol_dir.iterdir() if p.is_file()})
    expected_protected[reuse['accepted_audit']['path']] = reuse['accepted_audit']['sha256']
    for name in ['manifest.json', 'summary.json', 'episodes.csv', 'environment_snapshot.json', 'initial_states.json', 'eval_config.json']:
        path = baseline / name; expected_protected[str(path)] = digest(path)
    require(preflight['protected_files_sha256'] == expected_protected, 'Wrong protected-file contract')
    for name, value in expected_protected.items(): require(digest(Path(name)) == value, 'Frozen input changed: ' + name)
    require(read(directory / 'environment_snapshot.json') == read(baseline / 'environment_snapshot.json'), 'Runtime environments differ')
    require(digest(directory / 'initial_states.json') == STATES_SHA, 'Copied100 states changed')
    states = read(directory / 'initial_states.json')['episodes']
    stats_path = Path(protocol['input_assets']['dataset_stats.pkl']['path'])
    with stats_path.open('rb') as stream: stats = StatsUnpickler(stream).load()
    with (directory / 'episodes.csv').open(newline='') as stream: rows = list(csv.DictReader(stream))
    require(len(states) == len(rows) == 100, 'Expected100 states and rows')
    successes = final4 = 0
    for i, row in enumerate(rows):
        prefix = f'episode_{i:03d}'
        require(row['episode_id'] == str(i) and row['state_id'] == states[i]['state_id'] == f'{i:03d}', 'Wrong state order')
        require(row['condition'] == CONDITION and row['mode'] == 'temporal_agg' and row['status'] == 'completed' and row['error'] == '', 'Invalid row condition/status')
        require(int(row['steps']) == int(row['model_calls']) == 400, 'Incomplete400-step/400-query row')
        reset = read(directory / (prefix + '-reset.json'))
        for key in ['requested_box_pose', 'actual_box_pose']:
            require(np.allclose(reset[key], states[i]['box_pose'], rtol=0, atol=1e-8), 'Wrong reset pose')
        with np.load(directory / (prefix + '.npz'), allow_pickle=False) as data:
            result = check_episode(data, stats, states[i]['box_pose'])
            require(np.allclose(data['qpos'][0], reset['qpos'], rtol=0, atol=1e-8), 'Initial qpos mismatch')
        for key, value in result.items():
            if key == 'success': require(row[key] == str(value), 'Wrong success label')
            elif value is None: require(row[key] == '', 'Failure diagnostic must be blank: ' + key)
            else: require(float(row[key]) == float(value), 'CSV/NPZ mismatch: ' + key)
        for suffix in ['.mp4', '-final.png']:
            require((directory / (prefix + suffix)).stat().st_size > 0, 'Missing/empty media')
        successes += result['success']; final4 += result['final_reward'] == 4
    require(successes == summary['successes_among_completed'], 'Summary numerator mismatch')
    # Detect changes during inspection as well; inspection never writes to this directory.
    require(digest(directory / 'manifest.json') == raw_manifest_sha, 'Manifest changed during inspection')
    for name, value in hashes.items(): require(digest(directory / name) == value, 'Result changed during inspection: ' + name)
    report = {'status': 'DAY6_RESULTS_CHECK_PASSED', 'run_dir': str(directory), 'condition': CONDITION,
            'completed_episodes': 100, 'control_steps': 40000, 'model_calls': 40000,
            'aggregation_steps_reconstructed': 40000, 'successes': successes, 'task_success_rate': successes / 100,
            'wilson_95_interval': summary['wilson_95_interval'], 'final_reward4_episodes': final4,
            'checkpoint_sha256': CHECKPOINT_SHA, 'initial_states_sha256': STATES_SHA, 'day6_protocol_sha256': PROTOCOL_SHA,
            'reference_chunk_task_success_rate': reuse['task_success_rate'], 'baseline_reexecuted': False,
            'artifact_hashes_checked': len(hashes), 'new_rollouts_executed': 0, 'timing_measured': False,
            'media_check_scope': 'Media hashes/presence verified; evaluator fully decoded each completed video; manually inspect representatives.'}
    if audit_finalization_failure:
        report.update(status='DAY6_RESULTS_CHECK_PASSED_WITH_FINALIZATION_ERROR',
            original_run_status=raw_summary['status'], original_run_error=raw_summary['error'],
            original_summary_sha256=raw_summary_sha, original_manifest_sha256=raw_manifest_sha,
            raw_results_unchanged=True, original_process_exit_reclassified=False,
            frozen_inputs_independently_reverified=True,
            result_basis='All100 saved trajectories and40000 aggregation steps independently verified; original finalization failure preserved')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--protocol-dir', type=Path, default=Path('outputs/PROTOCOL-D6-AGG-v1'))
    parser.add_argument('--audit-finalization-failure', action='store_true',
        help='Explicitly audit the known post-rollout str/Path failure; preserve original failed status and all raw files')
    args = parser.parse_args()
    try:
        print(json.dumps(inspect(args.project_root.resolve(strict=True), args.run_dir, args.protocol_dir,
            audit_finalization_failure=args.audit_finalization_failure), ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(f'ERROR: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__': raise SystemExit(main())
