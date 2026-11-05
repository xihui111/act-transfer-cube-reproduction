#!/usr/bin/env python3
"""Read existing formal results only. Never imports a policy, evaluator, torch or simulator."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np

CHECKPOINTS = {
    'trained_best': '37b92778dc3b607b8327c4c416b484d1ca3b800781c5d1cd151abc81d6fe8e6c',
    'untrained_reinitialized_seed0': '0196045a7181447bdc668e97145acaae43217a228dbd5928f97abfb986eb7198',
}
STATES_SHA = 'ef2c9bdd1e1c3fb4760341fa8791b6b759d2ca3c6e3fc39c0c8378f5273de53a'
PROTOCOL_SHA = '23d977afcf8454288fde16ad00d1c1f89bb22b97774bbac59dfa6a2723d5aca1'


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


def wilson(k):
    z, n, proportion = 1.959963984540054, 100, k / 100
    denominator = 1 + z * z / n
    center = (proportion + z * z / (2 * n)) / denominator
    radius = z * math.sqrt(proportion * (1 - proportion) / n + z * z / (4 * n * n)) / denominator
    return [max(0., center - radius), min(1., center + radius)]


def check_summary(summary, condition):
    require(summary.get('status') == 'completed', f"Run incomplete: {summary.get('error')}")
    require(summary.get('condition') == condition and summary.get('formal_evaluation') is True, 'Wrong condition/type')
    require(all(type(summary.get(k)) is int and summary[k] == 100 for k in
                ['requested_episodes', 'attempted_episodes', 'completed_episodes']), 'Exactly100 completed episodes required')
    require(summary.get('failed_episodes') == summary.get('not_attempted_episodes') == 0, 'Failed/unattempted episodes present')
    require(summary.get('error') is None and all(summary.get(k) is True for k in
                ['input_files_unchanged', 'model_loaded', 'simulator_created']), 'Runtime/input integrity failed')
    require(summary.get('state_sampler_executed') is False, 'Runtime resampling forbidden')
    require(summary.get('initial_states_sha256') == STATES_SHA and summary.get('protocol_sha256') == PROTOCOL_SHA, 'Frozen states/protocol mismatch')
    require(summary.get('checkpoint', {}).get('sha256') == CHECKPOINTS[condition], 'Wrong checkpoint')
    successes = summary.get('successes_among_completed')
    require(type(successes) is int and 0 <= successes <= 100, 'Invalid success numerator')
    require(summary.get('task_success_rate') == successes / 100, 'Success rate mismatch')
    require(np.allclose(summary.get('wilson_95_interval'), wilson(successes), rtol=0, atol=1e-12), 'Wilson interval mismatch')


def inspect(directory, condition):
    directory = directory.expanduser().resolve(strict=True)
    summary = read(directory / 'summary.json')
    check_summary(summary, condition)
    manifest = read(directory / 'manifest.json')
    require(manifest.get('purpose') == 'formal_evaluation_' + condition, 'Wrong manifest purpose')
    hashes = manifest['artifacts_sha256']
    require({p.name for p in directory.iterdir()} == set(hashes) | {'manifest.json'}, 'Missing/unregistered artifacts')
    for name, expected in hashes.items():
        require(Path(name).name == name and not (directory / name).is_symlink(), 'Unsafe artifact name/symlink')
        require(digest(directory / name) == expected, f'Artifact SHA mismatch: {name}')
    preflight, config = read(directory / 'preflight.json'), read(directory / 'eval_config.json')
    require(config['condition'] == preflight['condition'] == condition, 'Condition records disagree')
    require(config['checkpoint'] == preflight['checkpoint'] == summary['checkpoint'], 'Checkpoint records disagree')
    require(config['initial_states_sha256'] == preflight['initial_states']['sha256'] == STATES_SHA, 'State records disagree')
    require(config['protocol_sha256'] == preflight['protocol_sha256'] == PROTOCOL_SHA, 'Protocol records disagree')
    require(config['protected_files_sha256'] == preflight['protected_files_sha256'], 'Protected-file records disagree')
    for name, expected in preflight['protected_files_sha256'].items():
        require(digest(Path(name)) == expected, f'Frozen input/source changed: {name}')
    states = read(directory / 'initial_states.json')['episodes']
    require(digest(directory / 'initial_states.json') == STATES_SHA, 'Copied initial-state file changed')
    with (directory / 'episodes.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == 100 and len(states) == 100, 'Expected100 rows/states')
    shape_contract = {'qpos': (400, 14), 'normalized_qpos': (400, 14), 'normalized_action': (400, 14),
                      'action': (400, 14), 'reward': (400,), 'predicted_chunks': (4, 100, 14), 'initial_box_pose': (7,)}
    successes = final4 = 0
    for i, row in enumerate(rows):
        prefix = f'episode_{i:03d}'
        require(row['episode_id'] == str(i) and row['state_id'] == states[i]['state_id'] == f'{i:03d}', 'Wrong episode/state order')
        require(row['condition'] == condition and row['status'] == 'completed' and row['error'] == '', 'Invalid row status/condition')
        require(int(row['steps']) == 400 and int(row['model_calls']) == 4, 'Incomplete step/call count')
        reset = read(directory / (prefix + '-reset.json'))
        for key in ['requested_box_pose', 'actual_box_pose']:
            require(np.allclose(reset[key], states[i]['box_pose'], rtol=0, atol=1e-8), 'Reset differs from frozen state')
        for suffix in ['.mp4', '-final.png']:
            require((directory / (prefix + suffix)).stat().st_size > 0, f'Missing/empty media: {prefix + suffix}')
        with np.load(directory / (prefix + '.npz'), allow_pickle=False) as data:
            require(set(data.files) == set(shape_contract), 'Wrong NPZ fields')
            for key, shape in shape_contract.items():
                require(data[key].shape == shape and bool(np.isfinite(data[key]).all()), f'{prefix}: invalid {key}')
            require(np.array_equal(data['initial_box_pose'], states[i]['box_pose']), 'NPZ initial pose mismatch')
            require(np.allclose(data['qpos'][0], reset['qpos'], rtol=0, atol=1e-8), 'Initial qpos mismatch')
            require(np.array_equal(data['normalized_action'], data['predicted_chunks'].reshape(400, 14)), 'Chunk indexing mismatch')
            reward = data['reward']
            require(bool(np.isin(reward, [0, 1, 2, 3, 4]).all()), 'Invalid stage reward')
            require(float(reward.max()) == float(row['max_reward']) and float(reward[-1]) == float(row['final_reward'])
                    and float(reward.sum()) == float(row['return']), 'CSV/NPZ reward mismatch')
            success = bool(reward.max() == 4)
            require(row['success'] == str(success), 'Success label mismatch')
            indices = np.flatnonzero(reward == 4)
            first = int(indices[0]) + 1 if success else None
            require(row['first_success_step_1_based'] == (str(first) if success else ''), 'First success step mismatch')
            require(int(row['reward4_steps']) == len(indices), 'Reward4 count mismatch')
            dips = int(np.sum(reward[first - 1:] < 4)) if success else None
            require(row['reward_dips_after_first_success'] == (str(dips) if success else ''), 'Contact dip count mismatch')
            start = 400
            while start > 0 and reward[start - 1] == 4:
                start -= 1
            require(row['final_reward4_segment_start_step'] == (str(start + 1) if reward[-1] == 4 else ''), 'Final reward4 segment mismatch')
            successes += success
            final4 += bool(reward[-1] == 4)
    require(successes == summary['successes_among_completed'], 'Summary success count mismatch')
    return {'status': 'FORMAL_RESULTS_CHECK_PASSED', 'condition': condition, 'run_dir': str(directory),
            'completed_episodes': 100, 'total_steps': 40000, 'total_model_calls': 400,
            'successes': successes, 'task_success_rate': successes / 100, 'wilson_95_interval': summary['wilson_95_interval'],
            'final_reward4_episodes': final4, 'initial_states_sha256': STATES_SHA, 'protocol_sha256': PROTOCOL_SHA,
            'artifact_hashes_checked': len(hashes), 'new_rollouts_executed': 0,
            'video_check_scope': 'Media hashes and presence checked; evaluator decoded all frames per completed episode; manually inspect representative videos.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--condition', choices=list(CHECKPOINTS), required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(inspect(args.run_dir, args.condition), ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(f'ERROR: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
