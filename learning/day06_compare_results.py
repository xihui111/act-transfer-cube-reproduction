#!/usr/bin/env python3
"""Pair already accepted saved trajectories; no policy, simulator or timing calls."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys
import numpy as np
import day05_formal_common as common

STATES_SHA = 'ef2c9bdd1e1c3fb4760341fa8791b6b759d2ca3c6e3fc39c0c8378f5273de53a'
C3_SHA = '8d0efb27cfaa2a509c6f81385bb53a225e65ba8771363339fbebd55623663f56'
FOCUS = ['021', '040', '061']
RUNS = {'chunk': 'EVAL-D5-TRAINED-CHUNK-100-v1', 'temporal': 'EVAL-D6-TRAINED-TEMPORAL-100-v1'}

def mcnemar_exact(chunk_only, temporal_only):
    common.require(all(type(v) is int and v >= 0 for v in [chunk_only, temporal_only]), 'Invalid discordant counts')
    n = chunk_only + temporal_only
    return min(1., 2 * sum(math.comb(n, k) for k in range(min(chunk_only, temporal_only) + 1)) / 2 ** n) if n else 1.

def pair_outcomes(chunk, temporal):
    common.require(set(chunk) == set(temporal) and len(chunk) > 0, 'State IDs differ or empty')
    common.require(all(type(v) is bool for v in [*chunk.values(), *temporal.values()]), 'Expected boolean success labels')
    counts = {'both_success': 0, 'chunk_only_success': 0, 'temporal_only_success': 0, 'both_failed': 0}
    for key in chunk:
        name = ('both_success' if temporal[key] else 'chunk_only_success') if chunk[key] else ('temporal_only_success' if temporal[key] else 'both_failed')
        counts[name] += 1
    return {'paired_n': len(chunk), 'counts': counts,
        'difference_percentage_points': 100 * (counts['temporal_only_success'] - counts['chunk_only_success']) / len(chunk),
        'mcnemar_exact_two_sided_p': mcnemar_exact(counts['chunk_only_success'], counts['temporal_only_success'])}

def reward_metrics(reward):
    reward = np.asarray(reward)
    common.require(reward.shape == (400,) and np.isfinite(reward).all() and np.isin(reward, range(5)).all(), 'Invalid400-step stage rewards')
    hits = np.flatnonzero(reward == 4)
    first = int(hits[0]) + 1 if len(hits) else None
    start = 400
    while start > 0 and reward[start - 1] == 4: start -= 1
    return {'success': bool(len(hits)), 'max_reward': float(reward.max()), 'final_reward': float(reward[-1]),
        'return': float(reward.sum()), 'first_success_step_1_based': first, 'reward4_steps': int(len(hits)),
        'reward_dips_after_first_success': int(np.sum(reward[first - 1:] < 4)) if first else None,
        'final_reward4_segment_start_step': start + 1 if reward[-1] == 4 else None,
        'stage_counts': {str(i): int(np.sum(reward == i)) for i in range(5)},
        'first_step_at_least_stage': {str(i): int(np.flatnonzero(reward >= i)[0]) + 1 if np.any(reward >= i) else None for i in range(1, 5)}}

def verify_inputs(root):
    c3_path = root / 'outputs/ANALYSIS-D5-C3-v1/audit.json'
    common.require(common.digest(c3_path) == C3_SHA, 'Day5 acceptance audit changed')
    c3 = common.read_json(c3_path)
    recovery = root / 'outputs/ANALYSIS-D6-FINALIZATION-RECOVERY-v1'
    common.verify_manifest(recovery, 'day6_offline_finalization_recovery', ['audit.json', 'raw-files-sha256.json', 'regression-checks.json'])
    audit = common.read_json(recovery / 'audit.json')
    common.require(audit['status'] == 'DAY6_B_SAVED_RESULTS_ACCEPTED_WITH_FINALIZATION_ERROR' and audit['raw408_files_unchanged'] is True, 'Temporal saved-result acceptance missing')
    fingerprints = {'chunk': c3['input_run_files_sha256']['trained_best'],
                    'temporal': common.read_json(recovery / 'raw-files-sha256.json')}
    for mode, name in RUNS.items():
        run = root / 'outputs' / name
        common.require(not run.is_symlink() and len(fingerprints[mode]) == 408, 'Expected408 original files')
        common.require({p.name for p in run.iterdir()} == set(fingerprints[mode]), 'Raw file set changed')
        for filename, expected in fingerprints[mode].items():
            path = run / filename
            common.require(Path(filename).name == filename and not path.is_symlink() and common.digest(path) == expected, 'Raw SHA changed: ' + filename)
        common.require(common.digest(run / 'initial_states.json') == STATES_SHA, 'Different100 initial states')
        summary = common.read_json(run / 'summary.json')
        common.require(summary['checkpoint']['sha256'] == common.TRAIN_HASHES['policy_best.ckpt'], 'Different checkpoint')
        preflight = common.read_json(run / 'preflight.json')
        for path, expected in preflight['protected_files_sha256'].items():
            common.require(common.digest(Path(path)) == expected, 'Frozen input changed: ' + path)
    environments = [common.read_json(root / 'outputs' / name / 'environment_snapshot.json') for name in RUNS.values()]
    common.require(environments[0] == environments[1], 'Runtime environments differ')
    return fingerprints, {str(c3_path): C3_SHA, str(recovery / 'audit.json'): common.digest(recovery / 'audit.json')}

def read_metrics(root):
    all_metrics, rewards, rows = {}, {}, {}
    for mode, name in RUNS.items():
        run = root / 'outputs' / name
        with (run / 'episodes.csv').open(newline='') as stream: records = list(csv.DictReader(stream))
        common.require(len(records) == 100 and [r['state_id'] for r in records] == [f'{i:03d}' for i in range(100)], 'Wrong state order/duplicates')
        all_metrics[mode], rewards[mode], rows[mode] = {}, {}, records
        for i, row in enumerate(records):
            common.require(row['status'] == 'completed' and row['error'] == '' and int(row['steps']) == 400 and int(row['model_calls']) == (4 if mode == 'chunk' else 400), 'Incomplete or wrong execution mode')
            with np.load(run / f'episode_{i:03d}.npz', allow_pickle=False) as data: reward = data['reward'].copy()
            metrics = reward_metrics(reward)
            for key, value in metrics.items():
                if key in ['stage_counts', 'first_step_at_least_stage']: continue
                if key == 'success': common.require(row[key] == str(value), 'Wrong success label')
                elif value is None: common.require(row[key] == '', 'Wrong missing-success diagnostic')
                else: common.require(float(row[key]) == value, 'CSV/reward mismatch: ' + key)
            all_metrics[mode][row['state_id']] = metrics
            rewards[mode][row['state_id']] = reward
    return all_metrics, rewards

def figures(output, root, metrics, rewards, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import cv2
    plt.rcParams.update({'font.size': 11, 'svg.fonttype': 'none', 'axes.spines.top': False, 'axes.spines.right': False})
    colors = {'chunk': '#0072B2', 'temporal': '#D55E00'}
    fig, ax = plt.subplots(figsize=(7.2, 3.8), layout='constrained')
    for i, mode in enumerate(['chunk', 'temporal']):
        item = summary['per_mode'][mode]; rate = item['task_success_rate']; lo, hi = item['wilson_95_interval']
        ax.errorbar(rate * 100, i, xerr=[[max(0, rate-lo)*100], [max(0, hi-rate)*100]], fmt='o', color=colors[mode], capsize=5)
        ax.text(3, i + .17, f"{item['successes']}/100", color=colors[mode])
    ax.set(yticks=[0, 1], yticklabels=['Chunk', 'Requery + temporal ensemble'], xlim=(0, 101), ylim=(-.4, 1.5), xlabel='Task success (%)', title='Same checkpoint, same100 states\n95% Wilson intervals; one training seed')
    for ext in ['png', 'svg']: fig.savefig(output / ('success-rates.' + ext), dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True, layout='constrained')
    for ax, state_id in zip(axes, FOCUS):
        for mode, style in [('chunk', '-'), ('temporal', '--')]:
            ax.step(np.arange(1, 401), rewards[mode][state_id], where='post', color=colors[mode], ls=style, label=mode)
        first = metrics['temporal'][state_id]['first_success_step_1_based']
        ax.axvline(first, color=colors['temporal'], alpha=.35)
        ax.set(ylim=(-.15, 4.3), yticks=range(5), ylabel='Stage reward', title=f'State {state_id}: temporal first reward4 at action {first}')
    axes[0].legend(loc='upper left'); axes[-1].set_xlabel('Actions executed (1-based)')
    for ext in ['png', 'svg']: fig.savefig(output / ('recovered-state-rewards.' + ext), dpi=180)
    plt.close(fig)
    for state_id in FOCUS:
        fig, axes = plt.subplots(2, 5, figsize=(20, 7), layout='constrained')
        for row_index, mode in enumerate(['chunk', 'temporal']):
            run = root / 'outputs' / RUNS[mode]
            capture = cv2.VideoCapture(str(run / f'episode_{state_id}.mp4'))
            common.require(capture.isOpened(), 'Cannot open focus video')
            frames = {}
            try:
                for t in range(400):
                    ok, frame = capture.read(); common.require(ok, 'Missing focus video frame')
                    if t in [120, 170, 220, 300]: frames[t] = frame[:, :, ::-1]
            finally: capture.release()
            frames[400] = cv2.imread(str(run / f'episode_{state_id}-final.png'))[:, :, ::-1]
            for ax, step in zip(axes[row_index], [120, 170, 220, 300, 400]):
                ax.imshow(frames[step]); ax.axis('off'); ax.set_title(f'{mode}: after{step} actions', fontsize=12)
        fig.suptitle(f'State {state_id}: chunk (top) vs temporal ensemble (bottom)', fontsize=16)
        fig.savefig(output / f'state-{state_id}-comparison.png', dpi=150)
        plt.close(fig)

def analyze(root, output):
    output = common.new_output(root, output, 'ANALYSIS-D6-C-')
    fingerprints, references = verify_inputs(root)
    metrics, rewards = read_metrics(root)
    paired = pair_outcomes({s: m['success'] for s, m in metrics['chunk'].items()}, {s: m['success'] for s, m in metrics['temporal'].items()})
    per_mode = {}
    for mode in RUNS:
        values = list(metrics[mode].values()); successes = sum(m['success'] for m in values)
        per_mode[mode] = {'successes': successes, 'episodes': 100, 'task_success_rate': successes / 100,
            'wilson_95_interval': common.wilson(successes, 100), 'final_reward4_episodes': sum(m['final_reward'] == 4 for m in values),
            'successful_episodes_with_reward_dips': sum(m['success'] and m['reward_dips_after_first_success'] > 0 for m in values),
            'mean_return': float(np.mean([m['return'] for m in values])),
            'model_calls_total': 400 if mode == 'chunk' else 40000}
    common_ids = [s for s in metrics['chunk'] if metrics['chunk'][s]['success'] and metrics['temporal'][s]['success']]
    differences = [metrics['temporal'][s]['first_success_step_1_based'] - metrics['chunk'][s]['first_success_step_1_based'] for s in common_ids]
    summary = {'status': 'DAY6_PAIRED_ANALYSIS_ACCEPTED', 'paired': paired, 'per_mode': per_mode,
        'both_success_first4_comparison': {'n': len(common_ids), 'temporal_minus_chunk_median_steps': float(np.median(differences)),
            'temporal_earlier': sum(v < 0 for v in differences), 'same_step': sum(v == 0 for v in differences), 'temporal_later': sum(v > 0 for v in differences),
            'scope': 'Conditional on success under both modes; not all100 states'},
        'focus_states': {s: {mode: metrics[mode][s] for mode in RUNS} for s in FOCUS},
        'interpretation': {'descriptive_improvement_supported': True, 'significant_at_alpha_0_05': paired['mcnemar_exact_two_sided_p'] < .05,
            'causal_contribution_of_aggregation_isolated': False, 'physical_failure_root_cause_established': False,
            'single_training_seed': True, 'timing_measured': False},
        'checkpoint_sha256': common.TRAIN_HASHES['policy_best.ckpt'], 'initial_states_sha256': STATES_SHA,
        'reference_audits': references, 'temporal_original_process_status': 'failed_or_interrupted',
        'temporal_acceptance_basis': 'Independent saved-result audit; original finalization error retained',
        'analysis_code_sha256': common.digest(Path(__file__)), 'new_rollouts_executed': 0,
        'figure_caption_scope': 'Fixed100-state descriptive comparison; one checkpoint. Marginal Wilson intervals are not a CI for paired difference.'}
    output.mkdir(exist_ok=False)
    common.new_json(output / 'summary.json', summary)
    common.new_json(output / 'input-fingerprints.json', fingerprints)
    fields = ['state_id', 'chunk_success', 'temporal_success', 'success_delta', 'chunk_return', 'temporal_return', 'chunk_first4', 'temporal_first4', 'chunk_final_reward', 'temporal_final_reward']
    with (output / 'paired-episodes.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        for state_id in metrics['chunk']:
            old, new = metrics['chunk'][state_id], metrics['temporal'][state_id]
            writer.writerow(dict(zip(fields, [state_id, old['success'], new['success'], int(new['success'])-int(old['success']),
                old['return'], new['return'], old['first_success_step_1_based'], new['first_success_step_1_based'], old['final_reward'], new['final_reward']])))
    figures(output, root, metrics, rewards, summary)
    common.require(verify_inputs(root)[0] == fingerprints, 'Inputs changed during analysis')
    common.save_manifest(output, 'day6_paired_saved_result_analysis')
    return summary

def check_results(root, output):
    output = common.resolve(root, output)
    manifest = common.read_json(output / 'manifest.json')
    common.verify_manifest(output, 'day6_paired_saved_result_analysis', list(manifest['artifacts_sha256']))
    expected = common.read_json(output / 'input-fingerprints.json')
    common.require(verify_inputs(root)[0] == expected, 'Original inputs changed')
    metrics, _ = read_metrics(root)
    actual = pair_outcomes({s: m['success'] for s, m in metrics['chunk'].items()}, {s: m['success'] for s, m in metrics['temporal'].items()})
    summary = common.read_json(output / 'summary.json')
    common.require(summary['status'] == 'DAY6_PAIRED_ANALYSIS_ACCEPTED' and actual == summary['paired'], 'Paired summary mismatch')
    with (output / 'paired-episodes.csv').open(newline='') as stream: rows = list(csv.DictReader(stream))
    common.require(len(rows) == 100 and [r['state_id'] for r in rows] == [f'{i:03d}' for i in range(100)], 'Paired CSV IDs differ')
    for row in rows:
        s = row['state_id']; old, new = metrics['chunk'][s], metrics['temporal'][s]
        common.require(row['chunk_success'] == str(old['success']) and row['temporal_success'] == str(new['success']) and int(row['success_delta']) == int(new['success'])-int(old['success']), 'Paired CSV labels differ')
    return {'status': 'DAY6_PAIRED_RESULTS_CHECK_PASSED', 'paired': actual, 'new_rollouts_executed': 0, 'timing_measured': False}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output-dir', type=Path, default=Path('outputs/ANALYSIS-D6-C-v1'))
    parser.add_argument('--check-results', action='store_true')
    args = parser.parse_args()
    try:
        result = check_results(args.project_root.resolve(strict=True), args.output_dir) if args.check_results else analyze(args.project_root.resolve(strict=True), args.output_dir)
        print(json.dumps(result, ensure_ascii=False, indent=2)); return 0
    except Exception as exc:
        print(f'ERROR: {type(exc).__name__}: {exc}', file=sys.stderr); return 2

if __name__ == '__main__': raise SystemExit(main())
