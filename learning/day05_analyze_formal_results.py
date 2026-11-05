#!/usr/bin/env python3
"""Offline C3 analysis of existing ACT results; no torch/policy/simulator or new episodes."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import day05_check_formal_results as checker


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def digest(path):
    return checker.digest(path)


def read_rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows):
    require(bool(rows), 'CSV needs at least one row')
    with path.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def reward_segments(reward):
    starts = np.r_[0, np.flatnonzero(np.diff(reward) != 0) + 1]
    ends = np.r_[starts[1:], len(reward)]
    return [{'start_step': int(a) + 1, 'end_step': int(b), 'reward': int(reward[a])} for a, b in zip(starts, ends)]


def episode_diagnostics(run, row):
    with np.load(run / f"episode_{int(row['episode_id']):03d}.npz", allow_pickle=False) as data:
        reward = data['reward'].copy()
        qpos = data['qpos']
        action = data['action']
        first = {str(k): int(np.flatnonzero(reward >= k)[0]) + 1 if np.any(reward >= k) else None for k in range(1, 5)}
        scored = np.flatnonzero(reward > 0)
        return {'state_id': row['state_id'], 'success': row['success'] == 'True',
                'max_reward': float(reward.max()), 'final_reward': float(reward[-1]), 'return': float(reward.sum()),
                'first_step_at_least_stage': first, 'last_positive_reward_step': int(scored[-1]) + 1 if len(scored) else None,
                'reward_histogram': {str(k): int(np.sum(reward == k)) for k in range(5)},
                'segments': reward_segments(reward),
                'qpos_total_variation_l1': float(np.abs(np.diff(qpos, axis=0)).sum()),
                'action_range': [float(action.min()), float(action.max())]}


def numeric_summary(rows):
    successes = [r for r in rows if r['success'] == 'True']
    first = [int(r['first_success_step_1_based']) for r in successes]
    final_segments = [401 - int(r['final_reward4_segment_start_step']) for r in successes
                      if r['final_reward4_segment_start_step']]
    return {'episodes': len(rows), 'successes': len(successes),
            'success_rate': len(successes) / len(rows), 'wilson_95_interval': checker.wilson(len(successes)),
            'final_reward4_episodes': sum(float(r['final_reward']) == 4 for r in rows),
            'mean_return_all_episodes': float(np.mean([float(r['return']) for r in rows])),
            'first_success_step_median_successes_only': float(np.median(first)) if first else None,
            'first_success_step_min_successes_only': min(first) if first else None,
            'first_success_step_max_successes_only': max(first) if first else None,
            'successes_with_reward_dips_after_first_success': sum(int(r['reward_dips_after_first_success']) > 0 for r in successes),
            'median_reward4_steps_successes_only': float(np.median([int(r['reward4_steps']) for r in successes])) if successes else None,
            'median_final_reward4_segment_length_successes_only': float(np.median(final_segments)) if final_segments else None,
            'max_reward_histogram': {str(k): sum(float(r['max_reward']) == k for r in rows) for k in range(5)}}


def make_sheet(out, condition, episode_id, frames, final_image, diagnostics):
    ordered = sorted(frames.items()) + [(400, final_image)]
    columns = 4 if len(ordered) > 6 else 3
    rows = math.ceil(len(ordered) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(4 * columns, 3.3 * rows), constrained_layout=True)
    for ax in np.asarray(axes).flat:
        ax.axis('off')
    for ax, (step, frame) in zip(np.asarray(axes).flat, ordered):
        ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        ax.set_title(f'Observed after step {step}' + (' (terminal PNG)' if step == 400 else ''), fontsize=10)
    fig.suptitle(f'{condition} | state {episode_id:03d} | max/final reward {diagnostics["max_reward"]:g}/{diagnostics["final_reward"]:g}', fontsize=13)
    name = f'{condition}-state-{episode_id:03d}-contact-sheet.png'
    fig.savefig(out / name, dpi=135)
    plt.close(fig)
    return name


def decode_video(run, row, diagnostics, out, selected):
    episode_id = int(row['episode_id'])
    path = run / f'episode_{episode_id:03d}.mp4'
    cap = cv2.VideoCapture(str(path))
    require(cap.isOpened(), f'Cannot open {path}')
    fps = cap.get(cv2.CAP_PROP_FPS)
    targets = {0, 99, 199, 299, 399} if selected else set()
    if selected and not diagnostics['success'] and diagnostics['max_reward'] > 0:
        first1 = diagnostics['first_step_at_least_stage']['1']
        first2 = diagnostics['first_step_at_least_stage']['2']
        last = diagnostics['last_positive_reward_step']
        targets |= {149, 249, 349, first1, first2, last, min(last + 5, 399)}
        targets.discard(None)
    frames, count, changed, previous = {}, 0, False, None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            require(frame.shape == (480, 640, 3) and frame.dtype == np.uint8 and np.ptp(frame) > 0,
                    f'Invalid frame {path}:{count}')
            if previous is not None and not np.array_equal(frame, previous):
                changed = True
            previous = frame
            if count in targets:
                frames[count] = frame.copy()
            count += 1
    finally:
        cap.release()
    require(count == 400 and abs(fps - 50) < 1e-6 and changed, f'Video shape/count/fps/static error: {path}')
    final = cv2.imread(str(run / f'episode_{episode_id:03d}-final.png'))
    require(final is not None and final.shape == (480, 640, 3) and np.ptp(final) > 0, 'Bad terminal PNG')
    sheet = make_sheet(out, row['condition'], episode_id, frames, final, diagnostics) if selected else None
    return {'condition': row['condition'], 'state_id': row['state_id'], 'frames': count,
            'fps': fps, 'shape': [480, 640, 3], 'all_frames_nonblank': True, 'has_motion': changed,
            'contact_sheet': sheet}


def make_charts(out, comparison, pairs, states, diagnostics):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for i, condition in enumerate(['untrained_reinitialized_seed0', 'trained_best']):
        data = comparison['conditions'][condition]
        p = data['success_rate'] * 100
        lo, hi = np.asarray(data['wilson_95_interval']) * 100
        axes[0].errorbar(i, p, yerr=[[max(0, p - lo)], [max(0, hi - p)]], fmt='o', capsize=6,
                         color=['#777777', '#1769aa'][i], markersize=8)
        axes[0].annotate(f'{data["successes"]}/100', (i, p), xytext=(10, 0), textcoords='offset points')
    axes[0].set(xticks=[0, 1], xticklabels=['Untrained', 'Trained best'], ylabel='Task success rate (%)',
                ylim=(-4, 106), xlim=(-.5, 1.7), title='Success rate with 95% Wilson intervals')
    counts = comparison['paired_counts']
    matrix = np.array([[counts['both_failed'], counts['trained_only_success']],
                       [counts['untrained_only_success'], counts['both_success']]])
    axes[1].imshow(matrix, cmap='Blues', vmin=0, vmax=100)
    for (row, col), value in np.ndenumerate(matrix):
        axes[1].text(col, row, str(value), ha='center', va='center', fontsize=20, color='white' if value > 50 else 'black')
    axes[1].set(xticks=[0, 1], xticklabels=['Fail', 'Success'], yticks=[0, 1], yticklabels=['Fail', 'Success'],
                xlabel='Trained best', ylabel='Untrained', title='Same-state paired counts (n=100)')
    fig.suptitle('Original ACT | transfer cube | chunk100, 400 steps | one training seed')
    fig.savefig(out / 'success-rate-and-pairing.png', dpi=180)
    fig.savefig(out / 'success-rate-and-pairing.svg')
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    for success, marker, color, label in [(True, 'o', '#1769aa', 'Trained success'), (False, 'x', '#b33131', 'Trained failure')]:
        entries = [entry for entry in pairs if entry['trained_success'] == success]
        ax.scatter([entry['initial_x'] for entry in entries], [entry['initial_y'] for entry in entries],
                   marker=marker, color=color, s=32 if success else 75, label=label)
        if not success:
            for entry in entries:
                offset = {'021': (-50, 18), '061': (-28, 40)}.get(entry['state_id'], (5, 5))
                ax.annotate(entry['state_id'], (entry['initial_x'], entry['initial_y']), xytext=offset,
                            textcoords='offset points', arrowprops={'arrowstyle': '-', 'color': '#777777', 'linewidth': .7})
    ax.set(xlim=(0, .2), ylim=(.4, .6), xlabel='Initial cube x', ylabel='Initial cube y',
           title='Test-state locations: exploratory, not a causal boundary')
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.13), ncol=2)
    fig.savefig(out / 'initial-xy-and-failures.png', dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 3.7), constrained_layout=True)
    trained = Path(comparison['run_dirs']['trained_best'])
    selected = [item['state_id'] for item in diagnostics['trained_best'] if not item['success']] + ['000']
    for state_id in selected:
        with np.load(trained / f'episode_{state_id}.npz', allow_pickle=False) as data:
            ax.plot(np.arange(1, 401), data['reward'], label='state ' + state_id + (' (success reference)' if state_id == '000' else ''),
                    linestyle='--' if state_id == '000' else '-', linewidth=1.2)
    for step in [100, 200, 300]:
        ax.axvline(step, color='#cccccc', linewidth=.7)
    ax.set(xlim=(1, 400), ylim=(-.1, 4.25), yticks=range(5), xlabel='Control step after action', ylabel='Stage reward',
           title='All trained failures and one fixed success reference')
    ax.legend(ncol=2)
    fig.savefig(out / 'trained-reward-traces.png', dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    root = args.project_root.resolve(strict=True)
    output = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir
    require(not output.exists() and not output.is_symlink() and output.parent.resolve(strict=True) == root / 'outputs'
            and output.name.startswith('ANALYSIS-D5-C3-'), 'Use a new direct child outputs/ANALYSIS-D5-C3-*')
    run_dirs = {c: root / 'outputs' / ('EVAL-D5-' + t + '-CHUNK-100-v1') for c, t in
                [('untrained_reinitialized_seed0', 'UNTRAINED'), ('trained_best', 'TRAINED')]}
    before = {c: {f.name: digest(f) for f in p.iterdir() if f.is_file()} for c, p in run_dirs.items()}
    acceptance = {c: checker.inspect(p, c) for c, p in run_dirs.items()}
    rows = {c: read_rows(p / 'episodes.csv') for c, p in run_dirs.items()}
    environments = [read(p / 'environment_snapshot.json') for p in run_dirs.values()]
    require(environments[0] == environments[1], 'Actual runtime environments differ')
    preflights = [read(p / 'preflight.json') for p in run_dirs.values()]
    require(preflights[0]['protocol'] == preflights[1]['protocol'], 'Different protocols')
    require(preflights[0]['protected_files_sha256'] == preflights[1]['protected_files_sha256'], 'Different frozen inputs')
    state_data = [read(p / 'initial_states.json') for p in run_dirs.values()]
    require(state_data[0] == state_data[1], 'Different initial-state payloads')
    states = state_data[0]['episodes']
    output.mkdir(exist_ok=False)
    for condition, report in acceptance.items():
        write(output / ('acceptance-' + condition + '.json'), report)
    u, t = rows['untrained_reinitialized_seed0'], rows['trained_best']
    pairs = []
    for initial, untrained, trained in zip(states, u, t):
        require(initial['state_id'] == untrained['state_id'] == trained['state_id'], 'Pairing order mismatch')
        us, ts = untrained['success'] == 'True', trained['success'] == 'True'
        outcome = 'both_success' if us and ts else 'trained_only_success' if ts else 'untrained_only_success' if us else 'both_failed'
        pairs.append({'state_id': initial['state_id'], 'initial_x': initial['box_pose'][0], 'initial_y': initial['box_pose'][1],
                      'untrained_success': us, 'trained_success': ts, 'paired_outcome': outcome,
                      'untrained_max_reward': float(untrained['max_reward']), 'trained_max_reward': float(trained['max_reward']),
                      'untrained_final_reward': float(untrained['final_reward']), 'trained_final_reward': float(trained['final_reward']),
                      'trained_first_success_step': trained['first_success_step_1_based']})
    counts = {name: sum(p['paired_outcome'] == name for p in pairs) for name in
              ['both_success', 'trained_only_success', 'untrained_only_success', 'both_failed']}
    require(sum(counts.values()) == 100, 'Pair count mismatch')
    metrics = {c: numeric_summary(r) for c, r in rows.items()}
    difference = metrics['trained_best']['success_rate'] - metrics['untrained_reinitialized_seed0']['success_rate']
    require(abs(difference - (counts['trained_only_success'] - counts['untrained_only_success']) / 100) < 1e-12, 'Paired marginal mismatch')
    diagnostics = {c: [episode_diagnostics(run_dirs[c], row) for row in values] for c, values in rows.items()}
    comparison = {'analysis_id': 'EXP-D5-COMPARISON-001', 'run_dirs': {c: str(p) for c, p in run_dirs.items()},
                  'conditions': metrics, 'paired_n': 100, 'paired_counts': counts,
                  'success_rate_difference_percentage_points': difference * 100,
                  'relative_improvement_percent': None if metrics['untrained_reinitialized_seed0']['success_rate'] == 0 else difference / metrics['untrained_reinitialized_seed0']['success_rate'] * 100,
                  'initial_states_sha256': checker.STATES_SHA, 'protocol_sha256': checker.PROTOCOL_SHA,
                  'training_seed_count': 1, 'training_seed': 0, 'mode': 'chunk', 'max_steps': 400,
                  'statistical_decision': 'Descriptive paired counts and marginal Wilson intervals; no significance test; do not subtract marginal intervals for a difference CI.',
                  'new_rollouts_executed': 0}
    write(output / 'comparison.json', comparison)
    write_rows(output / 'paired-states.csv', pairs)
    write_rows(output / 'comparison.csv', [{'condition': c, 'n': 100, 'successes': v['successes'], 'success_rate': v['success_rate'],
               'wilson_lower': v['wilson_95_interval'][0], 'wilson_upper': v['wilson_95_interval'][1], 'final_reward4_episodes': v['final_reward4_episodes']} for c, v in metrics.items()])
    write(output / 'episode-diagnostics.json', diagnostics)
    failures = []
    for condition, entries in diagnostics.items():
        for item in entries:
            if not item['success']:
                failures.append({'condition': condition, 'state_id': item['state_id'], 'max_reward': item['max_reward'], 'final_reward': item['final_reward'],
                                 'reward_based_stage': 'no_scored_contact' if item['max_reward'] == 0 else 'right_contact_lift_reached_transfer_not_reached',
                                 'first_scored_step': item['first_step_at_least_stage']['1'], 'first_lift_stage_step': item['first_step_at_least_stage']['2'],
                                 'last_positive_reward_step': item['last_positive_reward_step'], 'root_cause': 'not_established',
                                 'visual_review': 'see separate visual-review.json'})
    write_rows(output / 'failure-inventory.csv', failures)
    make_charts(output, comparison, pairs, states, diagnostics)
    # Review failed trained cases first, then fixed000/049/099 per condition, then all remaining media.
    tasks = [(c, i) for c in run_dirs for i, row in enumerate(rows[c])]
    def selected(c, i):
        return i in [0, 49, 99] or (c == 'trained_best' and rows[c][i]['success'] == 'False')
    tasks.sort(key=lambda item: (not selected(*item), item[0] != 'trained_best', item[1]))
    video_report = []
    for index, (condition, i) in enumerate(tasks, 1):
        item = decode_video(run_dirs[condition], rows[condition][i], diagnostics[condition][i], output, selected(condition, i))
        video_report.append(item)
        if index <= 9 or index % 20 == 0:
            print(f'VIDEO_AUDIT {index}/200 {condition} state{i:03d}', flush=True)
    require(sum(item['frames'] for item in video_report) == 80000, 'Total video frames mismatch')
    write(output / 'video-audit.json', video_report)
    after = {c: {f.name: digest(f) for f in p.iterdir() if f.is_file()} for c, p in run_dirs.items()}
    require(before == after, 'Input run artifacts changed during analysis')
    require(not {'torch', 'policy', 'sim_env', 'mujoco', 'dm_control'} & set(sys.modules), 'Unexpected model/simulator import')
    write(output / 'audit.json', {'status': 'NUMERIC_AND_MEDIA_AUDIT_PASSED', 'analysis_id': comparison['analysis_id'],
        'input_run_files_sha256': before, 'run_files_unchanged': True, 'paired_n': 100,
        'formal_episodes_completed': 200, 'control_steps': 80000, 'model_calls_in_existing_runs': 800,
        'verified_video_count': len(video_report), 'decoded_frames': 80000,
        'runtime_environments_identical': True, 'runtime_environment': environments[0],
        'visual_review': 'keyframes generated; see visual-review.json after assistant review',
        'analysis_source': str(Path(__file__).resolve()), 'analysis_source_sha256': digest(Path(__file__).resolve()),
        'new_rollouts_executed': 0, 'model_imported_or_loaded': False, 'simulator_created': False})
    write(output / 'manifest.json', {'purpose': 'offline_C3_analysis', 'artifacts_sha256': {
        p.name: digest(p) for p in sorted(output.iterdir()) if p.is_file() and p.name != 'manifest.json'}})
    print(json.dumps({'status': 'C3_OFFLINE_ANALYSIS_FINISHED', 'output_dir': str(output), 'paired_counts': counts,
                      'success_rate_difference_percentage_points': difference * 100, 'formal_evaluation_reexecuted': False}, indent=2), flush=True)


if __name__ == '__main__':
    main()
