#!/usr/bin/env python3
"""100 frozen-state ACT evaluator. Default is read-only; only --run executes rollouts."""
import argparse
import contextlib
import csv
import json
import os
from pathlib import Path
import sys
import traceback
sys.dont_write_bytecode = True
import day05_formal_common as common

EXTRA_FIELDS = ['state_id', 'condition', 'first_success_step_1_based', 'reward4_steps',
                'reward_dips_after_first_success', 'final_reward4_segment_start_step']


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[1])
    result.add_argument('--run-dir', type=Path, default=Path('outputs/outputs/outputs/EXP-001'))
    result.add_argument('--states-dir', type=Path, default=Path('outputs/EVAL-STATES-D5-TEST-v1'))
    result.add_argument('--baseline-dir', type=Path, default=Path('outputs/BASELINE-D5-UNTRAINED-SEED0-v1'))
    result.add_argument('--condition', choices=common.CONDITIONS, required=True)
    result.add_argument('--output-dir', type=Path, required=True)
    result.add_argument('--episodes', type=int, choices=[100], default=100)
    result.add_argument('--max-steps', type=int, choices=[400], default=400)
    result.add_argument('--mode', choices=['chunk'], default='chunk')
    flags = result.add_mutually_exclusive_group()
    flags.add_argument('--check-only', action='store_true')
    flags.add_argument('--run', action='store_true')
    return result


def episode_requests(states):
    """Never samples RNG; preserve the frozen list/order for both conditions."""
    for episode_id, entry in enumerate(states['episodes']):
        yield episode_id, entry['state_id'], entry['box_pose']


def reward_diagnostics(reward, np):
    common.require(reward.shape == (400,) and bool(np.isfinite(reward).all())
                   and bool(np.isin(reward, [0, 1, 2, 3, 4]).all()), 'Invalid complete-episode rewards')
    indices = np.flatnonzero(reward == 4)
    first = int(indices[0]) + 1 if len(indices) else None
    final_start = len(reward)
    while final_start > 0 and reward[final_start - 1] == 4:
        final_start -= 1
    return {'first_success_step_1_based': first, 'reward4_steps': int(len(indices)),
            'reward_dips_after_first_success': int(np.sum(reward[first - 1:] < 4)) if first else None,
            'final_reward4_segment_start_step': final_start + 1 if reward[-1] == 4 else None}


def preflight(args):
    root = args.project_root.resolve(strict=True)
    prefix = 'EVAL-D5-TRAINED-CHUNK-' if args.condition == 'trained_best' else 'EVAL-D5-UNTRAINED-CHUNK-'
    output = common.new_output(root, args.output_dir, prefix)
    bundle, config, stats = common.asset_bundle(root, args.run_dir)
    states_dir, baseline_dir = common.resolve(root, args.states_dir), common.resolve(root, args.baseline_dir)
    states, protocol = common.load_states(root, states_dir, bundle)
    baseline = common.load_baseline(root, baseline_dir, bundle, states_dir)
    checkpoint = (Path(bundle['assets']['policy_best.ckpt']['path']) if args.condition == 'trained_best'
                  else baseline_dir / 'policy_untrained.ckpt')
    protected = {item['path']: item['sha256'] for item in bundle['assets'].values()}
    protected[bundle['training_manifest']['path']] = bundle['training_manifest']['sha256']
    for directory in [states_dir, baseline_dir]:
        protected.update({str(p): common.digest(p) for p in directory.iterdir() if p.is_file()})
    protected.update({str(root / 'learning' / name): value for name, value in bundle['tool_sha256'].items()})
    report = {'status': 'FORMAL_CHECK_PASSED', 'project_root': str(root), 'condition': args.condition,
        'output_dir': str(output), 'output_created': False,
        'checkpoint': {'path': str(checkpoint), 'sha256': common.digest(checkpoint)},
        'initial_states': {'path': str(states_dir / 'initial_states.json'), 'sha256': common.digest(states_dir / 'initial_states.json'), 'count': 100},
        'protocol': protocol, 'protocol_path': str(states_dir / 'protocol.json'),
        'protocol_sha256': common.digest(states_dir / 'protocol.json'),
        'baseline_provenance': {'path': str(baseline_dir / 'initialization_provenance.json'),
                                'condition': baseline['condition'], 'task_optimizer_steps': 0,
                                'exact_historical_initial_checkpoint': False},
        'source_files_verified': 48, 'backbone_cache': bundle['backbone_cache'],
        'protected_files_sha256': protected, 'render_backend': bundle['render_backend'],
        'python_executable': sys.executable, 'model_loaded': False, 'checkpoint_tensor_loading': False,
        'forward_executed': False, 'simulator_created': False, 'state_sampler_executed': False,
        'rollouts_executed': 0, 'cuda_runtime_checked': False, 'task_success_rate': None,
        'checks_not_performed': ['checkpoint tensor loading', 'CUDA availability', 'forward', 'rendering', 'formal rollouts']}
    return report, config, stats, states


def inputs_unchanged(protected):
    return all(Path(name).is_file() and common.digest(Path(name)) == value for name, value in protected.items())


def execute(args, report, config, stats, states):
    """Only explicit --run reaches here. C1 tests never execute this real branch."""
    root, output = Path(report['project_root']), Path(report['output_dir'])
    output.mkdir(exist_ok=False)
    rows, env, error = [], None, None
    model_loaded = simulator_created = False
    all_completed = False
    with (output / 'run.log').open('x', encoding='utf-8') as log, contextlib.ExitStack() as stack:
        stack.enter_context(contextlib.redirect_stdout(common.debug.Tee(sys.stdout, log)))
        stack.enter_context(contextlib.redirect_stderr(common.debug.Tee(sys.stderr, log)))
        try:
            print(f"FORMAL_RUN_REQUESTED: {args.condition}; exactly100 frozen states", flush=True)
            common.new_json(output / 'preflight.json', report)
            common.new_json(output / 'eval_config.json', {'condition': args.condition, 'protocol': report['protocol'],
                'protocol_sha256': report['protocol_sha256'], 'initial_states_sha256': report['initial_states']['sha256'],
                'checkpoint': report['checkpoint'], 'protected_files_sha256': report['protected_files_sha256'],
                'formal_evaluation': True, 'preprocessing': 'Shared reviewed debug preprocessing; absolute targets; no extra clipping'})
            common.new_json(output / 'initial_states.json', states)
            os.environ.setdefault('MUJOCO_GL', report['render_backend'])
            os.environ.setdefault('PYOPENGL_PLATFORM', report['render_backend'])
            os.environ.setdefault('MPLBACKEND', 'Agg')
            import torch
            import numpy as np
            import cv2
            common.require(torch.cuda.is_available(), 'CUDA unavailable; no automatic CPU fallback')
            common.require(torch.hub.get_dir() == str(Path(report['backbone_cache']['path']).parents[1]), 'Runtime cache changed')
            common.seed_cpu(torch)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            policy = common.construct_cpu_policy(root, config, torch)
            state = torch.load(report['checkpoint']['path'], map_location='cpu', weights_only=True)
            common.require(isinstance(state, dict) and state and all(torch.is_tensor(v) and bool(torch.isfinite(v).all())
                            for v in state.values()), 'Invalid checkpoint tensors')
            policy.load_state_dict(state, strict=True)
            del state
            policy.cuda().eval()
            model_loaded = True
            common.new_json(output / 'environment_snapshot.json', {**common.environment_snapshot(),
                'gpu': torch.cuda.get_device_name(0), 'cuda_runtime': torch.version.cuda,
                'opencv': cv2.__version__, 'MUJOCO_GL': os.environ['MUJOCO_GL'],
                'PYOPENGL_PLATFORM': os.environ['PYOPENGL_PLATFORM'], 'tf32_matmul': False, 'tf32_cudnn': False})
            import sim_env
            common.require(Path(sim_env.__file__).resolve() == root / 'act/sim_env.py', 'Wrong simulator module')
            env = sim_env.make_sim_env(common.debug.TASK)
            simulator_created = True
            with (output / 'episodes.csv').open('x', newline='', encoding='utf-8') as handle:
                writer = csv.DictWriter(handle, fieldnames=common.debug.EPISODE_FIELDS + EXTRA_FIELDS)
                writer.writeheader()
                handle.flush()
                for episode_id, state_id, pose in episode_requests(states):
                    row, error = common.debug.run_episode(episode_id, pose, env, policy, stats, output, 400, torch, np, cv2)
                    row.update({name: None for name in EXTRA_FIELDS})
                    row.update(state_id=state_id, condition=args.condition)
                    if row['status'] == 'completed':
                        try:
                            with np.load(output / f'episode_{episode_id:03d}.npz', allow_pickle=False) as data:
                                row.update(reward_diagnostics(data['reward'], np))
                        except BaseException as exc:
                            error = exc
                            row.update(status='failed', success=None, error=f'{type(exc).__name__}: {exc}')
                    rows.append(row)
                    writer.writerow(row)
                    handle.flush()
                    print(json.dumps(row, ensure_ascii=False), flush=True)
                    if error is not None:
                        break
        except BaseException as exc:
            error = exc
            traceback.print_exc()
        finally:
            if env is not None:
                try:
                    common.debug.release_environment(env)
                except Exception as exc:
                    error = error or exc
                    traceback.print_exc()
            try:
                identity_ok = inputs_unchanged(report['protected_files_sha256'])
            except Exception as exc:
                identity_ok = False
                error = error or exc
            if not identity_ok:
                error = error or RuntimeError('Frozen input/source files changed')
            completed = sum(row['status'] == 'completed' for row in rows)
            successes = sum(row['status'] == 'completed' and row['success'] for row in rows)
            all_completed = error is None and completed == 100
            common.new_json(output / 'summary.json', {'status': 'completed' if all_completed else 'failed_or_interrupted',
                'condition': args.condition, 'formal_evaluation': True, 'requested_episodes': 100,
                'attempted_episodes': len(rows), 'completed_episodes': completed,
                'failed_episodes': len(rows) - completed, 'not_attempted_episodes': 100 - len(rows),
                'successes_among_completed': successes,
                'task_success_rate': successes / 100 if all_completed else None,
                'wilson_95_interval': common.wilson(successes, 100) if all_completed else None,
                'initial_states_sha256': report['initial_states']['sha256'],
                'protocol_sha256': report['protocol_sha256'], 'checkpoint': report['checkpoint'],
                'input_files_unchanged': identity_ok, 'model_loaded': model_loaded,
                'simulator_created': simulator_created, 'state_sampler_executed': False,
                'error': None if error is None else f'{type(error).__name__}: {error}'})
            print(f"FORMAL {'COMPLETED' if all_completed else 'FAILED/INTERRUPTED'}: {completed}/100 complete", flush=True)
    common.save_manifest(output, 'formal_evaluation_' + args.condition)
    return 0 if all_completed else (130 if isinstance(error, KeyboardInterrupt) else 1)


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        report, config, stats, states = preflight(args)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if not args.run:
            print('CHECK_ONLY: no model/tensor load, forward, CUDA check, simulator, state sampling, output creation or rollout.')
            return 0
        return execute(args, report, config, stats, states)
    except Exception as exc:
        print(f'ERROR: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
