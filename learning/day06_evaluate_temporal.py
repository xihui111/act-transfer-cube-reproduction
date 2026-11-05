#!/usr/bin/env python3
"""Day6 temporal-ensemble evaluator. Default check-only; no runtime work without --run."""
import argparse
import contextlib
import csv
import json
import math
import os
from pathlib import Path
import sys
import traceback
sys.dont_write_bytecode = True
import day05_formal_common as common
import day05_evaluate_formal as formal
import day05_check_formal_results as checker
from day06_temporal_aggregation import TemporalEnsembler

CONDITION = 'trained_best_temporal_agg'
METHOD = {'mode': 'temporal_agg', 'query_frequency': 1, 'chunk_size': 100,
          'action_dim': 14, 'decay': .01, 'weight_order': 'oldest_to_newest',
          'weight_formula': 'exp(-0.01*rank); normalize over valid candidates',
          'candidate_index': 'prediction_from_s[t-s] for max(0,t-99)<=s<=t',
          'validity': 'explicit origin and horizon; zero values are valid',
          'accumulation_dtype': 'float64', 'output_dtype': 'float32',
          'max_buffered_chunks': 100, 'expected_calls_per_episode': 400}
NEW_TOOLS = ['day06_temporal_aggregation.py', 'day06_evaluate_temporal.py']
FIELDS = common.debug.EPISODE_FIELDS + formal.EXTRA_FIELDS + ['mode']


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[1])
    result.add_argument('--run-dir', type=Path, default=Path('outputs/outputs/outputs/EXP-001'))
    result.add_argument('--states-dir', type=Path, default=Path('outputs/EVAL-STATES-D5-TEST-v1'))
    result.add_argument('--baseline-run', type=Path, default=Path('outputs/EVAL-D5-TRAINED-CHUNK-100-v1'))
    result.add_argument('--protocol-dir', type=Path, default=Path('outputs/PROTOCOL-D6-AGG-v1'))
    result.add_argument('--output-dir', type=Path, default=Path('outputs/EVAL-D6-TRAINED-TEMPORAL-100-v1'))
    result.add_argument('--episodes', type=int, choices=[100], default=100)
    result.add_argument('--max-steps', type=int, choices=[400], default=400)
    result.add_argument('--mode', choices=['temporal_agg'], default='temporal_agg')
    result.add_argument('--temporal-decay', type=float, choices=[.01], default=.01)
    flags = result.add_mutually_exclusive_group()
    flags.add_argument('--prepare-protocol', action='store_true')
    flags.add_argument('--check-only', action='store_true')
    flags.add_argument('--run', action='store_true')
    return result


def assets(args):
    root = args.project_root.resolve(strict=True)
    bundle, config, stats = common.asset_bundle(root, args.run_dir)
    states_dir = common.resolve(root, args.states_dir)
    states, state_protocol = common.load_states(root, states_dir, bundle)
    baseline = common.resolve(root, args.baseline_run)
    acceptance = checker.inspect(baseline, 'trained_best')  # Existing results only, not a new rollout.
    previous_audit_path = root / 'outputs/ANALYSIS-D5-C3-v1/audit.json'
    previous_audit = common.read_json(previous_audit_path)
    common.require(previous_audit['status'] == 'C2_C3_ACCEPTED', 'Use the accepted C3 baseline')
    expected = previous_audit['input_run_files_sha256']['trained_best']
    actual = {p.name: common.digest(p) for p in baseline.iterdir() if p.is_file()}
    common.require(actual == expected, 'Chunk reference changed from C3 acceptance')
    previous = common.read_json(baseline / 'preflight.json')
    common.require(previous['checkpoint']['sha256'] == bundle['assets']['policy_best.ckpt']['sha256'], 'Checkpoint differs from chunk reference')
    common.require(previous['initial_states']['sha256'] == common.digest(states_dir / 'initial_states.json')
                   and previous['protocol_sha256'] == common.digest(states_dir / 'protocol.json'), 'State reference differs')
    common.require(previous['render_backend'] == bundle['render_backend'], 'Match the chunk rendering backend')
    common.require(common.read_json(baseline / 'environment_snapshot.json')['packages'] == bundle['environment_packages'], 'Package environment differs')
    implementations = {name: common.digest(root / 'learning' / name) for name in NEW_TOOLS + ['day05_check_formal_results.py']}
    reuse = {'baseline_run': str(baseline), 'baseline_manifest_sha256': actual['manifest.json'],
             'baseline_summary_sha256': actual['summary.json'], 'baseline_csv_sha256': actual['episodes.csv'],
             'accepted_audit': {'path': str(previous_audit_path), 'sha256': common.digest(previous_audit_path)},
             'checkpoint_sha256': previous['checkpoint']['sha256'], 'initial_states_sha256': acceptance['initial_states_sha256'],
             'source_protocol_sha256': acceptance['protocol_sha256'], 'task_success_rate': acceptance['task_success_rate'],
             'episodes': 100, 'steps_per_episode': 400, 'model_calls_per_episode': 4, 'baseline_reexecuted': False}
    protocol = {'schema_version': 1, 'purpose': 'day6_execution_mode_comparison', 'task': common.debug.TASK,
                'condition': CONDITION, 'episodes': 100, 'max_steps': 400, 'policy_seed': 0,
                'success_rule': state_protocol['evaluation']['success_rule'], 'method': METHOD,
                'checkpoint': bundle['assets']['policy_best.ckpt'], 'input_assets': bundle['assets'],
                'initial_states': {'path': str(states_dir / 'initial_states.json'), 'sha256': acceptance['initial_states_sha256'], 'count': 100},
                'reference_state_protocol_sha256': acceptance['protocol_sha256'],
                'baseline_reuse': reuse, 'old_tool_sha256': bundle['tool_sha256'],
                'implementation_sha256': implementations, 'environment_packages': bundle['environment_packages'],
                'render_backend': bundle['render_backend'], 'no_test_based_coefficient_tuning': True,
                'timing': {'measured_in_this_stage': False, 'separate_forward_benchmark_required': True,
                           'planned_warmup_calls_min': 20, 'planned_measured_calls_min': 100,
                           'old_chunk_forward_times_available': False}}
    return root, bundle, config, stats, states, protocol, reuse


def prepare_protocol(args):
    root, _, _, _, _, protocol, reuse = assets(args)
    target = common.new_output(root, args.protocol_dir, 'PROTOCOL-D6-AGG-')
    target.mkdir(exist_ok=False)
    common.new_json(target / 'protocol.json', protocol)
    common.new_json(target / 'baseline-reuse.json', reuse)
    common.save_manifest(target, 'day6_temporal_protocol')
    return {'status': 'DAY6_PROTOCOL_PREPARED', 'protocol_dir': str(target),
            'day6_protocol_sha256': common.digest(target / 'protocol.json'),
            'model_loaded': False, 'forward_executed': False, 'simulator_created': False,
            'state_sampler_executed': False, 'baseline_reexecuted': False, 'rollouts_executed': 0}


def preflight(args):
    root, bundle, config, stats, states, expected, reuse = assets(args)
    protocol_dir = common.resolve(root, args.protocol_dir)
    common.verify_manifest(protocol_dir, 'day6_temporal_protocol', ['protocol.json', 'baseline-reuse.json'])
    protocol = common.read_json(protocol_dir / 'protocol.json')
    common.require(protocol == expected and common.read_json(protocol_dir / 'baseline-reuse.json') == reuse,
                   'Frozen Day6 contract changed; do not modify coefficients/reference assets')
    output = common.new_output(root, args.output_dir, 'EVAL-D6-TRAINED-TEMPORAL-')
    baseline_preflight = common.read_json(Path(reuse['baseline_run']) / 'preflight.json')
    protected = dict(baseline_preflight['protected_files_sha256'])
    protected.update({str(root / 'learning' / k): v for k, v in protocol['implementation_sha256'].items()})
    protected.update({str(p): common.digest(p) for p in protocol_dir.iterdir() if p.is_file()})
    protected[reuse['accepted_audit']['path']] = reuse['accepted_audit']['sha256']
    for name in ['manifest.json', 'summary.json', 'episodes.csv', 'environment_snapshot.json', 'initial_states.json', 'eval_config.json']:
        p = Path(reuse['baseline_run']) / name
        protected[str(p)] = common.digest(p)
    report = {'status': 'DAY6_CHECK_PASSED', 'condition': CONDITION, 'project_root': str(root),
              'output_dir': str(output), 'output_created': False, 'protocol_dir': str(protocol_dir),
              'day6_protocol_sha256': common.digest(protocol_dir / 'protocol.json'), 'protocol': protocol,
              'checkpoint': bundle['assets']['policy_best.ckpt'], 'initial_states': protocol['initial_states'],
              'baseline_reuse': reuse, 'source_files_verified': 48, 'backbone_cache': bundle['backbone_cache'],
              'protected_files_sha256': protected, 'render_backend': bundle['render_backend'],
              'expected_new_mode_calls_per_complete_episode': 400, 'expected_new_mode_calls_total': 40000,
              'model_imported_or_loaded': False, 'checkpoint_tensor_loading': False, 'forward_executed': False,
              'simulator_created': False, 'state_sampler_executed': False, 'baseline_reexecuted': False,
              'rollouts_executed': 0, 'cuda_runtime_checked': False, 'new_mode_task_success_rate': None,
              'timing_measured': False, 'checks_not_performed': ['model loading', 'CUDA', 'forward', 'rendering', 'real rollouts', 'timing']}
    return report, config, stats, states


def run_episode(episode_id, pose, env, policy, stats, output, torch, np, cv2):
    from sim_env import BOX_POSE
    prefix = output / f'episode_{episode_id:03d}'
    row = dict.fromkeys(common.debug.EPISODE_FIELDS)
    row.update(episode_id=episode_id, status='failed', steps=0, model_calls=0,
               video_path=str(prefix.with_suffix('.mp4')), error='')
    data = {k: [] for k in ['qpos', 'normalized_qpos', 'normalized_action', 'action', 'reward', 'predicted_chunks',
                            'aggregation_counts', 'aggregation_origin_steps', 'aggregation_offsets', 'aggregation_weights']}
    writer, error, terminal = None, None, None
    ensemble = TemporalEnsembler()
    try:
        BOX_POSE[0] = np.asarray(pose, dtype=np.float64).copy()
        timestep = env.reset()
        actual = np.asarray(timestep.observation['env_state'])
        common.new_json(Path(str(prefix) + '-reset.json'), {'episode_id': episode_id, 'requested_box_pose': pose,
            'actual_box_pose': actual.tolist(), 'qpos': timestep.observation['qpos'].tolist()})
        common.require(actual.shape == (7,) and np.allclose(actual, pose, rtol=0, atol=1e-8), 'Wrong reset pose')
        writer = cv2.VideoWriter(row['video_path'], cv2.VideoWriter_fourcc(*'mp4v'), 50., (640, 480))
        common.require(writer.isOpened(), 'Cannot create MP4')
        with torch.inference_mode():
            for t in range(400):
                image, qpos = common.debug.observation_arrays(timestep.observation, np)
                normalized = common.debug.normalize_qpos(qpos, stats, np)
                image_tensor = torch.from_numpy(common.debug.image_to_batch(image, np)).cuda()
                qpos_tensor = torch.from_numpy(normalized).unsqueeze(0).cuda()
                row['model_calls'] += 1
                prediction = policy(qpos_tensor, image_tensor)
                common.require(tuple(prediction.shape) == (1, 100, 14) and bool(torch.isfinite(prediction).all()), 'Invalid policy output')
                chunk = prediction[0].cpu().numpy().copy()
                raw, trace = ensemble.push(t, chunk)
                data['predicted_chunks'].append(chunk)
                action = common.debug.denormalize_action(raw, stats, np)
                next_timestep = env.step(action)
                row['steps'] += 1
                for key, value in [('qpos', qpos.copy()), ('normalized_qpos', normalized.copy()),
                                   ('normalized_action', raw.copy()), ('action', action.copy()),
                                   ('aggregation_counts', trace['count']), ('aggregation_origin_steps', trace['origin_steps']),
                                   ('aggregation_offsets', trace['offsets']), ('aggregation_weights', trace['weights'])]:
                    data[key].append(value)
                writer.write(np.ascontiguousarray(image[:, :, ::-1]))
                reward = float(next_timestep.reward) if next_timestep.reward is not None else float('nan')
                data['reward'].append(reward)
                common.require(math.isfinite(reward) and reward in range(5), 'Invalid stage reward')
                timestep = next_timestep
                terminal = np.asarray(timestep.observation['images']['top'])
        common.require(row['steps'] == row['model_calls'] == 400, 'Incomplete step/query count')
        row.update(status='completed', max_reward=max(data['reward']), final_reward=data['reward'][-1],
                   **{'return': float(sum(data['reward']))}, success=max(data['reward']) == 4)
    except BaseException as exc:
        error = exc
        traceback.print_exc()
    finally:
        if writer is not None:
            writer.release()
        arrays = {}
        for key in ['qpos', 'normalized_qpos', 'normalized_action', 'action']:
            arrays[key] = np.asarray(data[key], dtype=np.float32 if key != 'qpos' else np.float64).reshape(-1, 14)
        arrays.update(reward=np.asarray(data['reward'], dtype=np.float32),
                      predicted_chunks=np.asarray(data['predicted_chunks'], dtype=np.float32).reshape(-1, 100, 14),
                      initial_box_pose=np.asarray(pose), aggregation_counts=np.asarray(data['aggregation_counts'], dtype=np.int32),
                      aggregation_origin_steps=np.asarray(data['aggregation_origin_steps'], dtype=np.int32).reshape(-1, 100),
                      aggregation_offsets=np.asarray(data['aggregation_offsets'], dtype=np.int32).reshape(-1, 100),
                      aggregation_weights=np.asarray(data['aggregation_weights'], dtype=np.float64).reshape(-1, 100))
        with prefix.with_suffix('.npz').open('xb') as stream:
            np.savez_compressed(stream, **arrays)
        if terminal is not None and not cv2.imwrite(str(prefix) + '-final.png', np.ascontiguousarray(terminal[:, :, ::-1])):
            error = error or RuntimeError('Cannot save terminal PNG')
    if error is None:
        try:
            common.debug.verify_video(prefix.with_suffix('.mp4'), 400, cv2)
        except BaseException as exc:
            error = exc
    if error is not None:
        row.update(status='failed', success=None, error=f'{type(error).__name__}: {error}')
    return row, error


def execute(args, report, config, stats, states):
    root, output = Path(report['project_root']), Path(report['output_dir'])
    output.mkdir(exist_ok=False)
    rows, env, error = [], None, None
    attempted = 0
    model_loaded = simulator_created = False
    all_completed = False
    with (output / 'run.log').open('x', encoding='utf-8') as log, contextlib.ExitStack() as stack:
        stack.enter_context(contextlib.redirect_stdout(common.debug.Tee(sys.stdout, log)))
        stack.enter_context(contextlib.redirect_stderr(common.debug.Tee(sys.stderr, log)))
        try:
            print('DAY6_RUN_REQUESTED: trained_best_temporal_agg; 100 frozen states', flush=True)
            common.new_json(output / 'preflight.json', report)
            common.new_json(output / 'eval_config.json', report['protocol'])
            common.new_json(output / 'initial_states.json', states)
            for name, value in [('MUJOCO_GL', report['render_backend']), ('PYOPENGL_PLATFORM', report['render_backend']), ('MPLBACKEND', 'Agg')]:
                os.environ.setdefault(name, value)
            import torch
            import numpy as np
            import cv2
            common.require(torch.cuda.is_available(), 'CUDA unavailable; no CPU fallback')
            common.require(torch.hub.get_dir() == str(Path(report['backbone_cache']['path']).parents[1]), 'Torch cache changed')
            common.seed_cpu(torch)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            policy = common.construct_cpu_policy(root, config, torch)
            weights = torch.load(report['checkpoint']['path'], map_location='cpu', weights_only=True)
            common.require(isinstance(weights, dict) and weights and all(torch.is_tensor(v) and bool(torch.isfinite(v).all()) for v in weights.values()), 'Invalid checkpoint')
            policy.load_state_dict(weights, strict=True)
            del weights
            policy.cuda().eval()
            model_loaded = True
            common.new_json(output / 'environment_snapshot.json', {**common.environment_snapshot(), 'gpu': torch.cuda.get_device_name(0),
                'cuda_runtime': torch.version.cuda, 'opencv': cv2.__version__, 'MUJOCO_GL': os.environ['MUJOCO_GL'],
                'PYOPENGL_PLATFORM': os.environ['PYOPENGL_PLATFORM'], 'tf32_matmul': False, 'tf32_cudnn': False})
            import sim_env
            common.require(Path(sim_env.__file__).resolve() == root / 'act/sim_env.py', 'Wrong simulator module')
            env = sim_env.make_sim_env(common.debug.TASK)
            simulator_created = True
            with (output / 'episodes.csv').open('x', newline='', encoding='utf-8') as stream:
                writer = csv.DictWriter(stream, fieldnames=FIELDS)
                writer.writeheader(); stream.flush()
                for episode_id, state_id, pose in formal.episode_requests(states):
                    attempted += 1
                    row, error = run_episode(episode_id, pose, env, policy, stats, output, torch, np, cv2)
                    row.update({key: None for key in formal.EXTRA_FIELDS})
                    row.update(state_id=state_id, condition=CONDITION, mode='temporal_agg')
                    if row['status'] == 'completed':
                        with np.load(output / f'episode_{episode_id:03d}.npz', allow_pickle=False) as data:
                            row.update(formal.reward_diagnostics(data['reward'], np))
                    rows.append(row); writer.writerow(row); stream.flush()
                    print(json.dumps(row, ensure_ascii=False), flush=True)
                    if error is not None: break
        except BaseException as exc:
            error = exc
            traceback.print_exc()
        finally:
            if env is not None:
                try: common.debug.release_environment(env)
                except Exception as exc: error = error or exc
            identity_ok = False
            try:
                identity_ok = formal.inputs_unchanged(report['protected_files_sha256'])
                # Verify all reused chunk artifacts once more, not only its summary.
                baseline = Path(report['baseline_reuse']['baseline_run'])
                expected = common.read_json(report['baseline_reuse']['accepted_audit']['path'])['input_run_files_sha256']['trained_best']
                identity_ok = identity_ok and {p.name: common.digest(p) for p in baseline.iterdir() if p.is_file()} == expected
            except Exception as exc: error = error or exc
            if not identity_ok: error = error or RuntimeError('Frozen inputs or reused baseline changed')
            completed = sum(r['status'] == 'completed' for r in rows)
            successes = sum(r['status'] == 'completed' and r['success'] for r in rows)
            all_completed = error is None and completed == 100
            common.new_json(output / 'summary.json', {'status': 'completed' if all_completed else 'failed_or_interrupted',
                'condition': CONDITION, 'mode': 'temporal_agg', 'requested_episodes': 100, 'attempted_episodes': attempted,
                'completed_episodes': completed, 'failed_episodes': attempted - completed, 'not_attempted_episodes': 100 - attempted,
                'recorded_rows': len(rows), 'counter_scope': 'all calls/steps on completion; recorded rows only if incomplete',
                'successes_among_completed': successes, 'task_success_rate': successes / 100 if all_completed else None,
                'wilson_95_interval': common.wilson(successes, 100) if all_completed else None,
                'model_calls': sum(r['model_calls'] for r in rows), 'control_steps': sum(r['steps'] for r in rows),
                'initial_states_sha256': report['initial_states']['sha256'], 'checkpoint': report['checkpoint'],
                'day6_protocol_sha256': report['day6_protocol_sha256'], 'baseline_reexecuted': False,
                'input_files_unchanged': identity_ok, 'model_loaded': model_loaded, 'simulator_created': simulator_created,
                'timing_measured': False, 'error': None if error is None else f'{type(error).__name__}: {error}'})
            print(f"DAY6 {'COMPLETED' if all_completed else 'FAILED/INTERRUPTED'}: {completed}/100 complete", flush=True)
    common.save_manifest(output, 'day6_temporal_evaluation')
    return 0 if all_completed else (130 if isinstance(error, KeyboardInterrupt) else 1)


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.prepare_protocol:
            print(json.dumps(prepare_protocol(args), ensure_ascii=False, indent=2))
            return 0
        report, config, stats, states = preflight(args)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if not args.run:
            print('CHECK_ONLY: no model import/load, forward, simulator, state sampling, baseline rerun, output creation or timing.')
            return 0
        return execute(args, report, config, stats, states)
    except Exception as exc:
        print(f'ERROR: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
