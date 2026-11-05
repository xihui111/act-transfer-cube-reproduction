#!/usr/bin/env python3
"""Day6 no-real-rollout checks: pure arrays, fake runtime and actual read-only preflight."""
import argparse
import contextlib
import copy
import importlib.abc
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
from unittest.mock import patch
sys.dont_write_bytecode = True
import numpy as np
import day06_evaluate_temporal as d6
from day06_temporal_aggregation import TemporalEnsembler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pure-only', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    passed = []
    def check(name, condition):
        if not condition: raise AssertionError(name)
        passed.append(name)
    def rejects(name, function):
        try: function()
        except (ValueError, FileExistsError, FileNotFoundError): passed.append(name)
        else: raise AssertionError('Expected rejection: ' + name)

    e = TemporalEnsembler(3, 1)
    first, trace = e.push(0, np.array([[10], [20], [30]], np.float32))
    second, trace = e.push(1, np.array([[100], [200], [300]], np.float32))
    reference = (20 + 100 * np.exp(-.01)) / (1 + np.exp(-.01))
    check('same_control_time_alignment_uses20_and100', np.isclose(second[0], reference))
    check('official_oldest_candidate_has_larger_weight', trace['weights'][0] > trace['weights'][1])
    check('first_step_single_candidate', first[0] == 10)
    z = TemporalEnsembler(2, 2)
    _, meta = z.push(0, np.zeros((2, 2), np.float32))
    action, meta = z.push(1, np.ones((2, 2), np.float32))
    check('valid_zero_prediction_not_filtered', meta['count'] == 2 and np.allclose(action, np.exp(-.01) / (1 + np.exp(-.01))))
    mixed = TemporalEnsembler(2, 2)
    mixed.push(0, np.array([[0, 2], [0, 4]], np.float32))
    _, meta = mixed.push(1, np.ones((2, 2), np.float32))
    check('partially_zero_vector_remains_valid', meta['count'] == 2)
    uniform = TemporalEnsembler(2, 1, decay=0)
    uniform.push(0, np.array([[1], [4]], np.float32))
    result, _ = uniform.push(1, np.array([[8], [9]], np.float32))
    check('zero_decay_arithmetic_mean', result[0] == 6)
    copied = TemporalEnsembler(2, 1)
    mutable = np.array([[1], [2]], np.float32)
    copied.push(0, mutable); mutable[:] = 10000
    result, _ = copied.push(1, np.array([[4], [5]], np.float32))
    check('buffer_owns_copy_not_mutable_input', np.isclose(result[0], (2 + 4 * np.exp(-.01)) / (1 + np.exp(-.01))))
    e.reset()
    result, meta = e.push(0, np.zeros((3, 1), np.float32))
    check('reset_clears_previous_episode', result[0] == 0 and meta['count'] == 1)
    for name, bad in [('nan', np.full((100, 14), np.nan, np.float32)),
                      ('inf', np.full((100, 14), np.inf, np.float32)),
                      ('wrong_shape', np.zeros((99, 14), np.float32)),
                      ('wrong_dtype', np.zeros((100, 14), np.float64))]:
        rejects('reject_' + name, lambda bad=bad: TemporalEnsembler().push(0, bad))
    rejects('reject_skipped_step', lambda: TemporalEnsembler().push(1, np.zeros((100, 14), np.float32)))
    duplicate = TemporalEnsembler(); duplicate.push(0, np.zeros((100, 14), np.float32))
    rejects('reject_duplicate_step', lambda: duplicate.push(0, np.zeros((100, 14), np.float32)))
    rejects('reject_negative_decay', lambda: TemporalEnsembler(decay=-.1))
    rejects('reject_nan_decay', lambda: TemporalEnsembler(decay=float('nan')))
    rejects('reject_invalid_horizon', lambda: TemporalEnsembler(chunk_size=0))
    schedule = TemporalEnsembler()
    saved = []
    for t in range(400):
        prediction = np.tile((np.arange(100, dtype=np.float32) + np.float32(t * 1000))[:, None], (1, 14))
        saved.append(prediction)
        result, meta = schedule.push(t, prediction)
        origins = np.arange(max(0, t - 99), t + 1)
        w = np.exp(-.01 * np.arange(len(origins))); w /= w.sum()
        expected = sum(saved[int(s)][t - s].astype(np.float64) * weight for s, weight in zip(origins, w)).astype(np.float32)
        if not np.array_equal(result, expected): raise AssertionError('400step reference mismatch')
        if not (meta['count'] == min(t + 1, 100) and np.array_equal(meta['origin_steps'][:len(origins)], origins)
                and np.array_equal(meta['offsets'][:len(origins)], t - origins)
                and np.all(meta['weights'][len(origins):] == 0) and abs(meta['weights'].sum() - 1) < 1e-12):
            raise AssertionError('Causal trace mismatch')
    check('400step_dense_reference_no_future_predictions', True)
    check('bounded100_chunks_and_expired_origin_eviction', len(schedule._chunks) == 100 and schedule._chunks[0][0] == 300)
    check('output_and_accumulation_dtypes', result.dtype == np.float32 and meta['weights'].dtype == np.float64)

    # Actual new episode loop with fake model/tensors/environment/video; zero real runtime imports.
    fake_sim = types.ModuleType('sim_env'); fake_sim.BOX_POSE = [None]
    class Tensor:
        def __init__(self, a): self.a = a
        @property
        def shape(self): return self.a.shape
        def cuda(self): return self
        def unsqueeze(self, axis): return Tensor(np.expand_dims(self.a, axis))
        def cpu(self): return self
        def numpy(self): return self.a
        def __getitem__(self, key): return Tensor(self.a[key])
    fake_torch = types.SimpleNamespace(from_numpy=Tensor, isfinite=lambda x: np.isfinite(x.a), inference_mode=contextlib.nullcontext)
    frame = np.zeros((480, 640, 3), np.uint8); frame[0, 0] = 255
    writers = {}
    class Writer:
        def __init__(self, path, *args): self.path, self.count = path, 0; writers[path] = self
        def isOpened(self): return True
        def write(self, image): self.count += 1
        def release(self): Path(self.path).write_bytes(b'fake video fixture, not real media')
    def imwrite(path, array): Path(path).write_bytes(b'fake PNG fixture'); return True
    fake_cv2 = types.SimpleNamespace(VideoWriter=Writer, VideoWriter_fourcc=lambda *x: 0, imwrite=imwrite)
    class Env:
        def __init__(self, fail_after=None): self.calls=0; self.fail_after=fail_after
        def observe(self): return {'env_state': np.asarray(fake_sim.BOX_POSE[0]), 'qpos': np.zeros(14), 'images': {'top': frame}}
        def reset(self): self.calls=0; return types.SimpleNamespace(observation=self.observe())
        def step(self, action):
            if self.calls == self.fail_after: raise RuntimeError('intentional fake step failure')
            self.calls += 1
            return types.SimpleNamespace(observation=self.observe(), reward=0.)
    class Policy:
        def __init__(self): self.calls=0
        def __call__(self, qpos, image):
            t=self.calls; self.calls+=1
            return Tensor(np.tile((np.arange(100, dtype=np.float32) * .001 + t * .01)[:, None], (1, 14))[None])
    stats = {k: np.zeros(14, np.float32) if k.endswith('mean') else np.ones(14, np.float32)
             for k in ['qpos_mean', 'qpos_std', 'action_mean', 'action_std']}
    with tempfile.TemporaryDirectory(prefix='D6-FAKE-LOOP-', dir=root / 'outputs') as tmp:
        output = Path(tmp)
        def verify(path, count, cv):
            if writers[str(path)].count != count: raise AssertionError('Fake frame count mismatch')
        with patch.dict(sys.modules, {'sim_env': fake_sim}), patch.object(d6.common.debug, 'verify_video', side_effect=verify):
            model, env = Policy(), Env()
            row, error = d6.run_episode(0, [.1, .5, .05, 1, 0, 0, 0], env, model, stats, output, fake_torch, np, fake_cv2)
            check('actual_loop_with_fakes_400_queries_400_steps', error is None and row['status'] == 'completed'
                  and row['model_calls'] == model.calls == env.calls == row['steps'] == 400)
            check('fake_zero_reward_is_valid_task_failure', row['success'] is False)
            with np.load(output / 'episode_000.npz', allow_pickle=False) as data:
                check('record400_prediction_chunks', data['predicted_chunks'].shape == (400, 100, 14))
                check('record_all_aggregation_trace_arrays', data['aggregation_weights'].shape == (400, 100)
                      and np.array_equal(data['aggregation_counts'], np.minimum(np.arange(400) + 1, 100)))
                reconstructed = TemporalEnsembler()
                for t, chunk in enumerate(data['predicted_chunks']):
                    actual, trace = reconstructed.push(t, chunk)
                    if not np.array_equal(actual, data['normalized_action'][t]): raise AssertionError('Saved aggregated action mismatch')
                    for key, src in [('aggregation_weights', 'weights'), ('aggregation_origin_steps', 'origin_steps'), ('aggregation_offsets', 'offsets')]:
                        if not np.array_equal(data[key][t], trace[src]): raise AssertionError('Saved trace mismatch')
                check('saved_actions_and_traces_independently_reconstructed', True)
            with contextlib.redirect_stderr(io.StringIO()):
                bad_row, error = d6.run_episode(1, [.1, .5, .05, 1, 0, 0, 0], Env(fail_after=5), Policy(), stats, output, fake_torch, np, fake_cv2)
            check('fake_technical_error_preserved_no_retry', bad_row['status'] == 'failed' and bad_row['steps'] == 5
                  and bad_row['model_calls'] == 6 and bad_row['success'] is None and error is not None)
            with np.load(output / 'episode_001.npz', allow_pickle=False) as data:
                check('partial_numeric_evidence_preserved', data['qpos'].shape == (5, 14) and data['predicted_chunks'].shape[0] == 6)

    with patch.object(d6, 'preflight', return_value=({'fixture': True}, {}, {}, {})), patch.object(d6, 'execute', return_value=91) as execute:
        with contextlib.redirect_stdout(io.StringIO()):
            check('default_check_only_never_executes', d6.main([]) == 0)
            check('explicit_check_only_never_executes', d6.main(['--check-only']) == 0)
            check('no_execute_calls_from_checks', execute.call_count == 0)
            check('run_routes_to_mock_only', d6.main(['--run']) == 91 and execute.call_count == 1)
    for invalid in [['--temporal-decay', '.02'], ['--mode', 'chunk'], ['--episodes', '3'],
                    ['--max-steps', '401'], ['--check-only', '--run'], ['--prepare-protocol', '--run']]:
        with contextlib.redirect_stderr(io.StringIO()):
            try: d6.parser().parse_args(invalid)
            except SystemExit as exc: check('reject_invalid_cli_' + '_'.join(invalid), exc.code == 2)
            else: raise AssertionError(invalid)

    if not args.pure_only:
        params = d6.parser().parse_args([])
        report, _, _, _ = d6.preflight(params)
        check('actual_preflight_reuses_accepted97_of100_chunk', report['baseline_reuse']['task_success_rate'] == .97
              and report['baseline_reuse']['baseline_reexecuted'] is False)
        check('same_checkpoint_and100_states', report['checkpoint']['sha256'] == d6.checker.CHECKPOINTS['trained_best']
              and report['initial_states']['sha256'] == d6.checker.STATES_SHA)
        check('new_mode_has400_calls_no_new_rollouts', report['expected_new_mode_calls_per_complete_episode'] == 400
              and report['rollouts_executed'] == 0 and report['new_mode_task_success_rate'] is None)
        with tempfile.TemporaryDirectory(prefix='D6-CONTRACT-', dir=root / 'outputs') as tmp:
            scratch = Path(tmp)
            source = root / 'outputs/PROTOCOL-D6-AGG-v1'
            copied_protocol = scratch / 'protocol'; shutil.copytree(source, copied_protocol)
            params.protocol_dir = copied_protocol
            p = d6.common.read_json(copied_protocol / 'protocol.json')
            p['method']['weight_order'] = 'newest_to_oldest'
            (copied_protocol / 'protocol.json').write_text(json.dumps(p))
            manifest = d6.common.read_json(copied_protocol / 'manifest.json')
            manifest['artifacts_sha256']['protocol.json'] = d6.common.digest(copied_protocol / 'protocol.json')
            (copied_protocol / 'manifest.json').write_text(json.dumps(manifest))
            cached = d6.assets(params)
            with patch.object(d6, 'assets', return_value=cached):
                rejects('reject_changed_weight_direction_even_with_new_manifest', lambda: d6.preflight(params))
            params.protocol_dir = source
            for kind in ['directory', 'file', 'dangling_symlink']:
                target = root / 'outputs' / ('EVAL-D6-TRAINED-TEMPORAL-' + scratch.name + '-' + kind)
                if kind == 'directory': target.mkdir()
                elif kind == 'file': target.write_text('fixture')
                else: target.symlink_to(scratch / 'missing')
                params.output_dir = target
                try:
                    with patch.object(d6, 'assets', return_value=cached): rejects('reject_existing_' + kind, lambda: d6.preflight(params))
                finally:
                    if kind == 'directory': target.rmdir()
                    else: target.unlink()
        guard = '''import importlib.abc,sys
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname.split('.')[0] in {'torch','torchvision','policy','sim_env','mujoco','dm_control','cv2'}:
            raise AssertionError('Forbidden runtime import: '+fullname)
sys.meta_path.insert(0,Guard())
sys.path.insert(0,sys.argv[1])
import day06_evaluate_temporal as d
raise SystemExit(d.main(['--check-only']))
'''
        proc = subprocess.run([sys.executable, '-B', '-c', guard, str(root / 'learning')], cwd=root, text=True, capture_output=True)
        check('guarded_real_check_imports_no_model_or_simulator', proc.returncode == 0)
        if proc.returncode: raise AssertionError(proc.stderr)
        check('real_preflight_created_no_evaluation_directory', not (root / 'outputs/EVAL-D6-TRAINED-TEMPORAL-100-v1').exists())

    check('no_real_runtime_modules_imported', not {'torch', 'policy', 'sim_env', 'mujoco', 'dm_control', 'cv2'} & set(sys.modules))
    print(json.dumps({'status': 'DAY6_NO_ROLLOUT_CHECKS_PASSED', 'checks_passed': len(passed), 'checks': passed,
        'scope': 'pure_and_fake_loop' if args.pure_only else 'pure_fake_and_actual_preflight',
        'fake_complete_loop_steps': 400, 'fake_partial_loop_steps': 5,
        'real_model_imported_or_loaded': False, 'real_forward_executed': False, 'real_simulator_created': False,
        'real_rollouts_executed': 0, 'baseline_reexecuted': False, 'timing_measured': False,
        'real_runtime_branch_live_verified': False}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
