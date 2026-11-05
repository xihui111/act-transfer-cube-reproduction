#!/usr/bin/env python3
"""Test the offline Day6 reader using synthetic summaries and NumPy episodes, not rollouts."""
import copy
import importlib.abc
import json
from pathlib import Path
import sys
import tempfile
sys.dont_write_bytecode = True

class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'torchvision', 'policy', 'sim_env', 'mujoco', 'dm_control', 'cv2'}:
            raise AssertionError('No runtime import allowed: ' + fullname)
sys.meta_path.insert(0, Guard())
import numpy as np
import day06_check_results as reader
from day06_temporal_aggregation import TemporalEnsembler


def main():
    root = Path(__file__).resolve().parents[1]
    checks = []
    def check(name, condition):
        if not condition: raise AssertionError(name)
        checks.append(name)
    def rejects(name, function):
        try: function()
        except ValueError: checks.append(name)
        else: raise AssertionError('Expected rejection: ' + name)
    stats = {'qpos_mean': np.linspace(-.4, .4, 14, dtype=np.float32), 'qpos_std': np.linspace(.1, 1, 14, dtype=np.float32),
             'action_mean': np.linspace(-.2, .2, 14, dtype=np.float32), 'action_std': np.linspace(.2, .9, 14, dtype=np.float32)}
    pose = np.array([.1, .5, .05, 1., 0., 0., 0.])
    qpos = stats['qpos_mean'].astype(np.float64)[None] + np.arange(400)[:, None] * .0001
    chunks = np.random.default_rng(71001).normal(0, .2, size=(400, 100, 14)).astype(np.float32)
    chunks[0] = 0  # Valid zero-valued historical prediction must participate at later times.
    chunks[1, 0, 0] = 0
    ensemble = TemporalEnsembler()
    actions, traces = [], []
    for t, chunk in enumerate(chunks):
        action, trace = ensemble.push(t, chunk)
        actions.append(action); traces.append(trace)
    raw = np.asarray(actions, dtype=np.float32)
    data = {'qpos': qpos, 'normalized_qpos': ((qpos-stats['qpos_mean'])/stats['qpos_std']).astype(np.float32),
            'normalized_action': raw, 'action': (raw*stats['action_std']+stats['action_mean']).astype(np.float32),
            'reward': np.zeros(400, dtype=np.float32), 'predicted_chunks': chunks, 'initial_box_pose': pose,
            'aggregation_counts': np.asarray([t['count'] for t in traces], dtype=np.int32),
            'aggregation_origin_steps': np.asarray([t['origin_steps'] for t in traces], dtype=np.int32),
            'aggregation_offsets': np.asarray([t['offsets'] for t in traces], dtype=np.int32),
            'aggregation_weights': np.asarray([t['weights'] for t in traces], dtype=np.float64)}
    result = reader.check_episode(data, stats, pose)
    check('independent400_step_reconstruction_including_zero_candidates', result['success'] is False and result['first_success_step_1_based'] is None)
    success = {k: v.copy() for k, v in data.items()}
    success['reward'][220:] = 4
    result = reader.check_episode(success, stats, pose)
    check('first_success_and_terminal_segment_diagnostics', result['first_success_step_1_based'] == 221
          and result['reward4_steps'] == 180 and result['final_reward4_segment_start_step'] == 221)
    with tempfile.TemporaryDirectory(prefix='D6-RESULT-READER-', dir=root / 'outputs') as tmp:
        path = Path(tmp) / 'fixture.npz'
        np.savez_compressed(path, **data)
        with np.load(path, allow_pickle=False) as saved:
            result = reader.check_episode(saved, stats, pose)
        check('serialized_npz_reconstruction_without_pickle', result['max_reward'] == 0)
    cases = [
        ('old_chunk_shape', lambda x: x.update(predicted_chunks=x['predicted_chunks'][:4])),
        ('wrong_candidate_count', lambda x: x['aggregation_counts'].__setitem__(0, 100)),
        ('future_origin', lambda x: x['aggregation_origin_steps'].__setitem__((5, 0), 6)),
        ('expired_origin', lambda x: x['aggregation_origin_steps'].__setitem__((100, 0), 0)),
        ('wrong_offset', lambda x: x['aggregation_offsets'].__setitem__((1, 0), 0)),
        ('nonzero_invalid_weight', lambda x: x['aggregation_weights'].__setitem__((0, 1), .1)),
        ('reversed_weight_order', lambda x: x['aggregation_weights'].__setitem__((1, slice(0, 2)), x['aggregation_weights'][1, :2][::-1])),
        ('nan_prediction', lambda x: x['predicted_chunks'].__setitem__((0, 0, 0), np.nan)),
        ('wrong_qpos_normalization', lambda x: x['normalized_qpos'].__setitem__((0, 0), 2)),
        ('extra_qpos_addition', lambda x: x.update(action=x['action']+x['qpos'].astype(np.float32))),
        ('wrong_weight_dtype', lambda x: x.update(aggregation_weights=x['aggregation_weights'].astype(np.float32))),
        ('invalid_reward', lambda x: x['reward'].__setitem__(0, 5)),
    ]
    for name, mutate in cases:
        bad = {k: v.copy() for k, v in data.items()}; mutate(bad)
        rejects('reject_' + name, lambda bad=bad: reader.check_episode(bad, stats, pose))
    bad = {k: v.copy() for k, v in data.items()}
    bad['normalized_action'][17, 0] += .01
    bad['action'] = (bad['normalized_action']*stats['action_std']+stats['action_mean']).astype(np.float32)
    rejects('reject_wrong_aggregation_despite_consistent_denormalization', lambda: reader.check_episode(bad, stats, pose))
    summary = {'status':'completed','condition':reader.CONDITION,'mode':'temporal_agg','requested_episodes':100,
        'attempted_episodes':100,'completed_episodes':100,'recorded_rows':100,'failed_episodes':0,'not_attempted_episodes':0,
        'control_steps':40000,'model_calls':40000,'error':None,'input_files_unchanged':True,'model_loaded':True,'simulator_created':True,
        'baseline_reexecuted':False,'timing_measured':False,'initial_states_sha256':reader.STATES_SHA,'day6_protocol_sha256':reader.PROTOCOL_SHA,
        'checkpoint':{'sha256':reader.CHECKPOINT_SHA},'successes_among_completed':0,'task_success_rate':0.,
        'wilson_95_interval':[0.,.03699349820698568]}
    reader.check_summary(summary); check('valid0_of100_is_technical_completion', True)
    all_success = copy.deepcopy(summary)
    all_success.update(successes_among_completed=100,task_success_rate=1.,wilson_95_interval=[.9630065017930143,1.])
    reader.check_summary(all_success); check('valid100_of100_is_technical_completion', True)
    for name, changes in [
        ('incomplete99', {'completed_episodes':99}), ('old_chunk_call_count', {'model_calls':400}),
        ('missing_rows', {'recorded_rows':99}), ('baseline_rerun', {'baseline_reexecuted':True}),
        ('wrong_protocol', {'day6_protocol_sha256':'0'*64}), ('wrong_rate', {'task_success_rate':.97}),
        ('technical_error', {'status':'failed_or_interrupted'}), ('invented_timing', {'timing_measured':True}),
    ]:
        bad_summary = copy.deepcopy(summary); bad_summary.update(changes)
        rejects('reject_summary_' + name, lambda bad_summary=bad_summary: reader.check_summary(bad_summary))
    check('no_real_runtime_modules_imported', not {'torch','policy','sim_env','mujoco','dm_control','cv2'} & set(sys.modules))
    print(json.dumps({'status':'DAY6_RESULT_READER_CHECKS_PASSED','checks_passed':len(checks),'checks':checks,
        'scope':'synthetic summaries, one400-step NumPy fixture and serialized NPZ; no actual Day6 result directory yet',
        'actual_full_result_inspection_verified':False,'real_model_imported_or_loaded':False,'real_rollouts_executed':0},ensure_ascii=False,indent=2))


if __name__ == '__main__': main()
