#!/usr/bin/env python3
"""No-model/no-clock regression checks, including whole benchmark finalization."""
import contextlib
import copy
import importlib.abc
import io
import json
from pathlib import Path
import sys
import tempfile
import numpy as np

class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'torchvision', 'policy', 'sim_env', 'mujoco', 'dm_control', 'cv2'}:
            raise AssertionError('Forbidden runtime import: ' + fullname)
sys.meta_path.insert(0, Guard())
import day06_compare_results as compare
import day06_benchmark_forward as bench
import day05_formal_common as common

checks = []
def check(name, result):
    if not result: raise AssertionError(name)
    checks.append(name)
def rejects(name, function):
    try: function()
    except ValueError: checks.append(name)
    else: raise AssertionError('Expected rejection: ' + name)

ids = [f'{i:03d}' for i in range(100)]
chunk = {s: s not in compare.FOCUS for s in ids}
temporal = dict.fromkeys(ids, True)
paired = compare.pair_outcomes(chunk, temporal)
check('expected97_0_3_0_pair_table', paired['counts'] == {'both_success':97, 'chunk_only_success':0, 'temporal_only_success':3, 'both_failed':0})
check('difference_is3_percentage_points', paired['difference_percentage_points'] == 3.)
check('exact_two_sided_p_is_point25', paired['mcnemar_exact_two_sided_p'] == .25)
check('pair_order_independent', compare.pair_outcomes(chunk, dict(reversed(list(temporal.items())))) == paired)
check('reverse_modes_flips_difference', compare.pair_outcomes(temporal, chunk)['difference_percentage_points'] == -3.)
check('no_discordance_p_is_one', compare.mcnemar_exact(0, 0) == 1.)
rejects('reject_mismatched_ids', lambda: compare.pair_outcomes(chunk, {'000': True}))
rejects('reject_nonboolean_labels', lambda: compare.pair_outcomes({'000': 1}, {'000': True}))
reward = np.zeros(400, dtype=np.float32); reward[217:230] = 4; reward[300:] = 4
metrics = compare.reward_metrics(reward)
check('one_based_first_success', metrics['first_success_step_1_based'] == 218)
check('reward_dip_and_final_segment_count', metrics['reward_dips_after_first_success'] == 70 and metrics['final_reward4_segment_start_step'] == 301)
rejects('reject399_steps', lambda: compare.reward_metrics(reward[:399]))
rejects('reject_invalid_stage', lambda: compare.reward_metrics(np.full(400, 5)))
check('positive_latency_statistics_from_synthetic_values', bench.latency_stats([1., 2., 3.])['median_ms'] == 2.)
rejects('reject_zero_duration', lambda: bench.latency_stats([0.]))
rejects('reject_nonfinite_duration', lambda: bench.latency_stats([float('nan')]))

root = Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory(prefix='D6-C-FAKE-', dir=root / 'outputs') as tmp:
    workspace = Path(tmp)
    protected = workspace / 'protected.json'; protected.write_text('{"ok":true}')
    base_report = {'project_root': str(root), 'contract': {'warmup_calls':20, 'measured_calls':100},
        'protected_files_sha256': {str(protected): common.digest(protected)}}
    class FakeClock:
        def __init__(self): self.calls = 0
        def __call__(self): self.calls += 1; return self.calls * 1000000
    class FakeBackend:
        def __init__(self, fail_at=None, close_error=False):
            self.calls = 0; self.syncs = 0; self.validations = 0; self.closed = False
            self.fail_at = fail_at; self.close_error = close_error; self.environment = {'kind':'fake_only'}
        def forward(self):
            self.calls += 1
            if self.calls == self.fail_at: raise RuntimeError('fake forward failure')
        def sync(self): self.syncs += 1
        def validate_last(self): self.validations += 1
        def close(self):
            self.closed = True
            if self.close_error: raise RuntimeError('fake cleanup failure')
    def execute_case(name, backend):
        report = copy.deepcopy(base_report); report['output_dir'] = str(workspace / name)
        clock = FakeClock()
        with contextlib.redirect_stdout(io.StringIO()):
            summary = bench.execute(report, {}, None, backend_factory=lambda *args: backend, now_ns=clock)
        return report, summary, clock
    fake = FakeBackend(); report, result, clock = execute_case('complete', fake)
    check('whole_execute_success_finalization', result['status'] == 'completed' and result['error'] is None and fake.closed)
    check('exact20_plus100_fake_forward_calls', fake.calls == result['policy_forward_calls_attempted'] == 120)
    check('warmup_never_reads_clock', clock.calls == 200)
    check('synchronize_before_and_after_every_sample', fake.syncs == 201 and fake.validations == 2)
    check('fake_clock_durations_and_projection', result['latency']['median_ms'] == 1. and result['estimated_forward_only_episode_budget_ms'] == {'chunk4_queries':4.,'temporal400_queries':400.})
    checked = bench.check_results(root, Path(report['output_dir']))
    check('whole_result_reader_accepts_complete_fixture', checked['status'] == 'DAY6_BENCH_RESULTS_CHECK_PASSED')
    rejects('reject_existing_output', lambda: bench.execute(report, {}, None, backend_factory=lambda *args: FakeBackend(), now_ns=FakeClock()))
    failed = FakeBackend(fail_at=25); report, result, _ = execute_case('forward-failure', failed)
    check('partial_failure_counter_and_no_metrics', result['status'] == 'failed_or_interrupted' and result['measured_completed'] == 4 and result['policy_forward_calls_attempted'] == 25 and result['latency'] is None)
    check('partial_failure_writes_summary_and_manifest', (Path(report['output_dir'])/'manifest.json').exists() and failed.closed)
    rejects('result_reader_rejects_partial_failure', lambda: bench.check_results(root, Path(report['output_dir'])))
    cleanup = FakeBackend(close_error=True); report, result, _ = execute_case('cleanup-failure', cleanup)
    check('cleanup_failure_after100_samples_stays_failed', result['measured_completed'] == 100 and result['status'] == 'failed_or_interrupted' and result['latency'] is None)
    class ChangedInput(FakeBackend):
        def close(self): super().close(); protected.write_text('{"changed":true}')
    report, result, _ = execute_case('input-change', ChangedInput())
    check('whole_execute_rejects_changed_protected_input', result['status'] == 'failed_or_interrupted' and result['input_files_unchanged'] is False)
check('no_real_runtime_imports', not {'torch','policy','sim_env','mujoco','dm_control','cv2'} & set(sys.modules))
print(json.dumps({'status':'DAY6_C_NO_TIMING_CHECKS_PASSED', 'checks_passed':len(checks), 'checks':checks,
    'scope':'Pure statistics and entire benchmark success/failure finalization with fake backend and fake clock only',
    'real_model_imported_or_loaded':False, 'real_forward_executed':False, 'real_warmup_calls':0,
    'real_timing_measured':False, 'real_rollouts_executed':0}, indent=2))
