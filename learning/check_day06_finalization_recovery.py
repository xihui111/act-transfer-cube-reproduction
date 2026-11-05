#!/usr/bin/env python3
"""Regression checks for the known post-rollout failure; no model or simulator."""
import copy
import importlib.abc
import json
from pathlib import Path
import sys
import tempfile

class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'torchvision', 'policy', 'sim_env', 'mujoco', 'dm_control', 'cv2'}:
            raise AssertionError('Unexpected runtime import: ' + fullname)
sys.meta_path.insert(0, Guard())
import day06_check_results as reader
import day05_formal_common as common

checks = []
def check(name, value):
    if not value: raise AssertionError(name)
    checks.append(name)
def rejects(name, function):
    try: function()
    except ValueError: checks.append(name)
    else: raise AssertionError('Did not reject ' + name)

original = {
    'status': 'failed_or_interrupted', 'condition': reader.CONDITION, 'mode': 'temporal_agg',
    'requested_episodes': 100, 'attempted_episodes': 100, 'completed_episodes': 100,
    'recorded_rows': 100, 'failed_episodes': 0, 'not_attempted_episodes': 0,
    'control_steps': 40000, 'model_calls': 40000, 'error': reader.KNOWN_FINALIZATION_ERROR,
    'input_files_unchanged': True, 'model_loaded': True, 'simulator_created': True,
    'baseline_reexecuted': False, 'timing_measured': False,
    'initial_states_sha256': reader.STATES_SHA, 'day6_protocol_sha256': reader.PROTOCOL_SHA,
    'checkpoint': {'sha256': reader.CHECKPOINT_SHA}, 'successes_among_completed': 100,
    'task_success_rate': None, 'wilson_95_interval': None
}
before = copy.deepcopy(original)
view = reader.finalization_audit_view(original)
check('known_complete_failure_has_separate_derived_view', view['task_success_rate'] == 1. and view['status'] == 'completed')
check('original_failed_summary_unchanged', original == before and original['task_success_rate'] is None)
rejects('default_strict_summary_still_rejects_failed_run', lambda: reader.check_summary(original))
for successes in [0, 97]:
    case = copy.deepcopy(original); case['successes_among_completed'] = successes
    check('valid_recovery_numerator_' + str(successes), reader.finalization_audit_view(case)['task_success_rate'] == successes / 100)
for name, changes in [
    ('other_error', {'error': 'RuntimeError: CUDA out of memory'}),
    ('incomplete99', {'completed_episodes': 99}),
    ('one_failed_episode', {'failed_episodes': 1}),
    ('missing_row', {'recorded_rows': 99}),
    ('wrong_call_count', {'model_calls': 400}),
    ('wrong_state', {'initial_states_sha256': '0' * 64}),
    ('wrong_protocol', {'day6_protocol_sha256': '0' * 64}),
    ('changed_input', {'input_files_unchanged': False}),
    ('baseline_rerun', {'baseline_reexecuted': True}),
    ('injected_rate', {'task_success_rate': 1.}),
    ('already_completed_status', {'status': 'completed'}),
    ('invalid_numerator', {'successes_among_completed': 101}),
]:
    case = copy.deepcopy(original); case.update(changes)
    rejects('reject_recovery_' + name, lambda case=case: reader.finalization_audit_view(case))

root = Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory(prefix='D6-FINALIZATION-TEST-', dir=root / 'outputs') as tmp:
    path = Path(tmp) / 'audit.json'; path.write_text('{"ok": true}')
    try: common.read_json(str(path))
    except AttributeError as exc:
        check('reproduce_original_string_path_bug', str(exc) == "'str' object has no attribute 'open'")
    else: raise AssertionError('Expected original path bug')
    check('explicit_path_conversion_reads_correctly', common.read_json(Path(str(path))) == {'ok': True})
check('no_model_simulator_or_media_runtime_import', not {'torch', 'policy', 'sim_env', 'mujoco', 'dm_control', 'cv2'} & set(sys.modules))
print(json.dumps({'status': 'DAY6_FINALIZATION_RECOVERY_CHECKS_PASSED', 'checks_passed': len(checks),
    'checks': checks, 'scope': 'Synthetic recovery boundaries and direct str/Path regression; not actual trajectory acceptance',
    'new_rollouts_executed': 0}, indent=2))
