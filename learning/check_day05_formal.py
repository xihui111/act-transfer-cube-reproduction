#!/usr/bin/env python3
"""Meaningful C1 contract tests. Never creates a real simulator or runs episodes."""
import argparse
import contextlib
import copy
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch
sys.dont_write_bytecode = True
import numpy as np
import day05_formal_common as c
import day05_evaluate_formal as formal
import day05_prepare_formal as prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pure-only', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    passed = []

    def check(name, function):
        function()
        passed.append(name)

    def rejects(function):
        try:
            function()
        except (ValueError, FileExistsError, FileNotFoundError):
            return
        raise AssertionError('Expected rejection')

    bundle, config, stats = c.asset_bundle(root, Path('outputs/outputs/outputs/EXP-001'))
    check('paired4_input_hashes_48_source_hashes_and_train_only_stats', lambda: c.require(len(bundle['assets']) == 4, 'assets'))
    excluded, _ = c.exclusion_poses(root)
    # Synthetic fixture poses only; no simulator or policy sees these values.
    fixture_rng = np.random.default_rng(71000)
    poses = fixture_rng.uniform([0, .4, .05], [.2, .6, .05], size=(100, 3))
    episodes = [{'state_id': f'{i:03d}', 'box_pose': p.tolist() + [1., 0., 0., 0.]} for i, p in enumerate(poses)]
    check('valid100_state_schema_and_exclusions', lambda: c.validate_poses(episodes, excluded))
    for name, mutate in [
        ('duplicate_state', lambda x: x[1].update(box_pose=x[0]['box_pose'].copy())),
        ('demo_overlap', lambda x: x[0].update(box_pose=excluded[0].tolist())),
        ('debug_overlap', lambda x: x[0].update(box_pose=excluded[-1].tolist())),
        ('wrong_state_order', lambda x: x[0].update(state_id='001')),
        ('nan_pose', lambda x: x[0]['box_pose'].__setitem__(0, float('nan'))),
        ('out_of_distribution', lambda x: x[0]['box_pose'].__setitem__(0, .2)),
        ('wrong_quaternion', lambda x: x[0]['box_pose'].__setitem__(3, 0)),
    ]:
        bad = copy.deepcopy(episodes)
        mutate(bad)
        check('reject_' + name, lambda bad=bad: rejects(lambda: c.validate_poses(bad, excluded)))
    check('reject99_states', lambda: rejects(lambda: c.validate_poses(episodes[:-1], excluded)))
    requests = list(formal.episode_requests({'episodes': episodes}))
    check('all100_frozen_requests_in_order_without_sampling', lambda: c.require(
        len(requests) == 100 and all(i == int(s) and pose == episodes[i]['box_pose'] for i, s, pose in requests), 'state mapping'))
    reward = np.zeros(400, np.float32)
    reward[9], reward[200:] = 4, 4
    diag = formal.reward_diagnostics(reward, np)
    check('success_step_and_contact_dip_diagnostics', lambda: c.require(
        diag == dict(first_success_step_1_based=10, reward4_steps=201,
                     reward_dips_after_first_success=190, final_reward4_segment_start_step=201), 'reward diagnostic'))
    check('all_zero_reward_is_valid_task_failure', lambda: c.require(
        formal.reward_diagnostics(np.zeros(400), np)['first_success_step_1_based'] is None, 'zero reward'))
    for name, bad in [('399_rewards', np.zeros(399)), ('invalid_stage', np.full(400, 5)), ('nan_rewards', np.full(400, np.nan))]:
        check('reject_' + name, lambda bad=bad: rejects(lambda: formal.reward_diagnostics(bad, np)))
    check('wilson0_of100', lambda: c.require(np.allclose(c.wilson(0, 100), [0, .03699349820698568]), 'Wilson0'))
    check('wilson100_of100', lambda: c.require(np.allclose(c.wilson(100, 100), [.9630065017930143, 1]), 'Wilson100'))
    check('reject_wilson_incomplete_count', lambda: rejects(lambda: c.wilson(0, 0)))
    with tempfile.TemporaryDirectory(prefix='C1-CONTRACT-', dir=root / 'outputs') as tmp:
        scratch = Path(tmp)
        for name, candidate in [('nested_output', scratch / 'EVAL-D5-TRAINED-CHUNK-x'),
                                ('outside_output', root / 'EVAL-D5-TRAINED-CHUNK-x'),
                                ('wrong_prefix', root / 'outputs/WRONG-C1-OUT')]:
            check('reject_' + name, lambda candidate=candidate: rejects(lambda: c.new_output(root, candidate, 'EVAL-D5-TRAINED-CHUNK-')))
        for kind in ['empty_dir', 'file', 'dangling_symlink']:
            candidate = root / 'outputs' / ('EVAL-D5-TRAINED-CHUNK-' + scratch.name + '-' + kind)
            if kind == 'empty_dir': candidate.mkdir()
            elif kind == 'file': candidate.write_text('fixture')
            else: candidate.symlink_to(scratch / 'missing')
            try:
                check('reject_existing_' + kind, lambda candidate=candidate: rejects(lambda: c.new_output(root, candidate, 'EVAL-D5-TRAINED-CHUNK-')))
            finally:
                if kind == 'empty_dir': candidate.rmdir()
                else: candidate.unlink()
        race = root / 'outputs' / ('EVAL-D5-TRAINED-CHUNK-' + scratch.name)
        checked = c.new_output(root, race, 'EVAL-D5-TRAINED-CHUNK-')
        checked.mkdir()
        try:
            check('atomic_claim_rejects_create_race', lambda: rejects(lambda: checked.mkdir(exist_ok=False)))
        finally:
            checked.rmdir()  # Only the empty directory this test just created.

    cli = ['--condition', 'trained_best', '--output-dir', 'outputs/EVAL-D5-TRAINED-CHUNK-C1-ROUTER']
    with patch.object(formal, 'preflight', return_value=({'fixture': True}, {}, {}, {})), patch.object(formal, 'execute', return_value=91) as execute:
        for suffix in [[], ['--check-only']]:
            with contextlib.redirect_stdout(io.StringIO()):
                check('default_no_execution' if not suffix else 'explicit_check_no_execution', lambda suffix=suffix: c.require(formal.main(cli + suffix) == 0, 'CLI'))
        c.require(execute.call_count == 0, 'Execution reached from check-only')
        with contextlib.redirect_stdout(io.StringIO()):
            check('explicit_run_routes_only_to_mock_no_real_run', lambda: c.require(formal.main(cli + ['--run']) == 91, 'run router'))
        c.require(execute.call_count == 1, 'Wrong execution routing')
    for suffix in [['--episodes', '3'], ['--max-steps', '401'], ['--mode', 'aggregation'], ['--run', '--check-only']]:
        with contextlib.redirect_stderr(io.StringIO()):
            try:
                formal.parser().parse_args(cli + suffix)
            except SystemExit as exc:
                c.require(exc.code == 2, 'Wrong parser exit')
            else:
                raise AssertionError('Invalid CLI accepted')
        passed.append('reject_invalid_cli_' + '_'.join(suffix))

    if not args.pure_only:
        states_dir = root / 'outputs/EVAL-STATES-D5-TEST-v1'
        baseline_dir = root / 'outputs/BASELINE-D5-UNTRAINED-SEED0-v1'
        states, protocol = c.load_states(root, states_dir, bundle)
        provenance = c.load_baseline(root, baseline_dir, bundle, states_dir)
        check('actual_frozen100_states_manifest_and_protocol', lambda: c.require(len(states['episodes']) == 100, 'states'))
        check('actual_untrained_manifest_provenance_and_checkpoint_sha', lambda: c.require(provenance['task_optimizer_steps'] == 0, 'baseline'))
        reports = []
        for condition, prefix in [('trained_best', 'TRAINED'), ('untrained_reinitialized_seed0', 'UNTRAINED')]:
            params = formal.parser().parse_args(['--condition', condition, '--output-dir', f'outputs/EVAL-D5-{prefix}-CHUNK-100-v1'])
            report, _, _, actual_states = formal.preflight(params)
            reports.append(report)
            check('actual_check_' + condition, lambda report=report: c.require(report['status'] == 'FORMAL_CHECK_PASSED'
                  and report['rollouts_executed'] == 0 and not report['output_created'], 'formal check'))
            c.require(actual_states == states, 'Conditions changed states')
        check('both_conditions_share_exact_state_and_protocol_sha', lambda: c.require(
            reports[0]['initial_states'] == reports[1]['initial_states'] and reports[0]['protocol_sha256'] == reports[1]['protocol_sha256'], 'paired identity'))
        check('conditions_resolve_distinct_correct_checkpoints', lambda: c.require(
            reports[0]['checkpoint']['sha256'] == c.TRAIN_HASHES['policy_best.ckpt'] and
            reports[1]['checkpoint']['sha256'] == provenance['checkpoint_sha256'] and reports[0]['checkpoint'] != reports[1]['checkpoint'], 'checkpoint selection'))
        # A separate guarded process proves check-only cannot import torch/simulation modules.
        guard_code = '''import importlib.abc,sys
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname.split('.')[0] in {'torch','torchvision','policy','sim_env','mujoco','dm_control','cv2'}:
            raise AssertionError('Forbidden import: '+fullname)
sys.meta_path.insert(0,Guard())
sys.path.insert(0,sys.argv[1])
import day05_evaluate_formal as f
raise SystemExit(f.main(['--condition','trained_best','--output-dir','outputs/EVAL-D5-TRAINED-CHUNK-C1-IMPORT-GUARD','--check-only']))
'''
        result = subprocess.run([sys.executable, '-B', '-c', guard_code, str(root / 'learning')], cwd=root, text=True, capture_output=True)
        check('guarded_actual_check_imports_no_model_or_simulator', lambda: c.require(result.returncode == 0, result.stderr))
        c.require(not (root / 'outputs/EVAL-D5-TRAINED-CHUNK-C1-IMPORT-GUARD').exists(), 'Check created output')
        for operation, output in [('states', states_dir), ('baseline', baseline_dir)]:
            with contextlib.redirect_stdout(io.StringIO()):
                check('prepare_tool_default_read_only_' + operation,
                      lambda operation=operation, output=output: c.require(prepare.main([operation, '--output-dir', str(output)]) == 0, 'prepare default'))
        with tempfile.TemporaryDirectory(prefix='C1-NEGATIVE-', dir=root / 'outputs') as tmp:
            scratch = Path(tmp)
            fixture = scratch / 'states'
            fixture.mkdir()
            for name in ['initial_states.json', 'protocol.json', 'manifest.json']:
                (fixture / name).write_bytes((states_dir / name).read_bytes())
            (fixture / 'initial_states.json').write_text('{}')
            check('reject_state_file_tampering', lambda: rejects(lambda: c.load_states(root, fixture, bundle)))
            (fixture / 'initial_states.json').write_bytes((states_dir / 'initial_states.json').read_bytes())
            mutated = copy.deepcopy(protocol)
            mutated['evaluation']['mode'] = 'aggregation'
            (fixture / 'protocol.json').write_text(json.dumps(mutated))
            manifest = c.read_json(fixture / 'manifest.json')
            manifest['artifacts_sha256']['protocol.json'] = c.digest(fixture / 'protocol.json')
            (fixture / 'manifest.json').write_text(json.dumps(manifest))
            check('reject_changed_protocol_even_with_updated_manifest', lambda: rejects(lambda: c.load_states(root, fixture, bundle)))
            baseline_fixture = scratch / 'baseline'
            baseline_fixture.mkdir()
            for name in ['initialization_provenance.json', 'environment_snapshot.json']:
                (baseline_fixture / name).write_bytes((baseline_dir / name).read_bytes())
            (baseline_fixture / 'policy_untrained.ckpt').write_bytes(b'fixture: never loaded as tensors')
            bad = copy.deepcopy(provenance)
            bad['task_optimizer_steps'] = 1
            bad['checkpoint_sha256'] = c.digest(baseline_fixture / 'policy_untrained.ckpt')
            (baseline_fixture / 'initialization_provenance.json').write_text(json.dumps(bad))
            c.save_manifest(baseline_fixture, c.CONDITIONS[0])
            check('reject_task_trained_baseline_even_with_matching_manifest', lambda: rejects(lambda: c.load_baseline(root, baseline_fixture, bundle, states_dir)))
            bad['task_optimizer_steps'], bad['exact_historical_initial_checkpoint'] = 0, True
            (baseline_fixture / 'initialization_provenance.json').write_text(json.dumps(bad))
            manifest = c.read_json(baseline_fixture / 'manifest.json')
            manifest['artifacts_sha256']['initialization_provenance.json'] = c.digest(baseline_fixture / 'initialization_provenance.json')
            (baseline_fixture / 'manifest.json').write_text(json.dumps(manifest))
            check('reject_false_exact_historical_initial_claim', lambda: rejects(lambda: c.load_baseline(root, baseline_fixture, bundle, states_dir)))

    c.require(not {'torch', 'policy', 'mujoco', 'dm_control', 'sim_env'} & set(sys.modules), 'Tests imported runtime modules')
    report = {'status': 'C1_CONTRACT_CHECKS_PASSED', 'checks_passed': len(passed), 'checks': passed,
              'scope': 'pure_only' if args.pure_only else 'actual_assets_and_negative_contracts',
              'model_loaded': False, 'forward_executed': False, 'simulator_created': False,
              'rollouts_executed': 0, 'formal_task_success_rate': None,
              'real_formal_runtime_branch_verified': False}
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
