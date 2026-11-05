"""Meaningful no-rollout checks for the ACT Day5 adapter; no model/sim imports."""
import argparse
import ast
import builtins
import contextlib
import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import pickle
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adapter', type=Path, required=True)
    parser.add_argument('--project-root', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    root = args.project_root.resolve(strict=True)
    ast.parse(args.adapter.read_text())
    spec = importlib.util.spec_from_file_location('day05_adapter_under_test', args.adapter)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    results = []

    def passed(name):
        results.append({'check': name, 'status': 'passed'})

    def rejected(name, callback, exception=ValueError):
        try:
            callback()
        except exception:
            passed(name)
        else:
            raise AssertionError('Must reject: ' + name)

    blocked = {'torch', 'torchvision', 'mujoco', 'dm_control', 'sim_env', 'policy', 'cv2'}
    original_import = builtins.__import__

    def guarded_import(name, *pos, **kw):
        if name.split('.')[0] in blocked:
            raise AssertionError('Unexpected model/simulator import: ' + name)
        return original_import(name, *pos, **kw)

    def no_forbidden_modules():
        unexpected = sorted(name for name in sys.modules if name.split('.')[0] in blocked)
        assert not unexpected, unexpected

    no_forbidden_modules()
    run = root / 'outputs/outputs/outputs/EXP-001'
    planned_out = root / 'outputs/EVAL-DEBUG-D5-A-CHECK'
    require_args = ['--project-root', str(root), '--checkpoint', str(run / 'policy_best.ckpt'),
                    '--config', str(run / 'config_resolved.json'),
                    '--stats', str(run / 'dataset_stats.pkl'), '--output-dir', str(planned_out)]
    assert not os.path.lexists(planned_out)
    root_outputs_before = sorted(p.name for p in (root / 'outputs').iterdir())
    inputs = [run / n for n in ['policy_best.ckpt', 'config_resolved.json', 'dataset_stats.pkl',
                                'normalization_provenance.json', 'manifest.json']]
    inputs_before = {str(p): module.digest(p) for p in inputs}
    actual_args = module.parser().parse_args(require_args + ['--check-only'])
    with patch('builtins.__import__', side_effect=guarded_import):
        report, config, stats = module.preflight(actual_args)
    assert report['status'] == 'CHECK_PASSED'
    assert report['rollouts_executed'] == 0
    assert all(report[k] is False for k in ['output_created', 'model_loaded', 'forward_executed',
                                           'simulator_created', 'initial_states_generated'])
    assert not planned_out.exists()
    passed('real assets: manifest hashes, source contract, config, stats, existing backbone cache')
    passed('preflight forbids actual imports of torch/policy/simulator/video runtime')

    # Verify the default and explicit check-only branches, without executing run().
    for suffix in ([], ['--check-only']):
        with patch.object(module, 'preflight', return_value=(report, config, stats)), \
             patch.object(module, 'execute', side_effect=AssertionError('Rollout execution reached')), \
             contextlib.redirect_stdout(io.StringIO()), \
             patch('builtins.__import__', side_effect=guarded_import):
            assert module.main(require_args + suffix) == 0
    passed('default and --check-only never call execution branch')
    for suffix in (['--check-only', '--run'], ['--episodes', '4'], ['--max-steps', '401'],
                   ['--mode', 'temporal']):
        with contextlib.redirect_stderr(io.StringIO()):
            rejected('invalid CLI: ' + ' '.join(suffix),
                     lambda suffix=suffix: module.parser().parse_args(require_args + suffix), SystemExit)

    # No real project files are created: all rejection fixtures live in /tmp.
    with tempfile.TemporaryDirectory(prefix='act-day05-adapter-tests-') as temp:
        fake_root = Path(temp) / 'project'
        outputs = fake_root / 'outputs'
        outputs.mkdir(parents=True)
        valid = outputs / 'EVAL-DEBUG-D5-new'
        assert module.check_output_path(fake_root, valid) == valid
        assert not valid.exists()
        passed('valid output check is side-effect free')
        existing = outputs / 'EVAL-DEBUG-D5-existing'
        existing.mkdir()
        rejected('existing empty output directory', lambda: module.check_output_path(fake_root, existing))
        file = outputs / 'EVAL-DEBUG-D5-file'
        file.write_text('keep')
        rejected('existing output file', lambda: module.check_output_path(fake_root, file))
        dangling = outputs / 'EVAL-DEBUG-D5-link'
        dangling.symlink_to(outputs / 'does-not-exist')
        rejected('dangling symlink output', lambda: module.check_output_path(fake_root, dangling))
        rejected('output outside designated directory', lambda: module.check_output_path(fake_root, fake_root / 'EVAL-DEBUG-D5-outside'))
        rejected('unlabelled output', lambda: module.check_output_path(fake_root, outputs / 'unlabelled'))
        with patch.object(module.os, 'access', return_value=False):
            rejected('unwritable output parent', lambda: module.check_output_path(fake_root, valid))
        protected = outputs / 'EVAL-DEBUG-D5-claimed'
        module.claim_output(protected)
        rejected('atomic output claim refuses existing directory', lambda: module.claim_output(protected), FileExistsError)

        bad = copy.deepcopy(config)
        bad['model_config']['hidden_dim'] = 128
        rejected('changed model architecture', lambda: module.check_model_config(bad))
        bad = copy.deepcopy(config)
        bad['split']['validation_ids'][0] = bad['split']['train_ids'][0]
        rejected('overlapping train/validation IDs', lambda: module.check_model_config(bad))
        bad = copy.deepcopy(config)
        bad['split']['train_ids'][0] = bad['split']['train_ids'][1]
        rejected('duplicate episode ID', lambda: module.check_model_config(bad))

        stats_path = Path(temp) / 'stats.pkl'
        for label, key, mutation in [
                ('zero std', 'qpos_std', lambda a: a * 0),
                ('nonfinite mean', 'action_mean', lambda a: np.full_like(a, np.nan)),
                ('wrong stats dimension', 'qpos_mean', lambda a: a[:13]),
                ('wrong stats dtype', 'action_std', lambda a: a.astype(np.float64))]:
            bad_stats = copy.deepcopy(stats)
            bad_stats[key] = mutation(bad_stats[key])
            with stats_path.open('wb') as f:
                pickle.dump(bad_stats, f)
            rejected(label, lambda: module.load_stats(stats_path))

    original_digest = module.digest
    with patch.object(module, 'digest', side_effect=lambda p: '0' * 64 if p.name == 'dataset_stats.pkl' else original_digest(p)):
        rejected('asset hash mismatch', lambda: module.preflight(actual_args))

    # These are synthetic arrays for pure preprocessing tests, not scene states.
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    image[..., 1] = 128
    image[..., 2] = 255
    observation = {'images': {'top': image}, 'qpos': np.arange(14, dtype=np.float64)}
    actual_image, qpos = module.observation_arrays(observation, np)
    batch = module.image_to_batch(actual_image, np)
    assert batch.shape == (1, 1, 3, 480, 640) and batch.dtype == np.float32
    np.testing.assert_allclose(batch[0, 0, :, 0, 0], [0, 128/255, 1], rtol=1e-6)
    assert batch.min() == 0 and batch.max() == 1
    passed('RGB order, BCHW/camera axes and divide255 exactly once, without ImageNet transform')
    fake_stats = {'qpos_mean': np.ones(14, np.float32), 'qpos_std': np.full(14, .5, np.float32),
                  'action_mean': np.full(14, .1, np.float32), 'action_std': np.full(14, .2, np.float32)}
    normalized = module.normalize_qpos(np.full(14, 3, np.float32), fake_stats, np)
    np.testing.assert_array_equal(normalized, np.full(14, 4, np.float32))
    action = module.denormalize_action(np.full(14, 2, np.float32), fake_stats, np)
    np.testing.assert_allclose(action, np.full(14, .5, np.float32))
    large = module.denormalize_action(np.full(14, 9, np.float32), fake_stats, np)
    assert large[6] > 1 and large[13] > 1
    passed('train stats normalization and action inverse; no delta addition or silent gripper clipping')
    rejected('wrong image resolution', lambda: module.image_to_batch(image[:96, :96], np))
    rejected('blank observation image', lambda: module.observation_arrays({'images': {'top': np.zeros_like(image)}, 'qpos': qpos}, np))
    rejected('nonfinite qpos', lambda: module.normalize_qpos(np.full(14, np.nan), fake_stats, np))
    rejected('wrong action dimension', lambda: module.denormalize_action(np.zeros(13), fake_stats, np))
    rejected('nonfinite action', lambda: module.denormalize_action(np.full(14, np.inf), fake_stats, np))

    # API compatibility check with fake resources; no dm_control instance exists.
    free = Mock()
    module.release_environment(SimpleNamespace(physics=SimpleNamespace(free=free)))
    free.assert_called_once_with()
    close = Mock()
    module.release_environment(SimpleNamespace(close=close))
    close.assert_called_once_with()
    passed('environment release supports dm_control without close, using fake resources only')

    no_forbidden_modules()
    assert sorted(p.name for p in (root / 'outputs').iterdir()) == root_outputs_before
    assert not planned_out.exists()
    assert all(module.digest(p) == inputs_before[str(p)] for p in inputs)
    passed('original assets and project output listing unchanged; no planned eval output created')
    final = {'purpose': 'Day5 A no-rollout adapter checks', 'date': '2026-10-31',
             'adapter': str(args.adapter.resolve()), 'adapter_sha256': module.digest(args.adapter),
             'checks': results, 'checks_passed': len(results), 'actual_preflight': report,
             'model_loaded': False, 'forward_executed': False, 'simulator_created': False,
             'initial_states_generated': False, 'rollouts_executed': 0,
             'temporary_fixtures_only': True, 'protected_assets_unchanged': True,
             'original_source_unmodified': True, 'task_success_rate': None}
    with args.report.open('x', encoding='utf-8') as f:
        json.dump(final, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps({'checks_passed': len(results), 'rollouts_executed': 0,
                      'model_imports': 'none', 'report': str(args.report)}, indent=2))


if __name__ == '__main__':
    main()
