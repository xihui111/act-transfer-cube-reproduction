#!/usr/bin/env python3
"""Prepare/check C1 assets. Default check-only; --prepare never runs a simulator."""
import argparse
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import day05_formal_common as common


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('kind', choices=['states', 'baseline'])
    result.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[1])
    result.add_argument('--run-dir', type=Path, default=Path('outputs/outputs/outputs/EXP-001'))
    result.add_argument('--states-dir', type=Path, default=Path('outputs/EVAL-STATES-D5-TEST-v1'))
    result.add_argument('--output-dir', type=Path, required=True)
    flags = result.add_mutually_exclusive_group()
    flags.add_argument('--prepare', action='store_true')
    flags.add_argument('--check-only', action='store_true')
    return result


def prepare_states(root, output, bundle, config):
    import numpy as np
    excluded, refs = common.exclusion_poses(root)
    generator = np.random.default_rng(60000)
    episodes, rejected = [], 0
    while len(episodes) < 100:
        pose = generator.uniform([0., .4, .05], [.2, .6, .05]).tolist() + [1., 0., 0., 0.]
        compare = np.concatenate((excluded, np.asarray([entry['box_pose'] for entry in episodes]).reshape(-1, 7)))
        if np.any(np.all(np.isclose(compare, pose, rtol=0, atol=1e-8), axis=1)):
            rejected += 1
            common.require(rejected < 10000, 'State rejection limit reached')
            continue
        episodes.append({'state_id': f'{len(episodes):03d}', 'box_pose': pose})
    common.validate_poses(episodes, excluded)
    output.mkdir(exist_ok=False)
    common.new_json(output / 'initial_states.json', {'schema_version': 1, 'purpose': 'formal_test',
        'seed': 60000, 'generator': 'numpy.default_rng/PCG64', 'exclusion_references': refs,
        'rejected_duplicate_candidates': rejected, 'episodes': episodes})
    common.new_json(output / 'protocol.json', {'schema_version': 1, 'task': common.debug.TASK,
        'evaluation': dict(episodes=100, max_steps=400, chunk_size=100, mode='chunk', policy_seed=0,
                           expected_calls_per_episode=4, success_rule='max_reward_after_actions_1_to_400_equals_4'),
        'conditions': list(common.CONDITIONS), 'model_config': config['model_config'],
        'initial_states_sha256': common.digest(output / 'initial_states.json'),
        'input_assets': bundle['assets'], 'data_version': bundle['data_version'],
        'tool_sha256': bundle['tool_sha256'],
        'environment_packages': bundle['environment_packages'],
        'diagnostics': ['final_reward', 'first_success_step_1_based', 'reward4_steps', 'reward_dips_after_first_success'],
        'no_test_based_checkpoint_selection_or_tuning': True})
    common.save_manifest(output, 'formal_test_states')
    common.load_states(root, output, bundle)
    return {'status': 'STATES_PREPARED', 'state_count': 100, 'rejected_duplicates': rejected,
            'initial_states_sha256': common.digest(output / 'initial_states.json'), 'model_constructed': False}


def prepare_baseline(root, output, bundle, config, states_dir):
    common.load_states(root, states_dir, bundle)
    import torch
    common.require(not torch.cuda.is_initialized(), 'Baseline preparation requires no existing CUDA context')
    common.require(torch.hub.get_dir() == str(Path(bundle['backbone_cache']['path']).parents[1]), 'Torch hub cache differs')
    common.seed_cpu(torch)
    policy = common.construct_cpu_policy(root, config, torch)
    state = policy.state_dict()
    common.require(all(torch.is_tensor(v) and v.device.type == 'cpu' and bool(torch.isfinite(v).all()) for v in state.values()),
                   'Invalid baseline state tensors')
    pretrained = torch.load(bundle['backbone_cache']['path'], map_location='cpu', weights_only=True)
    backbone = policy.model.backbones[0][0].body.state_dict()
    common.require(len(backbone) > 0 and all(name in pretrained and torch.equal(value, pretrained[name])
                                            for name, value in backbone.items()), 'ImageNet backbone differs')
    output.mkdir(exist_ok=False)
    with (output / 'policy_untrained.ckpt').open('xb') as handle:
        torch.save(state, handle)
    loaded = torch.load(output / 'policy_untrained.ckpt', map_location='cpu', weights_only=True)
    policy.load_state_dict(loaded, strict=True)
    common.require(state.keys() == loaded.keys() and all(torch.equal(v, loaded[k]) for k, v in state.items()), 'Checkpoint roundtrip changed tensors')
    common.require(not torch.cuda.is_initialized(), 'CPU preparation unexpectedly initialized CUDA')
    common.new_json(output / 'initialization_provenance.json', {'schema_version': 1,
        'condition': common.CONDITIONS[0], 'seed': 0, 'task_optimizer_steps': 0,
        'exact_historical_initial_checkpoint': False,
        'construction': 'official build_ACT_model on CPU; ACTPolicy wrapper; no optimizer',
        'model_config': config['model_config'], 'input_assets': bundle['assets'],
        'tool_sha256': bundle['tool_sha256'], 'backbone_cache': bundle['backbone_cache'],
        'protocol_sha256': common.digest(common.resolve(root, states_dir) / 'protocol.json'),
        'checkpoint_sha256': common.digest(output / 'policy_untrained.ckpt'),
        'imagenet_backbone_tensors_verified': len(backbone), 'state_dict_signature': common.tensor_signature(state, torch),
        'cpu_checkpoint_roundtrip_verified': True, 'forward_executed': False, 'simulator_created': False,
        'cuda_initialized': False, 'rollouts_executed': 0})
    common.new_json(output / 'environment_snapshot.json', {**common.environment_snapshot(), 'device': 'cpu',
        'cuda_initialized': False, 'optimizer_created': False})
    common.save_manifest(output, common.CONDITIONS[0])
    common.load_baseline(root, output, bundle, states_dir)
    return {'status': 'BASELINE_PREPARED', 'model_constructed': True, 'device': 'cpu',
            'checkpoint_sha256': common.digest(output / 'policy_untrained.ckpt'),
            'state_tensor_count': len(state), 'imagenet_backbone_tensors_verified': len(backbone),
            'cpu_checkpoint_roundtrip_verified': True, 'cuda_initialized': False}


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        root = args.project_root.resolve(strict=True)
        bundle, config, _ = common.asset_bundle(root, args.run_dir)
        if args.prepare:
            prefix = 'EVAL-STATES-D5-' if args.kind == 'states' else 'BASELINE-D5-UNTRAINED-'
            output = common.new_output(root, args.output_dir, prefix)
            report = (prepare_states(root, output, bundle, config) if args.kind == 'states' else
                      prepare_baseline(root, output, bundle, config, args.states_dir))
        else:
            output = common.resolve(root, args.output_dir)
            if args.kind == 'states':
                data, _ = common.load_states(root, output, bundle)
                report = {'status': 'STATES_CHECK_PASSED', 'state_count': len(data['episodes'])}
            else:
                common.load_states(root, args.states_dir, bundle)
                p = common.load_baseline(root, output, bundle, args.states_dir)
                report = {'status': 'BASELINE_CHECK_PASSED', 'checkpoint_sha256': p['checkpoint_sha256'],
                          'condition': p['condition'], 'task_optimizer_steps': p['task_optimizer_steps']}
            report.update(model_constructed=False, checkpoint_tensor_loading=False,
                          state_sampler_executed=False, output_created=False)
        report.update(output_dir=str(output), forward_executed=False, simulator_created=False,
                      rollouts_executed=0, task_success_rate=None)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(f'ERROR: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
