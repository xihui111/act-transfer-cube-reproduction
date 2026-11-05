"""Shared contracts for C1 preparation and formal evaluation. Imports no model/simulator."""
import importlib.metadata
import os
from pathlib import Path
import random
import sys
from unittest.mock import patch

sys.dont_write_bytecode = True
import day05_evaluate as debug

DEBUG_SHA = '33ee6b80bee8b2cfb9fd3d44e1ad8f972516fb81e3537e631622a0524e306a09'
CONDITIONS = ('untrained_reinitialized_seed0', 'trained_best')
TOOL_NAMES = ('day05_formal_common.py', 'day05_prepare_formal.py', 'day05_evaluate_formal.py', 'day05_evaluate.py')
TRAIN_HASHES = {
    'policy_best.ckpt': '37b92778dc3b607b8327c4c416b484d1ca3b800781c5d1cd151abc81d6fe8e6c',
    'config_resolved.json': '55de5de497db2651119c5e8a2dca2678c90ca39736b0b2dfb5780e9e8fe5cbb0',
    'dataset_stats.pkl': '5049227bc5e41888ce0e335d2e9493be4051da2630c8a2ac618f0766cc22fa4c',
    'normalization_provenance.json': '3dea3475eb3b57c5f3e64f787c12c9f8663e53ce63315477338e7de954e167c3',
}
require, digest, read_json, new_json = debug.require, debug.digest, debug.read_json, debug.new_json


def resolve(root, value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else root / path).resolve(strict=True)


def tools(root):
    values = {name: digest(root / 'learning' / name) for name in TOOL_NAMES}
    require(values['day05_evaluate.py'] == DEBUG_SHA, 'Reviewed debug adapter changed')
    require(Path(debug.__file__).resolve() == root / 'learning/day05_evaluate.py', 'Wrong debug module imported')
    return values


def new_output(root, value, prefix):
    path = Path(value).expanduser()
    requested = path if path.is_absolute() else root / path
    require(not os.path.lexists(requested), f'Output exists; no overwrite/resume: {requested}')
    outputs = (root / 'outputs').resolve(strict=True)
    require(outputs.parent == root, 'outputs must remain inside project')
    parent = requested.absolute().parent.resolve(strict=True)
    require(parent == outputs and requested.name.startswith(prefix), f'Expected new outputs/{prefix}*')
    require(os.access(parent, os.W_OK | os.X_OK), 'Output parent not writable/traversable')
    target = parent / requested.name
    require(not os.path.lexists(target), 'Resolved output exists')
    return target


def snapshot(directory):
    return {p.name: digest(p) for p in sorted(directory.iterdir()) if p.is_file() and p.name != 'manifest.json'}


def save_manifest(directory, purpose):
    new_json(directory / 'manifest.json', {'schema_version': 1, 'purpose': purpose,
                                          'artifacts_sha256': snapshot(directory)})


def verify_manifest(directory, purpose, names):
    require(not directory.is_symlink(), 'Asset directory must not be a symlink')
    manifest = read_json(directory / 'manifest.json')
    require(manifest.get('schema_version') == 1 and manifest.get('purpose') == purpose, 'Wrong manifest purpose')
    require(set(manifest.get('artifacts_sha256', {})) == set(names), 'Wrong artifact set')
    require({p.name for p in directory.iterdir()} == set(names) | {'manifest.json'}, 'Unexpected asset entries')
    for name, expected in manifest['artifacts_sha256'].items():
        path = directory / name
        require(path.is_file() and not path.is_symlink() and digest(path) == expected, f'Asset SHA mismatch: {name}')
    return manifest


def asset_bundle(root, run_dir):
    run = resolve(root, run_dir)
    require(run.is_relative_to(root / 'outputs'), 'Training run must be within project outputs')
    manifest = read_json(run / 'manifest.json')
    assets = {}
    for name, expected in TRAIN_HASHES.items():
        path = run / name
        actual = digest(path)
        require(actual == expected == manifest['artifact_sha256'].get(name), f'Training asset mismatch: {name}')
        assets[name] = {'path': str(path), 'sha256': actual}
    config = read_json(run / 'config_resolved.json')
    debug.check_model_config(config)
    provenance = read_json(run / 'normalization_provenance.json')
    require(config['data_version'] == provenance['data_version'] == manifest['data_version'], 'Data version mismatch')
    require(provenance['fit_episode_ids'] == config['split']['train_ids'] and provenance['validation_excluded'] is True,
            'Expected train-only normalization')
    hashes = config['source']['source_hashes']
    require(len(hashes) == 48, 'Expected48 source/asset files')
    for name, expected in hashes.items():
        relative = Path(name)
        require(not relative.is_absolute() and '..' not in relative.parts, 'Unsafe source path')
        source = (root / 'act' / relative).resolve(strict=True)
        require(source.is_relative_to(root / 'act') and digest(source) == expected, f'Source mismatch: {name}')
    stats, _ = debug.load_stats(run / 'dataset_stats.pkl')
    cache = Path(os.environ.get('TORCH_HOME', str(Path(os.environ.get('XDG_CACHE_HOME', str(Path.home() / '.cache'))) / 'torch')))
    cache = cache / 'hub/checkpoints/resnet18-f37072fd.pth'
    require(cache.is_file() and digest(cache) == 'f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec',
            'Verified local ImageNet ResNet18 cache required; no downloading')
    backend = os.environ.get('MUJOCO_GL', 'osmesa')
    require(backend in ('osmesa', 'egl') and os.environ.get('PYOPENGL_PLATFORM', backend) == backend,
            'Render backend mismatch')
    return {'assets': assets, 'training_manifest': {'path': str(run / 'manifest.json'), 'sha256': digest(run / 'manifest.json')},
            'data_version': config['data_version'], 'source_commit': config['source']['upstream_commit'],
            'source_files_verified': 48, 'backbone_cache': {'path': str(cache), 'sha256': digest(cache)},
            'tool_sha256': tools(root), 'render_backend': backend,
            'environment_packages': environment_snapshot()['packages']}, config, stats


def exclusion_poses(root):
    import numpy as np
    references = {'demonstrations': root / 'outputs/outputs/outputs/DATA-002/collection.json',
                  'debug': root / 'outputs/EVAL-DEBUG-D5-3ep-01/initial_states.json'}
    collection = read_json(references['demonstrations'])
    attempts = [entry for entry in collection['attempts'] if entry['status'] == 'qualified']
    require(len(attempts) == 50 and sorted(entry['qualified_id'] for entry in attempts) == list(range(50)),
            'Expected all50 unique formal demonstration IDs')
    demo = np.asarray([entry['initial_cube_pose'] for entry in attempts], dtype=np.float64)
    debug_states = read_json(references['debug'])
    other = np.asarray([entry['box_pose'] for entry in debug_states['episodes']], dtype=np.float64)
    require(demo.shape == (50, 7) and other.shape == (3, 7), 'Wrong exclusion pose shape')
    poses = np.concatenate((demo, other))
    require(bool(np.isfinite(poses).all()), 'Nonfinite exclusion pose')
    return poses, {key: {'path': str(path), 'sha256': digest(path)} for key, path in references.items()}


def validate_poses(episodes, excluded):
    import numpy as np
    require(isinstance(episodes, list) and len(episodes) == 100, 'Exactly100 formal states required')
    require([entry.get('state_id') for entry in episodes] == [f'{i:03d}' for i in range(100)], 'State IDs must be000..099 in order')
    require(all(set(entry) == {'state_id', 'box_pose'} for entry in episodes), 'Unexpected state fields')
    poses = np.asarray([entry['box_pose'] for entry in episodes], dtype=np.float64)
    require(poses.shape == (100, 7) and bool(np.isfinite(poses).all()), 'Expected finite100x7 poses')
    require(bool(((poses[:, 0] >= 0) & (poses[:, 0] < .2) & (poses[:, 1] >= .4) & (poses[:, 1] < .6)).all()), 'Pose outside task distribution')
    require(bool(np.array_equal(poses[:, 2:], np.tile([.05, 1., 0., 0., 0.], (100, 1)))), 'Wrong height/quaternion')
    matches = np.all(np.isclose(poses[:, None, :], poses[None, :, :], rtol=0, atol=1e-8), axis=2)
    require(int(matches.sum()) == 100, 'Duplicate/near-duplicate formal states')
    overlap = np.all(np.isclose(poses[:, None, :], excluded[None, :, :], rtol=0, atol=1e-8), axis=2)
    require(not bool(overlap.any()), 'Formal state overlaps demonstration/debug pose')
    return poses


def load_states(root, directory, bundle):
    directory = resolve(root, directory)
    verify_manifest(directory, 'formal_test_states', ['initial_states.json', 'protocol.json'])
    data, protocol = read_json(directory / 'initial_states.json'), read_json(directory / 'protocol.json')
    excluded, refs = exclusion_poses(root)
    require(data.get('schema_version') == 1 and data.get('purpose') == 'formal_test' and data.get('seed') == 60000
            and data.get('generator') == 'numpy.default_rng/PCG64', 'Wrong state provenance')
    require(data.get('exclusion_references') == refs, 'Exclusion references changed')
    validate_poses(data.get('episodes'), excluded)
    require(protocol.get('schema_version') == 1 and protocol.get('task') == debug.TASK, 'Wrong protocol/task')
    require(protocol.get('evaluation') == dict(episodes=100, max_steps=400, chunk_size=100, mode='chunk',
            policy_seed=0, expected_calls_per_episode=4, success_rule='max_reward_after_actions_1_to_400_equals_4'),
            'Formal evaluation protocol changed')
    require(protocol.get('conditions') == list(CONDITIONS), 'Wrong model conditions')
    require(protocol.get('initial_states_sha256') == digest(directory / 'initial_states.json'), 'State SHA mismatch')
    require(protocol.get('input_assets') == bundle['assets'] and protocol.get('data_version') == bundle['data_version'], 'Protocol asset/data mismatch')
    require(protocol.get('tool_sha256') == bundle['tool_sha256'], 'Frozen implementation changed; create a new version')
    require(protocol.get('model_config') == debug.MODEL_CONFIG, 'Protocol architecture mismatch')
    require(protocol.get('environment_packages') == bundle['environment_packages'], 'Frozen package versions changed')
    require(protocol.get('no_test_based_checkpoint_selection_or_tuning') is True, 'Test selection policy changed')
    return data, protocol


def load_baseline(root, directory, bundle, states_dir):
    directory = resolve(root, directory)
    verify_manifest(directory, 'untrained_reinitialized_seed0',
                    ['policy_untrained.ckpt', 'initialization_provenance.json', 'environment_snapshot.json'])
    provenance = read_json(directory / 'initialization_provenance.json')
    require(provenance.get('condition') == CONDITIONS[0] and provenance.get('schema_version') == 1, 'Wrong baseline condition')
    require(provenance.get('seed') == 0 and provenance.get('task_optimizer_steps') == 0, 'Baseline was task-trained')
    require(provenance.get('exact_historical_initial_checkpoint') is False, 'Baseline identity overstated')
    require(provenance.get('construction') == 'official build_ACT_model on CPU; ACTPolicy wrapper; no optimizer', 'Wrong initialization recipe')
    require(provenance.get('model_config') == debug.MODEL_CONFIG, 'Baseline architecture changed')
    require(provenance.get('input_assets') == bundle['assets'] and provenance.get('tool_sha256') == bundle['tool_sha256'], 'Baseline source/assets changed')
    require(provenance.get('protocol_sha256') == digest(resolve(root, states_dir) / 'protocol.json'), 'Baseline protocol mismatch')
    require(provenance.get('checkpoint_sha256') == digest(directory / 'policy_untrained.ckpt'), 'Baseline checkpoint identity mismatch')
    require(provenance.get('backbone_cache') == bundle['backbone_cache'] and provenance.get('imagenet_backbone_tensors_verified', 0) > 0,
            'Baseline ImageNet backbone not verified')
    require(provenance.get('cpu_checkpoint_roundtrip_verified') is True and provenance.get('forward_executed') is False,
            'Baseline preparation contract incomplete')
    require(read_json(directory / 'environment_snapshot.json').get('packages') == bundle['environment_packages'],
            'Baseline package environment changed')
    return provenance


def construct_cpu_policy(root, config, torch):
    """Use official model initialization without its forced CUDA/optimizer constructor."""
    sys.path.insert(0, str(root / 'act'))
    import policy
    from detr import main as detr_main
    from detr.models import build_ACT_model
    for module, relative in [(policy, 'policy.py'), (detr_main, 'detr/main.py'),
                             (sys.modules['detr.models.detr_vae'], 'detr/models/detr_vae.py'),
                             (sys.modules['detr.models.transformer'], 'detr/models/transformer.py')]:
        require(Path(module.__file__).resolve() == root / 'act' / relative, 'Wrong official module imported')
    args = detr_main.get_args_parser().parse_args(['--ckpt_dir', '.', '--policy_class', 'ACT',
            '--task_name', debug.TASK, '--seed', '0', '--num_epochs', '1'])
    for name, value in config['model_config'].items():
        setattr(args, name, value)
    with patch.object(torch.hub, 'download_url_to_file', side_effect=RuntimeError('C1 network download disabled')):
        model = build_ACT_model(args)
    wrapped = policy.ACTPolicy.__new__(policy.ACTPolicy)
    torch.nn.Module.__init__(wrapped)
    wrapped.model, wrapped.optimizer = model, None
    wrapped.kl_weight = config['model_config']['kl_weight']
    require(all(parameter.device.type == 'cpu' and parameter.dtype == torch.float32 for parameter in wrapped.parameters()),
            'Expected FP32 CPU model construction')
    return wrapped.eval()


def seed_cpu(torch):
    import numpy as np
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)


def environment_snapshot():
    return {'python': sys.version, 'executable': sys.executable,
            'packages': {name: importlib.metadata.version(name) for name in
                         ['torch', 'torchvision', 'numpy', 'mujoco', 'dm_control']}}


def tensor_signature(state, torch):
    return {name: {'shape': list(value.shape), 'dtype': str(value.dtype)} for name, value in state.items()
            if torch.is_tensor(value)}


def wilson(successes, count):
    import math
    require(type(successes) is int and type(count) is int and 0 <= successes <= count and count > 0, 'Invalid success/count')
    z = 1.959963984540054
    proportion = successes / count
    denominator = 1 + z * z / count
    center = (proportion + z * z / (2 * count)) / denominator
    radius = z * math.sqrt(proportion * (1 - proportion) / count + z * z / (4 * count * count)) / denominator
    return [max(0., center - radius), min(1., center + radius)]
