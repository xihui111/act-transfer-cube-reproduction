"""Day 1 teaching exercises; synthetic data, never a robot benchmark."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace


def save_records(out, rows, summary):
    with (out / 'loss.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / 'metrics.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    ax.plot([r['step'] for r in rows], [r['loss'] for r in rows])
    ax.set(xlabel='Optimizer update', ylabel='Loss before update', title='Teaching exercise')
    fig.tight_layout()
    fig.savefig(out / 'loss.png', dpi=140)
    plt.close(fig)


def basics(out):
    import torch
    from torch import nn
    torch.manual_seed(0)
    x = torch.linspace(-1, 1, 41).reshape(-1, 1)
    y = 2 * x + 1
    model = nn.Linear(1, 1)
    nn.init.zeros_(model.weight)
    nn.init.zeros_(model.bias)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    print('Data: y = 2*x + 1; 41 synthetic samples; full batch; CPU')
    print('Initial w=0, b=0; expected w approaches 2 and b approaches 1')
    rows = []
    model.train()
    for step in range(1, 81):
        # Clear the previous gradient; PyTorch otherwise accumulates gradients.
        optimizer.zero_grad(set_to_none=True)
        prediction = model(x)                 # Forward pass.
        loss = nn.functional.mse_loss(prediction, y)
        assert torch.isfinite(loss).item()
        loss.backward()                       # Compute gradients; no weight update yet.
        if step == 1:
            print('After backward, before optimizer.step:')
            print(f'  w={model.weight.item():.4f}, b={model.bias.item():.4f}')
            print(f'  dw={model.weight.grad.item():.4f}, db={model.bias.grad.item():.4f}')
        optimizer.step()                       # Update weights using gradients.
        row = dict(step=step, loss=loss.item(), w=model.weight.item(), b=model.bias.item())
        rows.append(row)
        if step in (1, 2, 5, 10, 20, 40, 80):
            print(f"step={step:2d} loss_before_update={row['loss']:.6f} "
                  f"w_after={row['w']:.4f} b_after={row['b']:.4f}")

    model.eval()
    with torch.inference_mode():
        reference = model(x).clone()
        final_loss = nn.functional.mse_loss(reference, y).item()
    checkpoint = out / 'linear_checkpoint.pt'
    torch.save({'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(), 'updates': 80,
                'exercise_only': True}, checkpoint)
    restored = nn.Linear(1, 1)
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    restored.load_state_dict(saved['model_state_dict'])
    restored.eval()
    with torch.inference_mode():
        torch.testing.assert_close(restored(x), reference)
    print('Checkpoint reload: PASS')
    print(f'Final full-batch MSE: {final_loss:.8f}')
    save_records(out, rows, {'exercise_only': True, 'data': 'synthetic linear relation',
                            'seed': 0, 'device': 'cpu', 'updates': 80,
                            'final_training_mse': final_loss,
                            'w': model.weight.item(), 'b': model.bias.item(),
                            'reload_verified': True})


def resolve_act_source(project_root):
    # Current layout keeps upstream code in ACT-2/act; accept the earlier
    # flat checkout too, so archived teaching commands remain usable.
    for candidate in (project_root / 'act', project_root):
        if (candidate / 'policy.py').is_file() and (candidate / 'detr/models').is_dir():
            return candidate
    raise FileNotFoundError(f'ACT source not found under {project_root}')


def act_exercise(out, project_root):
    import torch
    from torch.nn import functional as F
    assert torch.cuda.is_available(), 'CUDA required for this small ACT exercise'
    source_root = resolve_act_source(project_root)
    sys.path.insert(0, str(source_root))
    from detr.models import build_ACT_model
    from policy import kl_divergence

    # The original policy factory parses training CLI arguments again. We use
    # its underlying model builder directly, without changing upstream code.
    cached = Path(torch.hub.get_dir()) / 'checkpoints/resnet18-f37072fd.pth'
    if not cached.is_file():
        raise FileNotFoundError('ResNet18 weights missing; download the weights as in the installation guide')
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.set_num_threads(2)
    config = dict(backbone='resnet18', camera_names=['top'], num_queries=10,
                  hidden_dim=128, dim_feedforward=512, enc_layers=1, dec_layers=1,
                  nheads=4, dropout=0.1, pre_norm=False, masks=False, dilation=False,
                  position_embedding='sine', lr_backbone=1e-4)
    model = build_ACT_model(SimpleNamespace(**config)).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    torch.cuda.reset_peak_memory_stats()

    # Synthetic normalized robot states/action targets and synthetic RGB pixels.
    # They have no robot-task semantics and are not safe to execute in an env.
    image = torch.rand(1, 1, 3, 96, 96, device='cuda')
    qpos = torch.randn(1, 14, device='cuda') * 0.1
    target = torch.randn(1, 10, 14, device='cuda') * 0.1
    is_pad = torch.zeros(1, 10, dtype=torch.bool, device='cuda')
    mean = image.new_tensor([0.485, 0.456, 0.406]).reshape(1, 1, 3, 1, 1)
    std = image.new_tensor([0.229, 0.224, 0.225]).reshape(1, 1, 3, 1, 1)
    normalized_image = (image - mean) / std
    print('EXERCISE ONLY: synthetic data, small ACT, actual updates recorded in CSV; no task-success claim')
    print('ACT source:', source_root)
    print('image:', tuple(image.shape), 'qpos:', tuple(qpos.shape))
    print('target:', tuple(target.shape), 'is_pad:', tuple(is_pad.shape))
    print('is_pad=False means a real target position, not padding')
    initial_head = model.action_head.weight.detach().clone()
    rows = []
    model.train()
    for step in range(0, 10):
        optimizer.zero_grad(set_to_none=True)
        predicted, _, (mu, logvar) = model(qpos, normalized_image, None, target, is_pad)
        # Same L1-mask and KL definitions as the installed original policy.py.
        l1 = (F.l1_loss(target, predicted, reduction='none') * ~is_pad.unsqueeze(-1)).mean()
        kl = kl_divergence(mu, logvar)[0][0]
        loss = l1 + 10 * kl
        assert torch.isfinite(loss).item()
        loss.backward()
        grad = model.action_head.weight.grad
        assert grad is not None and torch.isfinite(grad).all().item()
        assert grad.abs().sum().item() > 0
        grad_mean = grad.abs().mean().item()
        optimizer.step()
        row = dict(step=step, loss=loss.item(), l1=l1.item(), kl=kl.item(),
                   action_head_mean_abs_gradient=grad_mean)
        rows.append(row)
        print(f"step={step} loss={row['loss']:.6f} L1={row['l1']:.6f} "
              f"KL={row['kl']:.6f} head_gradient={grad_mean:.6f}")

    delta = (model.action_head.weight.detach() - initial_head).abs().max().item()
    assert delta > 0, 'Action head weights did not change'
    model.eval()
    with torch.inference_mode():
        # Omit future target actions: original ACT uses latent z=0 at inference.
        reference, _, _ = model(qpos, normalized_image, None)
        assert reference.shape == (1, 10, 14)
    checkpoint = out / 'exercise_act_weights.pt'
    torch.save({'model_state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                'model_config': config, 'exercise_only': True, 'updates': len(rows)}, checkpoint)
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    restored = build_ACT_model(SimpleNamespace(**saved['model_config'])).cuda()
    restored.load_state_dict(saved['model_state_dict'])
    restored.eval()
    with torch.inference_mode():
        reloaded_prediction, _, _ = restored(qpos, normalized_image, None)
        torch.testing.assert_close(reloaded_prediction, reference)
    peak = torch.cuda.max_memory_allocated() / (1024 ** 2)
    print('Action head max parameter change:', delta)
    print('Inference action chunk:', tuple(reference.shape))
    print('Checkpoint reload: PASS')
    print(f'Peak allocated tensor memory: {peak:.1f} MiB')
    save_records(out, rows, {'exercise_only': True, 'data': 'synthetic', 'seed': 0,
                            'updates': len(rows), 'device': torch.cuda.get_device_name(0),
                            'model_config': config, 'kl_weight': 10, 'learning_rate': 1e-4,
                            'output_shape': list(reference.shape),
                            'action_head_max_change': delta, 'reload_verified': True,
                            'peak_allocated_tensor_memory_mib': peak,
                            'optimizer_state_saved': False,
                            'full_training_resume_supported': False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['basics', 'act'])
    parser.add_argument('--project-root', type=Path, default=Path.cwd())
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    project_root = args.project_root.resolve()
    out = args.out or project_root / 'outputs/day01_part2' / args.mode
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    if args.mode == 'basics':
        basics(out)
    else:
        act_exercise(out, project_root)
    print('Outputs:', out)


if __name__ == '__main__':
    main()
