"""ACT environment/render verification and optional single-episode training smoke."""
import argparse
import csv
import hashlib
import importlib.metadata as md
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''): h.update(b)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--mode', choices=['env', 'render', 'smoke'], required=True)
    parser.add_argument('--updates', type=int, default=10)
    args = parser.parse_args()
    root = args.project_root.resolve(strict=True)
    out = args.out.resolve(); out.mkdir(parents=True, exist_ok=False)
    sys.path[:0] = [str(root / 'act'), str(root / 'act/detr')]
    report = {'mode': args.mode, 'project_root': str(root), 'python': sys.version,
              'executable': sys.executable, 'formal_training': False, 'validation': None,
              'task_success_rate': None, 'script_sha256': digest(Path(__file__))}
    try:
        import numpy as np
        import torch
        expected = {'torch':'2.2.2+cu121', 'torchvision':'0.17.2+cu121', 'numpy':'1.26.4',
                    'mujoco':'2.3.7', 'dm_control':'1.0.14', 'h5py':'3.10.0'}
        report['packages'] = {name: md.version(name) for name in expected}
        assert sys.version_info[:2] == (3, 10), 'Use the dedicated Python3.10 environment'
        assert report['packages'] == expected, f'Package mismatch: {report["packages"]}'
        assert torch.cuda.is_available(), 'CUDA unavailable; inspect nvidia-smi/driver/environment'
        prop = torch.cuda.get_device_properties(0)
        report['gpu'] = {'name':prop.name, 'memory_bytes':prop.total_memory,
                         'compute_capability':[prop.major, prop.minor], 'cuda_runtime':torch.version.cuda}
        torch.manual_seed(0); np.random.seed(0)
        if args.mode == 'env':
            x = torch.randn(128,128,device='cuda',requires_grad=True)
            loss = (x @ x.T).square().mean(); loss.backward(); torch.cuda.synchronize()
            assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
            import policy, constants, utils
            report['module_paths'] = {m.__name__:str(Path(m.__file__).resolve()) for m in [policy,constants,utils]}
            for p in report['module_paths'].values(): assert str(root / 'act') in p
            check = subprocess.run([sys.executable,'-m','pip','check'],capture_output=True,text=True)
            report['pip_check'] = {'exit_code':check.returncode,'text':check.stdout+check.stderr}
            assert check.returncode == 0
            import h5py
            ep = root / 'data/day02_demo_raw/episode_0.hdf5'
            with h5py.File(ep,'r') as f:
                assert f['action'].shape == (400,14)
                assert f['observations/images/top'].shape == (400,480,640,3)
                for name in ['action','observations/qpos','observations/qvel']:
                    assert np.isfinite(f[name][:]).all()
            report['episode_sha256'] = digest(ep)
            report['cuda_forward_backward_passed'] = True
        elif args.mode == 'render':
            import cv2
            from utils import sample_box_pose
            from sim_env import BOX_POSE, make_sim_env
            BOX_POSE[0] = sample_box_pose()
            env = make_sim_env('sim_transfer_cube_scripted')
            try:
                ts = env.reset(); frame = ts.observation['images']['top']
                assert frame.shape == (480,640,3) and np.ptp(frame) > 0
                assert cv2.imwrite(str(out/'render.png'),cv2.cvtColor(frame,cv2.COLOR_RGB2BGR))
                ts = env.step(ts.observation['qpos'].copy())
                assert np.isfinite(ts.observation['qpos']).all()
            finally:
                env.physics.free()
            report['render_and_step_passed'] = True
        else:
            # One real episode, training-only. No validation or formal success claim.
            assert 1 <= args.updates <= 100, 'Smoke is limited to 1..100 optimizer updates'
            import h5py
            from torch.nn import functional as F
            from detr.models import build_ACT_model
            from policy import kl_divergence
            ep = root / 'data/day02_demo_raw/episode_0.hdf5'
            before_sha = digest(ep)
            with h5py.File(ep,'r') as f:
                q = f['observations/qpos'][:]; actions = f['action'][:]
                assert q.shape == actions.shape == (400,14)
                qm, qs = q.mean(0), np.maximum(q.std(0,ddof=1),1e-2)
                am, ast = actions.mean(0), np.maximum(actions.std(0,ddof=1),1e-2)
                image_ds = f['observations/images/top']
                config = dict(backbone='resnet18',camera_names=['top'],num_queries=10,
                    hidden_dim=128,dim_feedforward=512,enc_layers=1,dec_layers=1,nheads=4,
                    dropout=0.1,pre_norm=False,masks=False,dilation=False,position_embedding='sine',lr_backbone=1e-5)
                cache = Path(torch.hub.get_dir())/'checkpoints/resnet18-f37072fd.pth'
                assert cache.is_file(), 'Set TORCH_HOME to the uploaded torch-cache directory'
                model = build_ACT_model(SimpleNamespace(**config)).cuda()
                opt = torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4)
                start_head = model.action_head.weight.detach().clone(); rows=[]
                torch.cuda.reset_peak_memory_stats(); model.train()
                for step in range(args.updates):
                    t = int(np.random.randint(0,400)); valid = min(10,400-t)
                    raw = np.zeros((10,14),dtype=np.float32);raw[:valid] = actions[t:t+valid]
                    mask = np.ones(10,dtype=bool);mask[:valid] = False
                    im = torch.from_numpy(image_ds[t].transpose(2,0,1).copy()).float().cuda()[None,None]/255
                    mean = im.new_tensor([.485,.456,.406]).view(1,1,3,1,1)
                    std = im.new_tensor([.229,.224,.225]).view(1,1,3,1,1)
                    image = (im-mean)/std
                    state = torch.from_numpy((q[t]-qm)/qs).float().cuda()[None]
                    target = torch.from_numpy((raw-am)/ast).float().cuda()[None]
                    pad = torch.from_numpy(mask).cuda()[None]
                    opt.zero_grad(set_to_none=True)
                    pred,_,(mu,logvar) = model(state,image,None,target,pad)
                    l1 = (F.l1_loss(target,pred,reduction='none') * ~pad.unsqueeze(-1)).mean()
                    kl = kl_divergence(mu,logvar)[0][0]; loss = l1 + 10*kl
                    assert torch.isfinite(loss);loss.backward()
                    grad = model.action_head.weight.grad
                    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum()>0
                    opt.step();rows.append({'update':step+1,'start_index':t,'loss':loss.item(),'l1':l1.item(),'kl':kl.item()})
                    print(rows[-1],flush=True)
                delta = (model.action_head.weight-start_head).abs().max().item();assert delta>0
                model.eval()
                with torch.inference_mode(): reference = model(state,image,None)[0]
                saved = {'model_state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},
                         'model_config':config,'updates':len(rows),'training_only_single_episode':True}
                torch.save(saved,out/'smoke_checkpoint.pt')
                loaded = torch.load(out/'smoke_checkpoint.pt',map_location='cpu',weights_only=True)
                restored = build_ACT_model(SimpleNamespace(**loaded['model_config'])).cuda()
                restored.load_state_dict(loaded['model_state_dict']); restored.eval()
                with torch.inference_mode(): torch.testing.assert_close(restored(state,image,None)[0],reference)
            assert digest(ep) == before_sha
            with (out/'loss.csv').open('x',newline='',encoding='utf-8') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
            np.savez(out/'normalization_single_episode_debug.npz',qpos_mean=qm,qpos_std=qs,action_mean=am,action_std=ast)
            report.update(updates=len(rows),reload_verified=True,output_shape=list(reference.shape),
                action_head_max_change=delta,episode_sha256=before_sha,data_source='real simulation episode_0',
                normalization_scope='single training-only episode; no validation/test, not formal stats',
                gpu_peak_tensor_memory_mib=torch.cuda.max_memory_allocated()/1024**2,model_config=config)
        report['status']='passed'
    except Exception as e:
        report['status']='failed';report['error']=f'{type(e).__name__}: {e}'
        raise
    finally:
        (out/'result.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False),flush=True)


if __name__ == '__main__': main()
