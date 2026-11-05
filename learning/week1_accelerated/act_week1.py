"""Original ACT: qualified demos, episode split, train-only stats and bounded training."""
import argparse
from contextlib import redirect_stdout
import csv
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import pickle
import random
import shutil
import signal
import sys
import time
import traceback
from types import MethodType
from unittest.mock import patch


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def save_json(path,data):
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    os.replace(temporary,path)


def source_info(root):
    contract=json.loads(Path(__file__).with_name('source-contract.json').read_text())
    hashes={n:digest(root/'act'/n) for n in contract['source_hashes']}
    assert hashes==contract['source_hashes'],'Upstream source differs from the verified source contract'
    return {'upstream_commit':'742c753c0d4a5d87076c8f69e5628c79a8cc5488',
            'source_hashes':hashes,'runner_sha256':digest(Path(__file__))}


def top_only(task,physics,ee):
    """Same physical state fields as upstream; omit unused angle/vis renders only."""
    import numpy as np
    obs={'qpos':task.get_qpos(physics),'qvel':task.get_qvel(physics),
         'env_state':task.get_env_state(physics),
         'images':{'top':physics.render(height=480,width=640,camera_id='top')}}
    if ee:
        obs['mocap_pose_left']=np.concatenate([physics.data.mocap_pos[0],physics.data.mocap_quat[0]]).copy()
        obs['mocap_pose_right']=np.concatenate([physics.data.mocap_pos[1],physics.data.mocap_quat[1]]).copy()
        obs['gripper_ctrl']=physics.data.ctrl.copy()
    return obs


class TraceEnv:
    def __init__(self,env,ee):
        self.env=env;self.rewards=[];self.initial_pose=None
        env.task.get_observation=MethodType(lambda task,physics:top_only(task,physics,ee),env.task)
    def __getattr__(self,name):return getattr(self.env,name)
    def reset(self):
        ts=self.env.reset();self.initial_pose=ts.observation['env_state'].copy();return ts
    def step(self,action):
        ts=self.env.step(action);self.rewards.append(float(ts.reward));return ts


def audit_episode(path):
    import h5py,numpy as np
    with h5py.File(path,'r') as f:
        assert bool(f.attrs['sim'])
        for name in ['observations/qpos','observations/qvel','action']:
            x=f[name][:];assert x.shape==(400,14) and x.dtype==np.float32 and np.isfinite(x).all()
        images=f['observations/images/top'];assert images.shape==(400,480,640,3) and images.dtype==np.uint8
        for t in [0,200,399]:assert np.ptp(images[t])>0
        rewards=f['rewards'][:];assert rewards.shape==(400,) and np.isfinite(rewards).all()
        assert float(rewards.max())==4,'Did not reach reward 4 in first 400 transitions'
        assert f['initial_cube_pose'].shape==(7,)
    return digest(path)


def collect(args,root,data,record):
    import h5py,numpy as np
    import record_sim_episodes as original
    assert args.target>=2 and args.max_attempts>=args.target
    manifest_path=record/'collection.json'
    info=source_info(root)
    if args.resume:
        manifest=json.loads(manifest_path.read_text())
        assert manifest['seed']==args.seed and manifest['target']==args.target and manifest['source']==info,'Resume configuration/source changed'
        for row in manifest['attempts']:
            if row.get('qualified_id') is not None:
                assert digest(data/f"episode_{row['qualified_id']}.hdf5")==row['sha256']
    else:
        assert not data.exists() and not record.exists(),'Use fresh directories, or --resume for this collector'
        assert shutil.disk_usage(root).free > args.max_attempts*400*480*640*3*1.05+3*1024**3,'Insufficient free disk for the configured attempt limit'
        data.mkdir(parents=True);record.mkdir(parents=True)
        manifest={'target':args.target,'seed':args.seed,'attempts':[],'qualified_ids':[],
            'source':info,'reward_rule':'max(rewards[:400]) == 4; also save final reward',
            'camera_mode':'top-only observations; unchanged physics and expert; upstream joint replay still executes 401 transitions'}
        save_json(manifest_path,manifest)
    start=time.monotonic()
    for _ in range(args.max_attempts):
        if len(manifest['qualified_ids'])>=args.target:break
        if time.monotonic()-start>args.collect_minutes*60:break
        existing=[int(p.name.split('_')[-1]) for p in record.glob('attempt_*') if p.is_dir()]
        attempt=max(existing,default=-1)+1
        if attempt>=args.max_attempts or shutil.disk_usage(root).free<2*1024**3:break
        attempt_dir=record/f'attempt_{attempt:04d}';attempt_dir.mkdir()
        seed=args.seed+attempt;np.random.seed(seed);envs=[]
        ee_factory=original.make_ee_sim_env;joint_factory=original.make_sim_env
        def wrap(factory,ee):
            def create(name):
                env=TraceEnv(factory(name),ee);envs.append(env);return env
            return create
        row={'attempt':attempt,'seed':seed,'qualified_id':None,'status':'failed'}
        tick=time.monotonic()
        try:
            with (attempt_dir/'record.log').open('x',encoding='utf-8') as log:
                with patch.object(original,'make_ee_sim_env',wrap(ee_factory,True)),patch.object(original,'make_sim_env',wrap(joint_factory,False)),redirect_stdout(log):
                    original.main({'task_name':'sim_transfer_cube_scripted','dataset_dir':str(attempt_dir),
                                   'num_episodes':1,'onscreen_render':False})
            assert len(envs)==2 and len(envs[1].rewards)==401
            path=attempt_dir/'episode_0.hdf5';rewards=np.asarray(envs[1].rewards[:400],dtype=np.float32)
            with h5py.File(path,'a') as f:
                f.create_dataset('rewards',data=rewards)
                f.create_dataset('initial_cube_pose',data=envs[0].initial_pose)
                f.attrs['collection_seed']=seed;f.attrs['attempt_id']=attempt
                f.attrs['max_reward_400']=float(rewards.max());f.attrs['last_reward_400']=float(rewards[-1])
                f.attrs['extra_replay_reward_401']=envs[1].rewards[400]
                f.attrs['source_commit']=info['upstream_commit']
            row.update(max_reward_400=float(rewards.max()),last_reward_400=float(rewards[-1]),
                ee_max_reward=float(max(envs[0].rewards)),
                initial_cube_pose=envs[0].initial_pose.tolist(),path=str(path.relative_to(root)))
            checksum=audit_episode(path)
            qid=len(manifest['qualified_ids']);destination=data/f'episode_{qid}.hdf5'
            os.link(path,destination)  # Preserve every attempt; avoid duplicating image storage.
            row.update(qualified_id=qid,sha256=checksum,status='qualified')
            manifest['qualified_ids'].append(qid)
        except Exception as error:
            row['error']=f'{type(error).__name__}: {error}'
            (attempt_dir/'error.txt').write_text(traceback.format_exc(),encoding='utf-8')
        finally:
            for env in envs:
                env.physics.free()
            row['elapsed_seconds']=time.monotonic()-tick
            manifest['attempts'].append(row);manifest['qualified_count']=len(manifest['qualified_ids'])
            save_json(manifest_path,manifest)
            with (record/'attempts.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
        print(f"attempt={attempt} qualified={len(manifest['qualified_ids'])}/{args.target} max_reward_400={row.get('max_reward_400')} seconds={row['elapsed_seconds']:.1f}",flush=True)
    manifest['target_reached']=len(manifest['qualified_ids'])>=args.target
    save_json(manifest_path,manifest)
    assert manifest['target_reached'],'Collection incomplete; retained all progress. Rerun collect with --resume, or inspect failed attempt logs.'
    return manifest


def prepare_split(data,record,seed):
    import numpy as np,h5py
    manifest=json.loads((record/'collection.json').read_text());ids=manifest['qualified_ids']
    assert manifest['target_reached'] and len(ids)>=2
    split_path=record/'split.json'
    if split_path.exists():
        split=json.loads(split_path.read_text());assert split['seed']==seed
    else:
        shuffled=np.random.default_rng(seed).permutation(ids).tolist();cut=int(.8*len(ids))
        split={'seed':seed,'train_ids':shuffled[:cut],'validation_ids':shuffled[cut:],
               'rule':'whole episodes; disjoint; no test episodes used'}
        assert split['train_ids'] and split['validation_ids'];save_json(split_path,split)
    assert not set(split['train_ids'])&set(split['validation_ids'])
    assert set(split['train_ids']+split['validation_ids'])==set(ids)
    for row in manifest['attempts']:
        if row.get('qualified_id') is not None:assert digest(data/f"episode_{row['qualified_id']}.hdf5")==row['sha256']
    q=[];a=[]
    for i in split['train_ids']:
        with h5py.File(data/f'episode_{i}.hdf5','r') as f:q.append(f['observations/qpos'][:]);a.append(f['action'][:])
    q=np.stack(q);a=np.stack(a)
    stats={'qpos_mean':q.mean((0,1)).astype(np.float32),'qpos_std':np.maximum(q.std((0,1),ddof=1),1e-2).astype(np.float32),
           'action_mean':a.mean((0,1)).astype(np.float32),'action_std':np.maximum(a.std((0,1),ddof=1),1e-2).astype(np.float32),'example_qpos':q[-1]}
    return split,stats,digest(record/'collection.json')


def train(args,root,data,record,out):
    import numpy as np,torch
    from torch.utils.data import DataLoader
    from utils import EpisodicDataset
    from policy import ACTPolicy
    split,stats,data_version=prepare_split(data,record,args.seed)
    if args.kind=='baseline':
        assert args.preflight is not None,'Baseline requires --preflight from a passed configuration-short run'
        pre=json.loads(args.preflight.read_text())
        assert pre['status']=='passed' and pre['reload_verified'] and pre['actual_updates']>=args.required_preflight_steps
        assert pre['data_version']==data_version and pre['model_profile']==args.profile and pre['batch']==args.batch
        counts=json.loads(args.preflight.with_name('manifest.json').read_text())
        assert counts['counter_consistent'] and counts['csv_rows']==counts['actual_updates']==pre['actual_updates']
    assert not out.exists(),'Preserve existing run; use a new --out'
    out.mkdir(parents=True)
    model_config={'lr':1e-5,'lr_backbone':1e-5,'backbone':'resnet18','camera_names':['top'],'kl_weight':10,
        'num_queries':100,'hidden_dim':512,'dim_feedforward':3200,'enc_layers':4,'dec_layers':7,'nheads':8}
    if args.profile=='tiny':model_config.update(num_queries=10,hidden_dim=128,dim_feedforward=512,enc_layers=1,dec_layers=1,nheads=4)
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    assert torch.cuda.is_available();assert Path(torch.hub.get_dir(),'checkpoints/resnet18-f37072fd.pth').is_file()
    config={'kind':args.kind,'profile':args.profile,'seed':args.seed,'batch':args.batch,'steps':args.steps,
        'max_minutes':args.train_minutes,'validation_every':args.val_every,'model_config':model_config,
        'split':split,'data_version':data_version,'source':source_info(root),'precision':'fp32',
        'validation_sampling':'one reproducible start per validation episode, fixed seed 10000',
        'exact_resume_supported':False}
    save_json(out/'config_resolved.json',config)
    env={'python':sys.version,'executable':sys.executable,'gpu':torch.cuda.get_device_name(0),
         'cuda_runtime':torch.version.cuda,'packages':{k:md.version(k) for k in ['torch','torchvision','numpy','h5py','mujoco','dm_control']}}
    save_json(out/'environment_snapshot.json',env)
    with (out/'dataset_stats.pkl').open('xb') as f:pickle.dump(stats,f)
    save_json(out/'normalization_provenance.json',{'fit_episode_ids':split['train_ids'],'validation_excluded':True,'data_version':data_version})
    train_ds=EpisodicDataset(split['train_ids'],str(data),['top'],stats)
    val_ds=EpisodicDataset(split['validation_ids'],str(data),['top'],stats)
    train_dl=DataLoader(train_ds,batch_size=args.batch,shuffle=True,num_workers=0,pin_memory=True,
                        generator=torch.Generator().manual_seed(args.seed))
    val_dl=DataLoader(val_ds,batch_size=args.batch,shuffle=False,num_workers=0,pin_memory=True)
    dummy=['act_week1','--ckpt_dir',str(out),'--policy_class','ACT','--task_name','sim_transfer_cube_scripted',
           '--seed',str(args.seed),'--num_epochs','1']
    def build():
        with patch.object(sys,'argv',dummy):return ACTPolicy(model_config)
    policy=build();optimizer=policy.configure_optimizers()
    initial=policy.model.action_head.weight.detach().clone();stop=[False]
    signal.signal(signal.SIGTERM,lambda *_:stop.__setitem__(0,True))
    def forward(batch,training=True):
        image,qpos,actions,pad=[x.cuda(non_blocking=True) for x in batch]
        return policy(qpos,image,actions,pad)
    def validation(step):
        nonlocal best_loss,best_step
        np_state=np.random.get_state();np.random.seed(10000)
        total=0.;count=0
        try:
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.manual_seed(10000);policy.eval()
                with torch.inference_mode():
                    for batch in val_dl:
                        value=forward(batch)['loss'];assert torch.isfinite(value)
                        size=batch[0].shape[0];total+=value.item()*size;count+=size
        finally:np.random.set_state(np_state)
        loss=total/count
        if loss<best_loss:
            best_loss=loss;best_step=step;torch.save(policy.state_dict(),out/'policy_best.ckpt')
        val_rows.append({'step':step,'validation_loss':loss,'sample_count':count});policy.train()
        print(f'validation step={step} loss={loss:.6f}',flush=True)
    rows=[];val_rows=[];step=0;best_loss=float('inf');best_step=None;start=time.monotonic();interrupted=False
    torch.cuda.reset_peak_memory_stats()
    try:
        validation(0)
        policy.train()
        while step<args.steps and not stop[0]:
            for batch in train_dl:
                if step>=args.steps or stop[0] or time.monotonic()-start>args.train_minutes*60:break
                tick=time.monotonic();optimizer.zero_grad(set_to_none=True)
                loss_dict=forward(batch);loss=loss_dict['loss'];assert torch.isfinite(loss)
                loss.backward();grad=policy.model.action_head.weight.grad
                assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum()>0
                optimizer.step();torch.cuda.synchronize();step+=1
                row={'step':step,**{k:float(v.detach().item()) for k,v in loss_dict.items()},'step_seconds':time.monotonic()-tick}
                rows.append(row)
                if step%10==0 or step==1:print(row,flush=True)
                if step%args.val_every==0:
                    validation(step);torch.save(policy.state_dict(),out/'policy_last.ckpt')
                    write_csv(out/'loss.csv',rows);write_csv(out/'validation.csv',val_rows)
            if time.monotonic()-start>args.train_minutes*60:break
    except KeyboardInterrupt:interrupted=True
    finally:
        torch.save(policy.state_dict(),out/'policy_last.ckpt')
        torch.save({'optimizer_state_dict':optimizer.state_dict(),'updates':step,'exact_resume_supported':False},out/'optimizer_state.pt')
        write_csv(out/'loss.csv',rows);write_csv(out/'validation.csv',val_rows)
    assert step==len(rows) and step>0
    if val_rows[-1]['step']!=step:validation(step);write_csv(out/'validation.csv',val_rows)
    delta=(policy.model.action_head.weight-initial).abs().max().item();assert delta>0
    policy.eval();image,qpos,actions,pad=[x.cuda() for x in batch]
    with torch.inference_mode():reference=policy(qpos,image)
    restored=build();restored.load_state_dict(torch.load(out/'policy_last.ckpt',map_location='cpu',weights_only=True));restored.eval()
    with torch.inference_mode():torch.testing.assert_close(restored(qpos,image),reference,rtol=1e-4,atol=1e-5)
    elapsed=time.monotonic()-start
    metrics={'status':'passed' if step==args.steps and not interrupted else 'stopped_early','actual_updates':step,
        'requested_updates':args.steps,'batch':args.batch,'data_version':data_version,'model_profile':args.profile,'run_kind':args.kind,
        'best_validation_loss':best_loss,'best_step':best_step,'reload_verified':True,'action_head_max_change':delta,
        'elapsed_seconds':elapsed,'mean_training_step_seconds':sum(r['step_seconds'] for r in rows)/len(rows),
        'peak_tensor_memory_mib':torch.cuda.max_memory_allocated()/1024**2,'task_success_rate':None,
        'formal_baseline':args.kind=='baseline','stop_requested':stop[0],'interrupted':interrupted,
        'estimated_10000_step_training_seconds_excluding_validation_io':10000*sum(r['step_seconds'] for r in rows)/len(rows)}
    metrics['estimated_10000_update_wall_seconds_from_current_short_run']=elapsed/step*10000
    metrics['timing_note']='Mean step excludes DataLoader wait; wall projection includes short-run validation/save/reload and is only a rough estimate'
    save_json(out/'result.json',metrics)
    audit_run_artifacts(out)
    print(json.dumps(metrics,ensure_ascii=False),flush=True)


def write_csv(path,rows):
    if not rows:return
    temporary=path.with_name(path.name+'.tmp')
    with temporary.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    os.replace(temporary,path)


def audit_run_artifacts(out):
    result=json.loads((out/'result.json').read_text())
    with (out/'loss.csv').open(newline='') as f:count=len(list(csv.DictReader(f)))
    assert count==result['actual_updates'],'CSV/optimizer update count mismatch'
    names=['config_resolved.json','environment_snapshot.json','dataset_stats.pkl','normalization_provenance.json',
           'loss.csv','validation.csv','policy_best.ckpt','policy_last.ckpt','optimizer_state.pt','result.json']
    assert all((out/n).is_file() for n in names)
    save_json(out/'manifest.json',{'actual_updates':count,'csv_rows':count,'counter_consistent':True,
        'data_version':result['data_version'],'artifact_sha256':{n:digest(out/n) for n in names}})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['collect','train','all'])
    p.add_argument('--project-root',type=Path,required=True)
    p.add_argument('--data',type=Path,default=Path('data/transfer_cube_v1'))
    p.add_argument('--record',type=Path,default=Path('outputs/DATA-002'))
    p.add_argument('--out',type=Path,default=Path('outputs/EXP-000'))
    p.add_argument('--seed',type=int,default=0);p.add_argument('--target',type=int,default=50)
    p.add_argument('--resume',action='store_true');p.add_argument('--max-attempts',type=int,default=150)
    p.add_argument('--collect-minutes',type=float,default=30);p.add_argument('--train-minutes',type=float,default=20)
    p.add_argument('--backend',choices=['egl','osmesa'],default='egl')
    p.add_argument('--steps',type=int,default=200);p.add_argument('--batch',type=int,default=8)
    p.add_argument('--profile',choices=['baseline','tiny'],default='baseline')
    p.add_argument('--kind',choices=['short','baseline'],default='short');p.add_argument('--val-every',type=int,default=100)
    p.add_argument('--preflight',type=Path);p.add_argument('--required-preflight-steps',type=int,default=200)
    args=p.parse_args();root=args.project_root.resolve(strict=True)
    assert args.steps>0 and args.batch>0 and args.val_every>0
    os.environ.update(MUJOCO_GL=args.backend,PYOPENGL_PLATFORM=args.backend,MPLBACKEND='Agg')
    sys.path[:0]=[str(root/'act'),str(root/'act/detr')]
    resolve=lambda path:path.resolve() if path.is_absolute() else (root/path).resolve()
    data,record,out=map(resolve,[args.data,args.record,args.out])
    for path in [data,record,out]:assert root in path.parents,'Keep output paths within project root'
    if args.mode in ['collect','all']:collect(args,root,data,record)
    if args.mode in ['train','all']:train(args,root,data,record,out)


if __name__=='__main__':main()
