"""Run on the user's cloud host: prepare a dedicated ACT environment, no training."""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import shutil
import subprocess
import sys
import tarfile

EXPECTED = {
    'act-code.tar.gz':'fedb2995a6c9901afaaacd4685a4a30805f37368717f8e66aaa32755c925f191',
    'one-demo.tar.gz':'73537e74e495835501981b3f937e479f9a13c7ea6ba8a275dadbe451cf32f17b',
    'resnet18-cache.tar.gz':'52b384d26397678616dc5b9a01d131f6d0d1d29bc007b872f668131262db53bf'
}


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()


def unpack_preserving(archive, destination):
    """Never overwrite files, accept only regular files under approved prefixes."""
    destination=destination.resolve()
    with tarfile.open(archive,'r:gz') as tf:
        members=tf.getmembers()
        for m in members:
            p=PurePosixPath(m.name)
            if not m.isfile() or p.is_absolute() or '..' in p.parts or p.parts[0] not in ['ACT-2','torch-cache']:
                raise RuntimeError(f'Unexpected archive member: {m.name}')
            target=(destination/m.name).resolve()
            if destination not in target.parents: raise RuntimeError('Archive path escape')
            if target.exists():
                with tf.extractfile(m) as source:
                    h=hashlib.sha256()
                    for block in iter(lambda:source.read(4*1024*1024),b''): h.update(block)
                if target.is_symlink() or not target.is_file() or digest(target)!=h.hexdigest():
                    raise RuntimeError(f'Existing file differs; use a new --workspace: {target}')
        for m in members:
            target=destination/m.name
            if target.exists(): continue
            target.parent.mkdir(parents=True,exist_ok=True)
            with tf.extractfile(m) as source, target.open('xb') as output:
                shutil.copyfileobj(source,output)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--incoming',type=Path,default=Path.cwd())
    p.add_argument('--workspace',type=Path,default=Path.home()/'act_week1_v100')
    p.add_argument('--env-name',default='act')
    p.add_argument('--resume-existing',action='store_true',help='Complete only a Python3.10 environment with compatible/absent torch')
    p.add_argument('--check-only',action='store_true',help='Do not install or change packages')
    p.add_argument('--install-system-libs',action='store_true',help='Explicitly install Ubuntu user-space GL libs; never drivers')
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args()
    if sys.platform!='linux': raise RuntimeError('Run this on the Ubuntu cloud host')
    if args.check_only and args.install_system_libs: raise RuntimeError('check-only cannot install system libraries')
    if not args.env_name or not all(c.isalnum() or c in '_-' for c in args.env_name): raise RuntimeError('Invalid env name')
    if args.env_name=='base': raise RuntimeError('Never target the base environment')
    here=Path(__file__).resolve().parent
    incoming=args.incoming.resolve(strict=True);workspace=args.workspace.resolve()
    project=workspace/'ACT-2'
    for name,expected in EXPECTED.items():
        f=incoming/name
        if not f.is_file(): raise FileNotFoundError(f'Upload this existing local-prep file: {f}')
        if digest(f)!=expected: raise RuntimeError(f'Checksum mismatch: {name}; do not extract')
    config={'workspace':str(workspace),'project_root':str(project),'env_name':args.env_name,
        'resume_existing':args.resume_existing,'check_only':args.check_only,
        'install_system_libs':args.install_system_libs,'training_will_start':False,
        'cloud_instance_management':False,'input_packages_verified':True}
    if args.dry_run:
        print(json.dumps(config,indent=2));return
    if args.check_only and not (project/'act/policy.py').is_file(): raise RuntimeError('check-only requires an existing project')
    options=[os.environ.get('CONDA_EXE'),shutil.which('conda')]+[str(x/'bin/conda') for x in
        [Path.home()/'anaconda3',Path.home()/'miniconda3',Path.home()/'miniforge3',Path('/opt/conda')]]
    conda=next((x for x in options if x and Path(x).is_file()),None)
    if conda is None: raise RuntimeError('Conda not found; initialize the image Anaconda terminal and retry')
    listing=subprocess.run([conda,'env','list','--json'],capture_output=True,text=True,check=True)
    envs=json.loads(listing.stdout)['envs']
    existing=next((x for x in envs if Path(x).name==args.env_name),None)
    if existing and not (args.resume_existing or args.check_only):
        raise RuntimeError('Environment already exists; preserve it. If just created for ACT/Python3.10, add --resume-existing; otherwise select a new --env-name.')
    if not existing and args.check_only: raise RuntimeError('Environment does not exist')
    if existing and args.resume_existing:
        code="import sys,importlib.metadata as m; assert sys.version_info[:2]==(3,10),'Existing environment must be Python3.10'; d={x.metadata['Name'].lower():x.version for x in m.distributions()}; assert d.get('torch') in [None,'2.2.2+cu121'],'Existing torch differs; use a new environment'; assert d.get('torchvision') in [None,'0.17.2+cu121'],'Existing torchvision differs; use a new environment'"
        subprocess.run([conda,'run','--no-capture-output','-n',args.env_name,'python','-c',code],check=True)
    workspace.mkdir(parents=True,exist_ok=True)
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')
    run=workspace/'setup-logs'/stamp;run.mkdir(parents=True,exist_ok=False)
    status={'config':config,'stage':'starting','status':'running','run_directory':str(run)}
    environment=os.environ.copy()
    environment.update(TORCH_HOME=str(workspace/'torch-cache'),MPLBACKEND='Agg',PIP_DEFAULT_TIMEOUT='60',PIP_DISABLE_PIP_VERSION_CHECK='1')
    def execute(command,label,env=None,allow_failure=False):
        print('\n>>> '+shlex.join([str(x) for x in command]),flush=True)
        status['stage']=label
        with (run/(label+'.log')).open('x',encoding='utf-8') as log:
            proc=subprocess.Popen([str(x) for x in command],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                text=True,bufsize=1,env=env or environment)
            for line in proc.stdout: print(line,end='',flush=True);log.write(line)
            code=proc.wait()
        if code and not allow_failure: raise RuntimeError(f'{label} failed (exit {code}); inspect {run/(label+".log")}')
        return code
    prefix=[conda,'run','--no-capture-output','-n',args.env_name]
    try:
        if not args.check_only:
            for name in EXPECTED: unpack_preserving(incoming/name,workspace)
            if args.install_system_libs:
                apt=['apt-get'] if os.geteuid()==0 else ['sudo','-n','apt-get']
                execute(apt+['update'],'apt-index')
                execute(apt+['install','-y','libegl1','libgl1','libosmesa6','libglib2.0-0'],'apt-user-gl-libs')
            if not existing:
                execute([conda,'env','create','-n',args.env_name,'-f',here/'environment-v100.yml'],'conda-create')
            execute(prefix+['python','-m','pip','install','setuptools<81','wheel'],'build-tools')
            execute(prefix+['python','-m','pip','install','-r',here/'requirements-v100.txt'],'pip-pinned-packages')
            execute(prefix+['python','-m','pip','install','--no-deps','--no-build-isolation','-e',project/'act/detr'],'detr-editable')
            pth_code="import site; from pathlib import Path; p=Path(site.getsitepackages()[0])/'act_source.pth'; value="+repr(str(project/'act')+'\n')+"; assert not p.exists() or p.read_text()==value,'Existing ACT source registration differs'; p.write_text(value)"
            execute(prefix+['python','-c',pth_code],'source-path-registration')
        paths=project/'cloud_paths.sh'
        content='export ACT_PROJECT_ROOT='+shlex.quote(str(project))+'\nexport TORCH_HOME='+shlex.quote(str(workspace/'torch-cache'))+'\n'
        if not args.check_only:
            if paths.exists() and paths.read_text()!=content: raise RuntimeError('Existing cloud_paths.sh differs')
            if not paths.exists(): paths.write_text(content,encoding='utf-8')
            helper=project/'learning/cloud_v100_check.py'
            if helper.exists() and digest(helper)!=digest(here/'cloud_check.py'): raise RuntimeError('Existing cloud check script differs')
            if not helper.exists(): shutil.copyfile(here/'cloud_check.py',helper)
        helper=here/'cloud_check.py'
        execute(prefix+['python',helper,'--project-root',project,'--out',run/'environment','--mode','env'],'environment-check')
        selected=None
        for backend in ['egl','osmesa']:
            render_env=environment.copy();render_env.update(MUJOCO_GL=backend,PYOPENGL_PLATFORM=backend)
            code=execute(prefix+['python',helper,'--project-root',project,'--out',run/backend,'--mode','render'],
                backend+'-render',env=render_env,allow_failure=True)
            if code==0: selected=backend;break
        if selected is None:
            raise RuntimeError('Both EGL and OSMesa failed. Inspect logs; if user-space GL libs are missing, rerun with --resume-existing --install-system-libs. Do not reinstall GPU drivers blindly.')
        status.update(status='passed',stage='complete',render_backend=selected,
            next_command='source '+shlex.quote(str(project/'cloud_paths.sh')),
            training_started=False,instance_management_performed=False)
        print('\nENVIRONMENT PASS. No training started.\nSource paths: '+str(paths)+'\nLogs: '+str(run),flush=True)
    except Exception as error:
        status.update(status='failed',error=f'{type(error).__name__}: {error}')
        raise
    finally:
        (run/'status.json').write_text(json.dumps(status,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()
