#!/usr/bin/env python3
"""Plan, explicitly copy, then read back a complete indexed experiment archive. Standard library only."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import sys
sys.dont_write_bytecode=True

GIB=1024**3
PURPOSE='act_complete_experiment_archive_v1'

def require(value,message):
    if not value: raise ValueError(message)
def read_json(path):
    with Path(path).open() as stream: return json.load(stream)
def new_json(path,value):
    with Path(path).open('x') as stream: json.dump(value,stream,ensure_ascii=False,indent=2);stream.write('\n')
def digest(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):value.update(block)
    return value.hexdigest()
def canonical_hash(value): return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def plain_path(path):
    path=Path(path).expanduser().absolute()
    for ancestor in [path,*path.parents]:require(not ancestor.is_symlink(),'Symlink path forbidden: '+str(ancestor))
    return path.resolve(strict=False)
def member(root,name):
    require(isinstance(name,str) and bool(name),'Empty archive member')
    relative=PurePosixPath(name)
    require(not relative.is_absolute() and '..' not in relative.parts and '\\' not in name and '\n' not in name and '\r' not in name,'Unsafe archive member')
    require(relative.parts[0] in ['workspace','cache'],'Unexpected archive member prefix')
    path=plain_path(root.joinpath(*relative.parts))
    require(path.is_relative_to(root),'Archive member escapes destination')
    return path
def nearest_existing(path):
    path=Path(path)
    while not path.exists():path=path.parent
    return path
def quick_stat(path):
    path=plain_path(path); info=path.stat()
    require(stat.S_ISREG(info.st_mode),'Source must be a regular file')
    return {'bytes':info.st_size,'mtime_ns':info.st_mtime_ns}
def validate_entries(entries):
    require(isinstance(entries,list) and len(entries)>0,'Empty archive plan')
    names=set()
    for row in entries:
        name=row['destination'];member(Path('/archive-validation-only'),name)
        require(name.casefold() not in names,'Duplicate/case-conflicting archive member');names.add(name.casefold())
        require(type(row['bytes']) is int and row['bytes']>=0,'Invalid file size')
        require(isinstance(row['sha256'],str) and len(row['sha256'])==64 and all(v in '0123456789abcdef' for v in row['sha256']),'Invalid SHA256')
        require(Path(row['source']).is_absolute(),'Expected absolute source path')
def validate_plan(plan):
    require(plan.get('schema_version')==1 and plan.get('purpose')==PURPOSE,'Wrong archive plan')
    validate_entries(plan['entries'])
    require(plan['file_count']==len(plan['entries']) and plan['total_bytes']==sum(r['bytes'] for r in plan['entries']),'Plan counts differ')
    body={k:v for k,v in plan.items() if k!='plan_sha256'}
    require(canonical_hash(body)==plan['plan_sha256'],'Plan SHA mismatch')
    root=plain_path(plan['workspace_root']);target=plain_path(plan['archive_dir'])
    require(not target.is_relative_to(root) and not root.is_relative_to(target),'Archive must be separate from source project')
    for row in plan['entries']:
        source=plain_path(row['source'])
        require(not source.is_relative_to(target),'Destination contains source')
        member(target,row['destination'])
        relative=PurePosixPath(row['destination'])
        if relative.parts[0]=='workspace':
            require(source==root.joinpath(*relative.parts[1:]) and source.is_relative_to(root),'Source/workspace mapping mismatch')
        else:
            expected_cache=root.parent/'.cache/torch/hub/checkpoints/resnet18-f37072fd.pth'
            require(source==plain_path(expected_cache) and relative.as_posix()=='cache/torch/hub/checkpoints/resnet18-f37072fd.pth','Unapproved external cache mapping')
    return root,target
def prepare_plan(root,archive_dir):
    root=plain_path(root);require(root.is_dir(),'Project root missing')
    target=plain_path(archive_dir)
    require(not os.path.lexists(target),'Archive target already exists; no overwrite/resume')
    require(not target.is_relative_to(root) and not root.is_relative_to(target),'Use destination outside project')
    delivery=root/'deliverables/ACT-transfer-cube-v1'
    spec=importlib.util.spec_from_file_location('day7_delivery_checker',delivery/'check_delivery.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.inspect(delivery)  # Only30MiB snapshot SHA/AST checks, never HDF5 content or ML runtime.
    index=read_json(delivery/'external-artifacts.json')
    records={};omitted=[]
    def add(source,name,group,expected=None):
        source=plain_path(source);member(Path('/archive-validation-only'),name)
        if name in records:
            require(records[name]['source']==str(source),'Archive destination collision');return
        info=quick_stat(source)
        records[name]={'source':str(source),'destination':name,'group':group,
            'bytes':info['bytes'],'mtime_ns':info['mtime_ns'],'sha256':expected or digest(source)}
    for item in index['files']:
        if item.get('absolute_cache_path'):
            source=plain_path(item['absolute_cache_path']);name='cache/torch/hub/checkpoints/'+source.name
            require(source==plain_path(root.parent/'.cache/torch/hub/checkpoints/resnet18-f37072fd.pth'),'Unapproved external source')
        else:
            relative=PurePosixPath(item['relative_path']);require(not relative.is_absolute() and '..' not in relative.parts,'Unsafe external index path')
            source=plain_path(root.joinpath(*relative.parts));require(source.is_relative_to(root),'External source escapes project')
            name='workspace/'+relative.as_posix()
        if not source.is_file():
            require(not item['required'],'Missing required source: '+str(source));omitted.append(str(source));continue
        require(source.stat().st_size==item['bytes'],'Source size differs from accepted index: '+str(source))
        add(source,name,item['group'],item['sha256'])
    for folder in [delivery,root/'docs',root/'learning']:
        for source in sorted(folder.rglob('*')):
            if '__pycache__' in source.parts or '.git' in source.parts:continue
            require(not source.is_symlink(),'Symlink in selected metadata')
            if source.is_file():
                require(source.suffix.lower() not in ['.pem','.key','.env'],'Unapproved credential-like file in metadata selection')
                add(source,'workspace/'+source.relative_to(root).as_posix(),'delivery_docs_and_tools')
    for source in [root/'README.md',root/'requirements-act.txt']:
        add(source,'workspace/'+source.name,'project_entry_metadata')
    entries=sorted(records.values(),key=lambda r:r['destination'])
    validate_entries(entries)
    total=sum(r['bytes'] for r in entries); reserve=max(2*GIB,(total+9)//10)
    plan={'schema_version':1,'purpose':PURPOSE,'workspace_root':str(root),'archive_dir':str(target),
        'entries':entries,'file_count':len(entries),'total_bytes':total,'space_reserve_bytes':reserve,
        'external_index_file_count':len(index['files']),
        'omitted_missing_optional_sources':omitted,'delivery_manifest_sha256':digest(delivery/'manifest.json'),
        'archive_tool_sha256':digest(Path(__file__)),'format':'uncompressed_directory',
        'source_policy':'read-only originals; no delete/move; every copied source SHA must match plan',
        'large_source_hashing_during_plan':False,
        'scope':'All indexed experiment assets, lightweight delivery, current docs/learning/README/requirements; excludes unrelated exercises, .git, whole Conda, auxiliary truncated copies and docs-backup history'}
    plan['plan_sha256']=canonical_hash(plan);validate_plan(plan)
    return plan
def plan_summary(plan,written=False,plan_file=None):
    _,target=validate_plan(plan);free=shutil.disk_usage(nearest_existing(target.parent)).free
    require(free>=plan['total_bytes']+plan['space_reserve_bytes'],'Insufficient destination space including reserve')
    return {'status':'DAY7_ARCHIVE_PLAN_PASSED','archive_dir':str(target),'file_count':plan['file_count'],
        'total_bytes':plan['total_bytes'],'total_gib':plan['total_bytes']/GIB,
        'destination_free_gib':free/GIB,'minimum_free_gib':(plan['total_bytes']+plan['space_reserve_bytes'])/GIB,
        'format':plan['format'],'plan_sha256':plan['plan_sha256'],'plan_file_written':written,
        'plan_file':str(plan_file) if written else None,'archive_directory_created':False,
        'large_source_hashing_started':False,'copies_started':False,'compression_started':False,
        'new_training_started':False,'new_rollouts_executed':0,'new_timing_measured':False}
def stream_copy(source_stream,destination_stream):
    value=hashlib.sha256();total=0
    for block in iter(lambda:source_stream.read(8*1024*1024),b''):
        destination_stream.write(block);value.update(block);total+=len(block)
    return total,value.hexdigest()
def copy_one(row,target):
    source=plain_path(row['source']);before=quick_stat(source)
    require(before=={'bytes':row['bytes'],'mtime_ns':row['mtime_ns']},'Source changed since plan: '+str(source))
    destination=member(target,row['destination']);destination.parent.mkdir(parents=True,exist_ok=True)
    with source.open('rb') as original,destination.open('xb') as output:
        actual_bytes,actual_sha=stream_copy(original,output);output.flush();os.fsync(output.fileno())
    require(quick_stat(source)==before,'Source changed while copying: '+str(source))
    require(actual_bytes==row['bytes'] and actual_sha==row['sha256'],'Source content SHA mismatch: '+str(source))
    return actual_bytes
def copy_archive(plan,copy_operation=copy_one):
    root,target=validate_plan(plan)
    require(not os.path.lexists(target),'Archive exists; preserve failed/completed attempt, no overwrite/resume')
    for row in plan['entries']:
        require(quick_stat(row['source'])=={'bytes':row['bytes'],'mtime_ns':row['mtime_ns']},'Source changed since plan: '+row['source'])
    free=shutil.disk_usage(nearest_existing(target.parent)).free
    require(free>=plan['total_bytes']+plan['space_reserve_bytes'],'Not enough current free space')
    target.parent.mkdir(parents=True,exist_ok=True);target.mkdir(exist_ok=False)
    new_json(target/'ARCHIVE_MANIFEST.json',plan)
    copied=0
    print('DAY7_ARCHIVE_COPY_REQUESTED: originals read-only; no compression',flush=True)
    try:
        for i,row in enumerate(plan['entries'],1):
            copied+=copy_operation(row,target)
            if row['bytes']>=100*1024*1024 or i%100==0 or i==len(plan['entries']):
                print(f'COPIED {i}/{len(plan["entries"])} files; {copied/GIB:.3f}/{plan["total_bytes"]/GIB:.3f} GiB',flush=True)
        require(copied==plan['total_bytes'],'Copied byte count mismatch')
        completed={'status':'DAY7_ARCHIVE_COPY_COMPLETED','plan_sha256':plan['plan_sha256'],
            'files_copied':len(plan['entries']),'bytes_copied':copied,'source_sha256_verified_during_copy':len(plan['entries']),
            'source_files_deleted':0,'source_files_moved':0,'compression_used':False,'archive_readback_verified':False,
            'new_training_started':False,'new_rollouts_executed':0,'new_timing_measured':False}
        new_json(target/'COPY_COMPLETE.json',completed)
        sums={r['destination']:r['sha256'] for r in plan['entries']}
        sums.update({name:digest(target/name) for name in ['ARCHIVE_MANIFEST.json','COPY_COMPLETE.json']})
        with (target/'SHA256SUMS').open('x') as stream:
            stream.write(''.join(value+'  '+name+'\n' for name,value in sorted(sums.items())));stream.flush();os.fsync(stream.fileno())
        print('DAY7_ARCHIVE_COPY_COMPLETED: now run separate readback verification',flush=True)
        return completed
    except BaseException as exc:
        if not (target/'COPY_FAILED.json').exists():
            try:
                new_json(target/'COPY_FAILED.json',{'status':'failed_or_interrupted','error':f'{type(exc).__name__}: {exc}',
                    'fully_completed_bytes_before_failure':copied,'originals_deleted':False})
            except OSError as reporting_error:
                print('Could not save failure metadata: '+str(reporting_error),file=sys.stderr)
        raise
def verify_archive(directory):
    target=plain_path(directory);require(target.is_dir(),'Archive directory missing')
    require(not (target/'COPY_FAILED.json').exists(),'Failed attempt preserved; do not accept as complete')
    plan=read_json(target/'ARCHIVE_MANIFEST.json');validate_plan(plan)
    completed=read_json(target/'COPY_COMPLETE.json')
    require(completed['status']=='DAY7_ARCHIVE_COPY_COMPLETED' and completed['plan_sha256']==plan['plan_sha256'],'Wrong completion record')
    require(completed['files_copied']==plan['file_count'] and completed['bytes_copied']==plan['total_bytes'] and completed['source_sha256_verified_during_copy']==plan['file_count'],'Completion count mismatch')
    expected_names={r['destination'] for r in plan['entries']}|{'ARCHIVE_MANIFEST.json','COPY_COMPLETE.json','SHA256SUMS'}
    actual=set()
    for path in target.rglob('*'):
        require(not path.is_symlink(),'Symlink found in archive')
        if path.is_file():actual.add(path.relative_to(target).as_posix())
    require(actual==expected_names,'Missing/unregistered archive file')
    sums={}
    for line in (target/'SHA256SUMS').read_text().splitlines():
        value,name=line.split('  ',1);require(name not in sums,'Duplicate checksum line');sums[name]=value
    expected={r['destination']:r['sha256'] for r in plan['entries']}
    expected.update({name:digest(target/name) for name in ['ARCHIVE_MANIFEST.json','COPY_COMPLETE.json']})
    require(sums==expected,'Checksum list differs from frozen plan/metadata')
    total=0
    for i,row in enumerate(plan['entries'],1):
        path=member(target,row['destination'])
        require(path.is_file() and path.stat().st_size==row['bytes'] and digest(path)==row['sha256'],'Readback SHA/size mismatch: '+row['destination'])
        total+=row['bytes']
        if row['bytes']>=100*1024*1024 or i%100==0 or i==len(plan['entries']):
            print(f'VERIFIED {i}/{len(plan["entries"])} files; {total/GIB:.3f}/{plan["total_bytes"]/GIB:.3f} GiB',flush=True)
    return {'status':'DAY7_ARCHIVE_READBACK_PASSED','archive_dir':str(target),'plan_sha256':plan['plan_sha256'],
        'files_fully_sha256_verified':len(plan['entries']),'bytes_verified':total,
        'primary_demonstration_files_verified':sum(r['group']=='primary50_demonstrations' for r in plan['entries']),
        'checkpoint_files_verified':sum(r['destination'].endswith('.ckpt') for r in plan['entries']),
        'optimizer_state_files_verified':sum(r['destination'].endswith('/optimizer_state.pt') for r in plan['entries']),
        'external_index_file_count':plan.get('external_index_file_count'),
        'all_large_file_contents_verified':True,'source_files_required_for_readback':False,
        'archive_manifest_sha256':digest(target/'ARCHIVE_MANIFEST.json'),
        'copy_complete_sha256':digest(target/'COPY_COMPLETE.json'),
        'verification_tool_sha256':digest(Path(__file__)),
        'restored_environment_or_model_runtime_verified':False,'compression_used':False,
        'new_training_started':False,'new_rollouts_executed':0,'new_timing_measured':False}
def report_path(root,value,prefix):
    path=plain_path(root/value if not value.is_absolute() else value)
    require(path.parent==(root/'outputs').resolve() and path.name.startswith(prefix),'Report/plan must be a new prefixed file in project outputs')
    require(not os.path.lexists(path),'Plan/report already exists; no overwrite')
    return path
def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['plan','copy','verify'])
    p.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--archive-dir',type=Path)
    p.add_argument('--plan-file',type=Path,default=Path('outputs/ARCHIVE-D7-B-PLAN-v1.json'))
    p.add_argument('--write-plan',action='store_true')
    p.add_argument('--run',action='store_true')
    p.add_argument('--report-file',type=Path)
    return p
def main():
    args=parser().parse_args()
    try:
        root=plain_path(args.project_root)
        if args.mode=='plan':
            require(args.archive_dir is not None and not args.run and args.report_file is None,'plan requires --archive-dir, no --run/--report-file')
            plan=prepare_plan(root,args.archive_dir);report=plan_summary(plan)
            if args.write_plan:
                path=report_path(root,args.plan_file,'ARCHIVE-D7-B-PLAN-');new_json(path,plan)
                report=plan_summary(plan,True,path)
            print(json.dumps(report,ensure_ascii=False,indent=2));return 0
        if args.mode=='copy':
            require(args.run and not args.write_plan and args.archive_dir is None and args.report_file is None,'copy requires explicit --run and only --plan-file')
            path=args.plan_file if args.plan_file.is_absolute() else root/args.plan_file
            plan=read_json(path);validate_plan(plan)
            require(plan['workspace_root']==str(root),'Wrong source project root')
            require(digest(Path(__file__))==plan['archive_tool_sha256'],'Archive tool changed since plan')
            result=copy_archive(plan);print(json.dumps(result,indent=2));return 0
        require(args.archive_dir is not None and not args.run and not args.write_plan,'verify requires --archive-dir, no --run/--write-plan')
        output=report_path(root,args.report_file,'ARCHIVE-D7-B-VERIFY-') if args.report_file else None
        if output:require(not output.is_relative_to(plain_path(args.archive_dir)),'Verification report must be outside the sealed archive')
        result=verify_archive(args.archive_dir)
        if output:new_json(output,result);result['report_file']=str(output)
        print(json.dumps(result,ensure_ascii=False,indent=2));return 0
    except Exception as exc:
        print(f'ERROR: {type(exc).__name__}: {exc}',file=sys.stderr);return 2
if __name__=='__main__':raise SystemExit(main())
