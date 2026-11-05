#!/usr/bin/env python3
"""Test archive contracts with tiny synthetic metadata, fake copy operation, and in-memory streams only."""
import contextlib
import copy
import hashlib
import importlib.abc
import io
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname.split('.')[0] in {'torch','torchvision','policy','sim_env','mujoco','dm_control','h5py','cv2'}:
            raise AssertionError('Unexpected runtime import: '+fullname)
sys.meta_path.insert(0,Guard())
import day07_archive as archive

checks=[]
def check(name,value):
    if not value:raise AssertionError(name)
    checks.append(name)
def reject(name,function):
    try:function()
    except (ValueError,FileNotFoundError):checks.append(name)
    else:raise AssertionError('Expected rejection: '+name)
def resign(plan):
    plan['plan_sha256']=archive.canonical_hash({k:v for k,v in plan.items() if k!='plan_sha256'})
    return plan
payload=b'synthetic fixture from memory, never read from actual project assets\n'
sha=hashlib.sha256(payload).hexdigest()
out=io.BytesIO();count,value=archive.stream_copy(io.BytesIO(payload),out)
check('in_memory_stream_bytes_and_sha',count==len(payload) and value==sha and out.getvalue()==payload)

with tempfile.TemporaryDirectory(prefix='D7-ARCHIVE-FAKE-') as temp:
    base=Path(temp);source=base/'project';source.mkdir()
    path=source/'one.txt';path.write_bytes(payload)
    info=archive.quick_stat(path)
    plan={'schema_version':1,'purpose':archive.PURPOSE,'workspace_root':str(source),
        'archive_dir':str(base/'archive'),'entries':[{'source':str(path),'destination':'workspace/one.txt',
            'group':'fixture','bytes':len(payload),'mtime_ns':info['mtime_ns'],'sha256':sha}],
        'file_count':1,'total_bytes':len(payload),'space_reserve_bytes':0,'format':'uncompressed_directory'}
    resign(plan);archive.validate_plan(plan);check('valid_synthetic_plan',True)
    for name,mutate in [
        ('traversal',lambda p:p['entries'][0].update(destination='workspace/../../outside.txt')),
        ('absolute_member',lambda p:p['entries'][0].update(destination='/etc/passwd')),
        ('wrong_size_count',lambda p:p.update(total_bytes=999)),
        ('forged_outside_source',lambda p:p['entries'][0].update(source='/etc/passwd')),
        ('destination_inside_source',lambda p:p.update(archive_dir=str(source/'bad'))),
    ]:
        bad=copy.deepcopy(plan);mutate(bad);resign(bad)
        reject('reject_'+name,lambda bad=bad:archive.validate_plan(bad))
    bad=copy.deepcopy(plan);bad['entries'].append({**bad['entries'][0],'destination':'workspace/ONE.txt'})
    bad['file_count']=2;bad['total_bytes']*=2;resign(bad)
    reject('reject_windows_case_collision',lambda:archive.validate_plan(bad))
    bad=copy.deepcopy(plan);bad['total_bytes']+=1
    reject('reject_plan_tamper_without_resigning',lambda:archive.validate_plan(bad))
    def fake_copy(row,target):
        # This writes constant bytes held in memory; no source file is copied.
        destination=archive.member(target,row['destination']);destination.parent.mkdir(parents=True,exist_ok=True)
        destination.write_bytes(payload);return len(payload)
    with contextlib.redirect_stdout(io.StringIO()):result=archive.copy_archive(plan,copy_operation=fake_copy)
    check('whole_fake_copy_finalization',result['status']=='DAY7_ARCHIVE_COPY_COMPLETED' and result['archive_readback_verified'] is False)
    with contextlib.redirect_stdout(io.StringIO()):result=archive.verify_archive(base/'archive')
    check('whole_fixture_readback',result['status']=='DAY7_ARCHIVE_READBACK_PASSED' and result['files_fully_sha256_verified']==1)
    reject('reject_existing_target',lambda:archive.copy_archive(plan,copy_operation=fake_copy))
    original=(base/'archive/workspace/one.txt').read_bytes()
    (base/'archive/workspace/one.txt').write_bytes(b'x'*len(payload))
    reject('reject_same_size_corruption',lambda:archive.verify_archive(base/'archive'))
    (base/'archive/workspace/one.txt').write_bytes(original)
    extra=base/'archive/note.txt';extra.write_text('x')
    reject('reject_extra_archive_file',lambda:archive.verify_archive(base/'archive'));extra.unlink()
    payload_file=base/'archive/workspace/one.txt';payload_file.unlink()
    reject('reject_missing_archive_file',lambda:archive.verify_archive(base/'archive'));payload_file.write_bytes(original)
    payload_file.unlink();payload_file.symlink_to(path)
    reject('reject_symlink_payload',lambda:archive.verify_archive(base/'archive'));payload_file.unlink();payload_file.write_bytes(original)
    moved=base/'renamed-archive';(base/'archive').rename(moved)
    path.unlink()
    with contextlib.redirect_stdout(io.StringIO()): result=archive.verify_archive(moved)
    check('readback_independent_of_original_source',result['source_files_required_for_readback'] is False)
    path.write_bytes(payload)
    fail=copy.deepcopy(plan);fail['archive_dir']=str(base/'failed');fail['entries'][0]['mtime_ns']=path.stat().st_mtime_ns;resign(fail)
    def fake_failure(*args):raise ValueError('synthetic copy failure')
    with contextlib.redirect_stdout(io.StringIO()):reject('fake_copy_failure_propagates',lambda:archive.copy_archive(fail,copy_operation=fake_failure))
    check('failed_attempt_preserved_and_source_intact',(base/'failed/COPY_FAILED.json').exists() and not (base/'failed/COPY_COMPLETE.json').exists() and path.read_bytes()==payload)
    reject('failed_attempt_never_accepted',lambda:archive.verify_archive(base/'failed'))
    changed=copy.deepcopy(fail);changed['archive_dir']=str(base/'changed');resign(changed);path.write_bytes(b'changed')
    reject('source_change_rejected_before_target_creation',lambda:archive.copy_archive(changed,copy_operation=fake_copy))
    check('changed_source_leaves_target_absent',not (base/'changed').exists())
    for name,args in [
        ('copy_requires_explicit_run',['copy','--plan-file',str(base/'missing-plan.json')]),
        ('plan_rejects_run_flag',['plan','--archive-dir',str(base/'forbidden'),'--run']),
        ('verify_rejects_run_flag',['verify','--archive-dir',str(base/'forbidden'),'--run'])]:
        with patch.object(sys,'argv',['day07_archive.py',*args]),patch.object(archive,'copy_archive',side_effect=AssertionError('No real copying allowed')) as guarded:
            with contextlib.redirect_stderr(io.StringIO()),contextlib.redirect_stdout(io.StringIO()):code=archive.main()
            check(name,code==2 and guarded.call_count==0)
    (moved/'workspace/outputs').mkdir()
    with patch.object(sys,'argv',['day07_archive.py','verify','--project-root',str(moved/'workspace'),
        '--archive-dir',str(moved),'--report-file','outputs/ARCHIVE-D7-B-VERIFY-v1.json']),\
        patch.object(archive,'verify_archive',side_effect=AssertionError('Must reject before readback')) as guarded:
        with contextlib.redirect_stderr(io.StringIO()):code=archive.main()
        check('reject_report_inside_sealed_archive',code==2 and guarded.call_count==0)
check('no_ml_runtime_import',not {'torch','policy','sim_env','mujoco','dm_control'} & set(sys.modules))
print(json.dumps({'status':'DAY7_ARCHIVE_NO_COPY_CHECKS_PASSED','checks_passed':len(checks),'checks':checks,
    'scope':'Tiny synthetic temporary metadata, injected fake-copy finalization, in-memory stream; no real copy_one call',
    'real_archive_copy_started':False,'real_source_assets_read_or_copied':False,'compression_started':False,
    'new_training_started':False,'new_rollouts_executed':0,'new_timing_measured':False},indent=2))
