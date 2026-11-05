"""Read-only publication integrity checks; never import project code or load models."""
from pathlib import Path, PurePosixPath
import ast, hashlib, json, re, sys
from urllib.parse import unquote, urlsplit

def check(root):
    root=root.resolve()
    def safe(rel):
        p=PurePosixPath(rel)
        if p.is_absolute() or '..' in p.parts or '\\' in rel or ':' in rel:
            raise ValueError('Unsafe manifest path: '+rel)
        target=root.joinpath(*p.parts)
        if target.is_symlink() or not target.is_file() or not target.resolve().is_relative_to(root):
            raise ValueError('Missing, symlink or escaped file: '+rel)
        return target
    manifest=json.loads(safe('RELEASE_MANIFEST.json').read_text(encoding='utf-8'))
    paths=[x['path'] for x in manifest['files']]
    if len(paths)!=len(set(paths)):raise ValueError('Duplicate manifest entry')
    for item in manifest['files']:
        p=safe(item['path'])
        if p.stat().st_size!=item['bytes'] or hashlib.sha256(p.read_bytes()).hexdigest()!=item['sha256']:
            raise ValueError('Payload mismatch: '+item['path'])
    actual=set()
    for p in root.rglob('*'):
        parts=p.relative_to(root).parts
        if '.git' in parts or '__pycache__' in parts:continue
        if p.is_symlink():raise ValueError('Symlink: '+str(p))
        if p.is_file():actual.add(p.relative_to(root).as_posix())
    if actual!=set(paths)|{'RELEASE_MANIFEST.json','SHA256SUMS'}:
        raise ValueError('Unregistered or missing files: '+str(actual.symmetric_difference(set(paths)|{'RELEASE_MANIFEST.json','SHA256SUMS'})))
    sums={}
    for line in safe('SHA256SUMS').read_text(encoding='utf-8').splitlines():
        sha,rel=line.split('  ',1)
        if rel in sums:raise ValueError('Duplicate SHA256SUMS path')
        sums[rel]=sha
        if hashlib.sha256(safe(rel).read_bytes()).hexdigest()!=sha:raise ValueError('SHA256SUMS mismatch: '+rel)
    if set(sums)!=actual-{'SHA256SUMS'}:raise ValueError('Incomplete SHA256SUMS')
    config=json.loads(safe('configs/training/config_resolved.original.json').read_text(encoding='utf-8'))
    frozen=config['source']['source_hashes']
    if len(frozen)!=48:raise ValueError('Expected 48 frozen upstream files')
    for rel,sha in frozen.items():
        if hashlib.sha256(safe('act/'+rel).read_bytes()).hexdigest()!=sha:raise ValueError('Frozen upstream mismatch '+rel)
    provenance=json.loads(safe('evidence/provenance.json').read_text(encoding='utf-8'))
    for row in provenance['copy_records']:
        if hashlib.sha256(safe(row['path']).read_bytes()).hexdigest()!=row['sha256']:raise ValueError('Source copy mismatch '+row['path'])
    python_files=0
    forbidden_suffix={'.h5','.hdf5','.ckpt','.pt','.pth','.pkl','.npz','.log'}
    for rel in actual:
        p=safe(rel)
        if p.suffix in forbidden_suffix or p.stat().st_size>=100*1024*1024:raise ValueError('Unwanted large/private asset '+rel)
        if any(k in rel.lower() for k in ['resume','简历','jd汇编','id_rsa','credentials','.env']):raise ValueError('Private filename '+rel)
        if p.suffix=='.py':ast.parse(p.read_text(encoding='utf-8'),filename=rel);python_files+=1
    # Only authored documentation has a local-link contract; upstream references are unchanged.
    documents=[root/'README.md',root/'THIRD_PARTY_NOTICES.md',root/'act/DIRECTORY_GUIDE.md']+list((root/'docs').glob('*.md'))
    documents+= [root/name/'README.md' for name in ['learning','configs','evidence','assets','artifacts','scripts','archive']]
    links=0
    for doc in documents:
        for href in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)',doc.read_text(encoding='utf-8')):
            parsed=urlsplit(href)
            if parsed.scheme or href.startswith('#'):continue
            target=(doc.parent/unquote(parsed.path)).resolve()
            if not target.is_relative_to(root) or not target.exists():raise ValueError('Broken/escaped link '+str(doc)+' -> '+href)
            links+=1
    summary=json.loads(safe('evidence/summary.json').read_text(encoding='utf-8'))
    if summary['counter_audit']['verified_sum']!=303:raise ValueError('Wrong policy rollout counter')
    return {'status':'RELEASE_CHECK_PASSED','payload_files_sha256_checked':len(paths),
            'source_files_unchanged':48,'python_files_syntax_checked_not_executed':python_files,
            'internal_document_links_checked':links,'large_assets_bundled':False,
            'new_training_started':False,'new_rollouts_executed':0,'new_timing_measured':False}

if __name__=='__main__':
    try:print(json.dumps(check(Path(__file__).resolve().parents[1]),ensure_ascii=False,indent=2))
    except Exception as error:
        print('RELEASE_CHECK_FAILED: '+str(error),file=sys.stderr);sys.exit(1)
