"""Fetch exact public snapshots outside Git; retain full source artifacts."""

import hashlib
import json
from pathlib import Path
import tarfile
import urllib.request

from .artifacts import save


def download(url, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temp = path.with_suffix('.partial')
        with urllib.request.urlopen(url, timeout=180) as response, temp.open('wb') as target:
            import shutil
            shutil.copyfileobj(response,target)
        temp.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(root, data_root):
    root, data_root = Path(root), Path(data_root)
    selection = json.loads((root/'suites/selection.json').read_text())
    for source, repo in [('terminal-bench','harbor-framework/terminal-bench-2'),('swe-atlas','scaleapi/SWE-Atlas'),('swe-harness','SWE-bench/SWE-bench')]:
        revision = (selection['harness_revision'] if source=='swe-harness' else selection['sources'][source]['revision'])
        archive = data_root/(source+'.tar.gz')
        digest = download('https://codeload.github.com/'+repo+'/tar.gz/'+revision, archive)
        dest = data_root/source
        if not dest.exists():
            dest.mkdir(parents=True)
            with tarfile.open(archive) as tar:
                for member in tar.getmembers():
                    parts = Path(member.name).parts[1:]
                    if not parts:
                        continue
                    if '..' in parts or member.issym() or member.islnk():
                        continue
                    member.name = str(Path(*parts))
                    tar.extract(member,dest,filter='data')
        save(data_root/(source+'-provenance.json'),{"revision": revision,"archive_sha256":digest})
    revision = selection['sources']['swe-bench']['revision']
    parquet = data_root/'verified.parquet'
    actual = download('https://huggingface.co/datasets/SWE-bench/SWE-bench_Verified/resolve/'+revision+'/data/test-00000-of-00001.parquet',parquet)
    if actual != '030cfd7f2a704c4c0226e7f104c725a3b41230b1d3517f9c915ad7ea5be3fa25':
        raise RuntimeError('SWE-bench snapshot checksum mismatch')
    import pyarrow.parquet as pq
    ids = {t['upstream_id'] for t in selection['tasks'] if t['source']=='swe-bench'}
    rows = {r['instance_id']:r for r in pq.read_table(parquet).to_pylist() if r['instance_id'] in ids}
    if set(rows) != ids:
        raise RuntimeError('Missing selected SWE-bench instances')
    save(data_root/'swe-rows.json',rows)
    for name in ['swe-bench','terminal-bench','swe-atlas']:
        candidates = json.loads((root/'suites/candidates'/ (name+'-v1.json')).read_text())['candidates']
        for candidate in candidates:
            if candidate['upstream_id'] not in {t['upstream_id'] for t in selection['tasks']}:
                continue
            if name=='swe-bench':
                value = rows[candidate['upstream_id']]['problem_statement'].encode()
                if hashlib.sha256(value).hexdigest()!=candidate['upstream_snapshot']['problem_statement_sha256']:
                    raise RuntimeError('Problem statement checksum mismatch')
            else:
                prefix = data_root/name
                if name=='swe-atlas': prefix = prefix/'data/rf'
                for relative, digest in candidate['source_file_sha256'].items():
                    file = prefix/candidate['upstream_id']/relative
                    if hashlib.sha256(file.read_bytes()).hexdigest()!=digest:
                        raise RuntimeError('Source checksum mismatch: '+str(file))
