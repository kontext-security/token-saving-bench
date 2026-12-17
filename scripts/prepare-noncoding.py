"""Generate the non-coding candidate tasks from pinned sources with Harbor's own adapters.

Usage: prepare-noncoding.py --work DIR --data-root DIR [--record]

Needs Python 3.11+ with pandas and pyarrow (the AA-LCR adapter and DABstep's answer extraction import pandas),
git and network access. Everything is pinned in suites/candidates/noncoding-v1.json:

- Harbor (harbor-framework/harbor) at one commit, for adapters/aa-lcr, adapters/dabstep and
  adapters/spreadsheetbench-verified;
- AA-LCR and DABstep (Hugging Face) at dataset commits, and DABstep's scored submissions at the commit of its
  refs/convert/parquet branch, which Harbor's adapter reads to recover the answers the default split hides;
- SpreadsheetBench (GitHub) at one commit, whose verified_400 tarball the adapter converts.

Every downloaded file is checked against its SHA-256. The adapters generate all tasks in --work; the candidates are
copied to <data-root>/<source>/<upstream_id>. The only change to generated files: DABstep's Dockerfile downloads its
context files from the dataset's `main` branch, which moves, so the URLs name the pinned commit instead (the files
are identical at that commit). Each candidate's file tree is then hashed and compared with the manifest's
`task_sha256`; --record writes those hashes instead (once, when the candidate list is drafted).
Raw data stays outside Git.
"""

import argparse
import hashlib
import json
import logging
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'suites/candidates/noncoding-v1.json'
HF = 'https://huggingface.co/datasets/%s/resolve/%s/%s'


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def tree_sha256(directory):
    """SHA-256 over every file's relative path and content hash, in path order."""
    lines = ['%s %s' % (p.relative_to(directory).as_posix(), sha256(p))
             for p in sorted(Path(directory).rglob('*')) if p.is_file()]
    return hashlib.sha256('\n'.join(lines).encode()).hexdigest()


def fetch(url, path, expected):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + '.partial')
        with urllib.request.urlopen(url, timeout=900) as response, partial.open('wb') as target:
            shutil.copyfileobj(response, target)
        partial.replace(path)
    actual = sha256(path)
    if actual != expected:
        raise RuntimeError('Checksum mismatch for %s: %s' % (path, actual))
    return path


def checkout(url, revision, directory):
    directory = Path(directory)
    if not (directory / '.git').exists():
        directory.mkdir(parents=True, exist_ok=True)
        subprocess.run(['git', 'init', '-q', str(directory)], check=True)
        subprocess.run(['git', '-C', str(directory), 'fetch', '-q', '--depth', '1', url, revision], check=True)
        subprocess.run(['git', '-C', str(directory), 'checkout', '-q', 'FETCH_HEAD'], check=True)
    head = subprocess.run(['git', '-C', str(directory), 'rev-parse', 'HEAD'], check=True,
                          stdout=subprocess.PIPE).stdout.decode().strip()
    if head != revision:
        raise RuntimeError('%s is at %s, not the pinned %s' % (directory, head, revision))
    return directory


def generate_aa_lcr(harbor, source, work):
    cache = work / 'downloads/aa-lcr'
    for name, digest in source['files'].items():
        fetch(HF % (source['dataset'], source['revision'], name), cache / name, digest)
    sys.path.insert(0, str(harbor / 'adapters/aa-lcr'))
    try:
        from adapter import AALCRAdapter
        out = work / 'generated/aa-lcr'
        if not out.exists():
            AALCRAdapter(task_dir=out, cache_dir=cache).generate_all_tasks()
    finally:
        sys.path.remove(str(harbor / 'adapters/aa-lcr'))
        sys.modules.pop('adapter', None)
    return out


def generate_dabstep(harbor, source, work):
    downloads = work / 'downloads/dabstep'
    for name, digest in source['files'].items():
        fetch(HF % (source['dataset'], source['revision'], name), downloads / name, digest)
    for name, digest in source['answer_files'].items():
        fetch(HF % (source['dataset'], source['answers_revision'], name), downloads / name, digest)
    out = work / 'generated/dabstep'
    if out.exists():
        return out
    import pandas as pd
    sys.path.insert(0, str(harbor / 'adapters/dabstep'))
    real = pd.read_parquet
    prefix = 'https://huggingface.co/datasets/adyen/DABstep/resolve/refs%2Fconvert%2Fparquet/'

    def pinned(url, *args, **kwargs):
        # Harbor reads the moving parquet branch; serve the same files at its pinned commit.
        if not str(url).startswith(prefix):
            raise RuntimeError('Unexpected parquet URL: ' + str(url))
        return real(downloads / str(url)[len(prefix):], *args, **kwargs)

    pd.read_parquet = pinned
    try:
        import run_adapter
        from adapter import DABstepAdapter
        records = [json.loads(line) for line in (downloads / 'data/tasks/all.jsonl').read_text().splitlines()
                   if line.strip()]
        answers = run_adapter.extract_answers_from_task_scores()
        DABstepAdapter(task_dir=out, tasks_data=records, answers=answers).generate_all_tasks()
    finally:
        pd.read_parquet = real
        sys.path.remove(str(harbor / 'adapters/dabstep'))
        for name in ('adapter', 'run_adapter'):
            sys.modules.pop(name, None)
    return out


def generate_spreadsheetbench(harbor, source, work):
    bench = checkout('https://github.com/' + source['repository'] + '.git', source['revision'],
                     work / 'downloads/SpreadsheetBench')
    for name, digest in source['files'].items():
        if sha256(bench / name) != digest:
            raise RuntimeError('Checksum mismatch for ' + name)
    dataset = bench / 'data/spreadsheetbench_verified_400'
    if not (dataset / 'dataset.json').exists():
        # Extract once with the safe 'data' filter, so the adapter never unpacks the tarball itself.
        with tarfile.open(bench / 'data/spreadsheetbench_verified_400.tar.gz') as tar:
            tar.extractall(bench / 'data', filter='data')
    out = work / 'generated/spreadsheetbench-verified'
    if out.exists():
        return out
    sys.path.insert(0, str(harbor / 'adapters/spreadsheetbench-verified/src'))
    try:
        from spreadsheetbench_verified.adapter import SpreadsheetBenchVerifiedAdapter
        SpreadsheetBenchVerifiedAdapter(output_dir=out, benchmark_dir=bench, overwrite=True).run()
    finally:
        sys.path.remove(str(harbor / 'adapters/spreadsheetbench-verified/src'))
    return out


def pin_dabstep(task_dir, revision):
    dockerfile = task_dir / 'environment/Dockerfile'
    text = dockerfile.read_text()
    moving = 'https://huggingface.co/datasets/adyen/DABstep/resolve/main/'
    if text.count(moving) != 7:
        raise RuntimeError('Unexpected DABstep Dockerfile; review the pin')
    dockerfile.write_text(text.replace(moving, 'https://huggingface.co/datasets/adyen/DABstep/resolve/%s/' % revision))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--work', required=True, type=Path, help='downloads and all generated tasks')
    parser.add_argument('--data-root', required=True, type=Path, help='receives <source>/<upstream_id> per candidate')
    parser.add_argument('--manifest', type=Path, default=MANIFEST)
    parser.add_argument('--record', action='store_true', help='write task_sha256 values instead of checking them')
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    manifest = json.loads(args.manifest.read_text())
    work = args.work.resolve()
    harbor = checkout(manifest['harbor']['url'] + '.git', manifest['harbor']['revision'], work / 'harbor')
    generators = {'aa-lcr': generate_aa_lcr, 'dabstep': generate_dabstep,
                  'spreadsheetbench-verified': generate_spreadsheetbench}
    generated = {name: generators[name](harbor, manifest['sources'][name], work) for name in generators}
    report = []
    for candidate in manifest['candidates']:
        source = candidate['source']
        target = args.data_root / source / candidate['upstream_id']
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(generated[source] / candidate['upstream_id'], target)
        if source == 'dabstep':
            pin_dabstep(target, manifest['sources']['dabstep']['revision'])
        digest = tree_sha256(target)
        if args.record:
            candidate['task_sha256'] = digest
        elif candidate.get('task_sha256') != digest:
            raise RuntimeError('%s differs from the reviewed task (%s)' % (candidate['id'], digest))
        report.append({'id': candidate['id'], 'task_sha256': digest})
    if args.record:
        args.manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
    provenance = {'manifest_sha256': sha256(args.manifest), 'harbor': manifest['harbor'],
                  'sources': {k: {f: v[f] for f in ('revision', 'answers_revision') if f in v}
                              for k, v in manifest['sources'].items()},
                  'tasks': report}
    (args.data_root / 'noncoding-provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(json.dumps({'tasks': len(report), 'recorded': args.record}))


if __name__ == '__main__':
    main()
