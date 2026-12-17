"""Check actual offline method proofs before admitting a paid treatment arm."""

import hashlib
import json
from pathlib import Path
import re


def verify_artifact_inventory(path, expected_sha256):
    """Verify retained payload bytes, not just a syntactically valid digest."""
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError('Offline artifact inventory is missing or a symlink')
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError('Offline artifact inventory changed')
    records = json.loads(payload).get('files')
    if not isinstance(records, list) or not records:
        raise ValueError('Offline artifact inventory contains no retained payloads')
    seen, total = set(), 0
    root = path.parent.resolve()
    for row in records:
        if not isinstance(row, dict):
            raise ValueError('Invalid offline artifact inventory record')
        name = row.get('path')
        if not isinstance(name, str) or not name or name in seen:
            raise ValueError('Invalid or duplicate offline artifact path')
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Offline artifact escapes its retained inventory root')
        target = root / relative
        if (not target.is_file() or any(part.is_symlink() for part in
                [target] + list(target.parents)[:len(relative.parts) - 1])
                or root not in target.resolve().parents):
            raise ValueError('Offline artifact is missing, a symlink or outside its root')
        size, digest = row.get('bytes'), row.get('sha256')
        if (type(size) is not int or size < 0 or target.stat().st_size != size
                or not isinstance(digest, str) or not re.fullmatch('[0-9a-f]{64}', digest)):
            raise ValueError('Offline artifact size or digest is invalid')
        actual = hashlib.sha256()
        with target.open('rb') as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b''):
                actual.update(chunk)
        if actual.hexdigest() != digest:
            raise ValueError('Retained offline artifact bytes changed')
        seen.add(name)
        total += size
    return {'path': str(path.resolve()), 'sha256': expected_sha256,
            'files': len(records), 'bytes': total}
