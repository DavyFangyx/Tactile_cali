"""Copy and independently read a real published snapshot; no production imports."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            digest.update(block)
    return digest.hexdigest()


def main(source, output, declared_context):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    links = [str(p) for p in source.rglob('*') if p.is_symlink()]
    if links:
        raise ValueError('source snapshot contains symlinks: ' + str(links))
    files = sorted(p for p in source.rglob('*') if p.is_file())
    records = [{'path': str(p.relative_to(source)), 'bytes': p.stat().st_size, 'source_sha256': sha(p)} for p in files]
    dest = output / 'snapshot'
    shutil.copytree(source, dest)
    for row in records:
        row['relocated_sha256'] = sha(dest / row['path'])
        row['source_after_copy_sha256'] = sha(source / row['path'])
    with (output / 'files.jsonl').open('x') as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    reader_source = Path(__file__).resolve().with_name('read_snapshot.py')
    reader = output / 'read_snapshot_used.py'
    shutil.copyfile(reader_source, reader)
    imports, dynamic = [], []
    for node in ast.walk(ast.parse(reader.read_text())):
        if isinstance(node, ast.Import):
            imports.extend(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.append(node.module)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ('__import__', 'eval', 'exec'):
            dynamic.append(node.func.id)
    audit = {'reader_sha256': sha(reader), 'static_imports': imports, 'production_imports_found': [p for p in imports if p and p.split('.')[0] in ('Data_Process', 'RGB_Process', 'tactile_pipeline', 'fixpipe')], 'dynamic_import_nodes_found': dynamic}
    (output / 'reader_dependency_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    env.pop('PYTHONPATH', None)
    command = [sys.executable, str(reader), str(dest), '--report', str(output / 'strict_reader.json')]
    process = subprocess.run(command, cwd='/tmp', env=env, text=True, capture_output=True)
    (output / 'command.json').write_text(json.dumps({'copy_and_verify_invocation': sys.argv, 'command': command, 'cwd': '/tmp', 'PYTHONPATH': None, 'returncode': process.returncode, 'stdout': process.stdout, 'stderr': process.stderr}, indent=2) + '\n')
    read = json.loads((output / 'strict_reader.json').read_text()) if (output / 'strict_reader.json').exists() else {}
    pressure = []
    for path in sorted(dest.glob('pressure/*/*/*/aligned_pressure.npz')):
        with np.load(path, allow_pickle=False) as z:
            pressure.append({'path': str(path.relative_to(dest)), 'observations': len(z['camera']), **{k: int(np.count_nonzero(z[k])) for k in ('usable', 'valid', 'fake', 'out_of_span')}})
    contexts = []
    for path in sorted(dest.glob('rgb/**/meta.json')):
        meta = json.loads(path.read_text())
        frames = sorted({int(r['visual_frame']) for r in meta['frames']})
        contexts.append({'date': meta['date'], 'session': meta['session'], 'logical_frames': len(frames), 'first': frames[0], 'last': frames[-1], 'strides': sorted({b - a for a, b in zip(frames, frames[1:])})})
    source_changes = [r['path'] for r in records if r['source_sha256'] != r['source_after_copy_sha256']]
    copy_changes = [r['path'] for r in records if r['source_sha256'] != r['relocated_sha256']]
    sets_equal = {str(p.relative_to(dest)) for p in dest.rglob('*') if p.is_file()} == {r['path'] for r in records}
    report = {'status': 'PASS' if process.returncode == 0 and not source_changes and not copy_changes and sets_equal and not audit['production_imports_found'] and not dynamic else 'FAIL', 'classification': 'real_fresh_raw_gpu_published_snapshot_relocation', 'fixture_reference_media': False, 'declared_context': declared_context, 'actual_contexts': contexts, 'source_snapshot': str(source), 'relocated_snapshot': str(dest), 'copied_files': len(records), 'bytes': sum(r['bytes'] for r in records), 'source_symlinks': links, 'source_files_changed': source_changes, 'relocated_hash_differences': copy_changes, 'relative_file_sets_equal': sets_equal, 'reader_status': read.get('status'), 'production_imports': read.get('production_imports'), 'external_references': read.get('external_references'), 'sessions': len(read.get('sessions', [])), 'observations': sum(r['observations'] for r in read.get('sessions', [])), 'logical_frames': sum(r['logical_frames'] for r in read.get('sessions', [])), 'joint_rows': sum(r['joint_rows'] for r in read.get('sessions', [])), 'pressure': pressure, 'pressure_totals': {k: sum(r[k] for r in pressure) for k in ('observations', 'usable', 'valid', 'fake', 'out_of_span')}, 'no_models_executed_during_verification': True}
    (output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False))
    return report['status'] != 'PASS'


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--declared-context', required=True)
    a = p.parse_args()
    raise SystemExit(main(a.source, a.output, a.declared_context))
