"""Bounded CPU session shards for long complete-context pixel regressions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys


def main(root, reference, candidate, output, workers):
    root, reference, candidate, output = [Path(p).resolve() for p in (root, reference, candidate, output)]
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    sessions = json.loads((reference / 'RUN_MANIFEST.json').read_text())['sessions']
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    env.pop('PYTHONPATH', None)
    comparator = Path(__file__).resolve().with_name('compare_fixed_gpu.py')
    projections = Path(__file__).resolve().with_name('compare_projection_tables.py')

    def shard(session):
        dest = output / 'parts' / session
        command = [sys.executable, str(comparator), '--project-root', str(root), '--reference-run', str(reference), '--candidate-run', str(candidate), '--output', str(dest), '--sessions', session]
        logfile = output / (session + '.log')
        with logfile.open('w') as log:
            process = subprocess.run(command, env=env, cwd='/tmp', stdout=log, stderr=subprocess.STDOUT)
        if not (dest / 'report.json').is_file():
            return {'session': session, 'error': 'comparator did not produce report', 'returncode': process.returncode, 'command': command}
        projection_command = [sys.executable, str(projections), '--reference-run', str(reference), '--candidate-run', str(candidate), '--comparison', str(dest)]
        with logfile.open('a') as log:
            projected = subprocess.run(projection_command, env=env, cwd='/tmp', stdout=log, stderr=subprocess.STDOUT)
        return {'session': session, 'returncode': process.returncode, 'projection_returncode': projected.returncode, 'command': command, 'projection_command': projection_command, 'report': str(dest / 'report.json')}

    with ThreadPoolExecutor(max_workers=min(workers, len(sessions))) as pool:
        receipts = list(pool.map(shard, sessions))
    reports = [json.loads(Path(r['report']).read_text()) for r in receipts if 'report' in r]
    combined = {'status': 'EXACT' if len(reports) == len(sessions) and all(r['status'] == 'EXACT' for r in reports) and all(r.get('projection_returncode') == 0 for r in receipts) else 'DIFFERENT', 'reference_run': str(reference), 'candidate_run': str(candidate), 'production_imports': False, 'cpu_workers': min(workers, len(sessions)), 'sessions': [s for r in reports for s in r['sessions']], 'projection_comparison': {'sessions': [s for r in reports for s in r.get('projection_comparison', {}).get('sessions', [])]}, 'shards': receipts, 'failures': [f for r in reports for f in r['failures']], 'first_differences': {r['sessions'][0]['session']: r['first_differences'] for r in reports if r['first_differences']}, 'calibration_comparison': {date: entry for r in reports for date, entry in r['calibration_comparison'].items()}}
    if len(reports) != len(sessions):
        combined['status'] = 'ERROR'
    (output / 'report.json').write_text(json.dumps(combined, ensure_ascii=False, indent=2) + '\n')
    with (output / 'observations.jsonl').open('w') as f:
        for receipt in receipts:
            if 'report' in receipt:
                f.write(Path(receipt['report']).with_name('observations.jsonl').read_text())
    print(json.dumps({'status': combined['status'], 'sessions': len(combined['sessions']), 'observations': sum(s['observations'] for s in combined['sessions']), 'first_differences': combined['first_differences']}))
    return combined['status'] != 'EXACT'


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root', type=Path, required=True)
    p.add_argument('--reference-run', type=Path, required=True)
    p.add_argument('--candidate-run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--workers', type=int, default=3)
    args = p.parse_args()
    if args.workers not in (1, 2, 3):
        p.error('--workers must be 1..3')
    raise SystemExit(main(args.project_root, args.reference_run, args.candidate_run, args.output, args.workers))
