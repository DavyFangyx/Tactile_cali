"""Date-scoped calibration plans and candidate choices per capture day."""
from pathlib import Path

from Data_Process.common.storage import validate_output_path


def group_sources(sources, representatives=None):
    groups = {}
    for source in sources:
        groups.setdefault(source.date, []).append(source)
    chosen = {}
    for item in representatives or []:
        date, sep, session = item.partition('=')
        if not sep or date in chosen or date not in groups:
            raise ValueError('Use one --representative DATE=SESSION per requested date')
        if session not in {s.session_id for s in groups[date]}:
            raise ValueError(f'Representative {session} is not a target session on {date}')
        chosen[date] = session
    return {date: {'sources': rows, 'representative': chosen.get(date, rows[0].session_id)}
            for date, rows in sorted(groups.items())}


def public_plan(groups):
    return {date: {'sessions': [s.session_id for s in group['sources']],
                   'groups': sorted({s.group_id for s in group['sources']}),
                   'representative_session': group['representative']}
            for date, group in groups.items()}


def print_plan(plan):
    for date, group in plan.items():
        print(f"[date-plan] date={date} groups={'+'.join(group['groups'])} "
              f"sessions={'+'.join(group['sessions'])} representative={group['representative_session']}", flush=True)
    print(f'[date-plan] calibration_sets={len(plan)} (one shared set per date)', flush=True)


def inspect_target(args):
    """Read-only data preflight plus a new report; never fits parameters or starts models."""
    from Data_Process.vision.alignment_review import resolve, write_new
    from Data_Process.common.sources import resolve_target_sessions, _recording_candidates
    from Data_Process.pipeline.runner import preflight_sources
    root = Path(args.project_root).resolve()
    out = resolve(root, args.review_dir)
    validate_output_path(out, root)
    if out.exists():
        raise ValueError('inspect requires a fresh directory')
    targets = resolve_target_sessions(root, args.target, require_alignment=False)
    sources, blocked = preflight_sources(root, args.target, 'check')
    plan = public_plan(group_sources(sources, args.representative))
    entries = []
    for session in targets:
        source = next((s for s in sources if s.session_id == session), None)
        if source:
            row = {'session': session, 'date': source.date, 'group': source.group_id, 'status': 'PASS',
                   'alignment_csv': str(source.align_path), 'recording': str(source.session_dir),
                   'bvh': str(source.bvh_path), 'trc': str(source.trc_path)}
            print(f'[inspect] session={session} date={source.date} group={source.group_id} PASS', flush=True)
        else:
            cameras = _recording_candidates(root, session)
            row = {'session': session, 'status': 'BLOCKED', 'error': blocked[session],
                   'alignment_csv_exists': (root/'AlignReviews_csv'/f'{session}.csv').is_file(),
                   'raw_recordings': [str(p) for p,_,_ in cameras],
                   'bvh_files': [str(p) for p in (root/'1_Data').glob(f'*/mocap_ori_bvh/{session}/{session}_Skeleton*.bvh')],
                   'trc_files': [str(p) for p in (root/'1_Data').glob(f'*/mocap_ori_trc/{session}.trc')]}
            print(f"[inspect] session={session} BLOCKED: {blocked[session]}", flush=True)
            print(f"[inspect] {session}: RGB={len(cameras)} BVH={len(row['bvh_files'])} "
                  f"TRC={len(row['trc_files'])} reviewed_csv={row['alignment_csv_exists']}", flush=True)
        entries.append(row)
    print_plan(plan)
    report = {'status': 'BLOCKED' if blocked else 'AWAITING_INPUT_REVIEW', 'target': args.target,
              'sessions': entries, 'date_plan': plan, 'unresolved_sessions': list(blocked),
              'calibration_sets': len(plan), 'count_complete': not blocked,
              'next_step': 'fit only after user review', 'fitting_started': False, 'gpu_started': False}
    write_new(out/'INPUT_REPORT.json', report)
    print(f'[inspect] report={out}/INPUT_REPORT.json', flush=True)
    print('[inspect] complete; run prepare next', flush=True)
    if blocked:
        raise SystemExit(1)
    return out


def candidate_for_choice(manifest, choice):
    """Resolve legacy single choice or DATE=ID,DATE=ID without cross-date coupling."""
    from Data_Process.vision.alignment_review import read, verify_hashes
    if not manifest.get('date_reviews'):
        candidate = manifest.get('candidates', {}).get(choice)
        if not candidate or candidate.get('status') != 'COMPLETE':
            raise ValueError(f'Unknown/incomplete alignment choice: {choice}')
        return candidate
    dates = manifest['date_reviews']
    if '=' not in choice:
        if len(dates) != 1:
            raise ValueError('Multiple dates require --alignment-choice DATE=ID,DATE=ID')
        choices = {next(iter(dates)): choice}
    else:
        choices = {}
        for part in choice.split(','):
            date, sep, name = part.strip().partition('=')
            if not sep or not name or date in choices:
                raise ValueError('Provide exactly one candidate ID per date')
            choices[date] = name
        if set(choices) != set(dates):
            raise ValueError('Choice dates must exactly cover the review dates')
    result = {'status': 'COMPLETE', 'calibration_paths': {}, 'assets': {},
              'original_calibrations': {}, 'date_choices': choices}
    shifts = set()
    for date, name in choices.items():
        entry = dates[date]
        path = Path(entry['manifest'])
        verify_hashes({str(path): entry['sha256']})
        child = read(path)
        if child.get('status') != 'AWAITING_HUMAN_SELECTION' or {s['date'] for s in child['sources']} != {date}:
            raise ValueError(f'Wrong date/incomplete date review: {date}')
        expected = {s['session_id'] for s in manifest['sources'] if s['date'] == date}
        if set(child['sessions']) != expected:
            raise ValueError(f'Date review session coverage mismatch: {date}')
        candidate = candidate_for_choice(child, name)
        calibration = Path(candidate['calibration_root'])/date/f'{date}.json'
        result['calibration_paths'][date] = str(calibration)
        result['assets'].update(candidate['assets'])
        result['assets'][str(path)] = entry['sha256']
        result['original_calibrations'].update(candidate['original_calibrations'])
        shifts.add(candidate['mocap_time_shift'])
    if len(shifts) != 1:
        raise ValueError('Different shifts require separate runs; per-session reviewed sync offsets remain independent')
    result['mocap_time_shift'] = shifts.pop()
    return result


def candidate_calibration_path(candidate, date):
    if 'calibration_paths' in candidate:
        return Path(candidate['calibration_paths'][date])
    return Path(candidate['calibration_root'])/date/f'{date}.json'


def collect_date_reviews(args):
    """Index independently composed date reviews without refitting or duplicating video."""
    from Data_Process.vision.alignment_review import read, resolve, source_proof, verify_sources, verify_hashes, write_new
    from Data_Process.common.sources import resolve_target_sources, file_sha256
    root = Path(args.project_root).resolve()
    out = resolve(root, args.review_dir)
    validate_output_path(out, root)
    if out.exists():
        raise ValueError('collect requires a fresh directory')
    sources = resolve_target_sources(root, args.target)
    groups = group_sources(sources)
    inputs = {}
    for item in args.date_review or []:
        date, sep, directory = item.partition('=')
        if not sep or date not in groups or date in inputs:
            raise ValueError('Use one --date-review DATE=DIR for each target date')
        inputs[date] = resolve(root, directory)/'REVIEW_MANIFEST.json'
    if set(inputs) != set(groups):
        raise ValueError('Date reviews must exactly cover the target dates')
    index = {'schema': 'tactile_alignment_review/v1', 'status': 'AWAITING_HUMAN_SELECTION',
             'target': args.target, 'sessions': [s.session_id for s in sources],
             'sources': [source_proof(s) for s in sources], 'date_plan': public_plan(groups), 'date_reviews': {}}
    lines = ['# 日期review汇总（不重新拟合或渲染）', '']
    for date, path in inputs.items():
        child = read(path)
        if child.get('date_reviews'):
            entry = child['date_reviews'][date]
            path = Path(entry['manifest'])
            verify_hashes({str(path): entry['sha256']})
            child = read(path)
        if child.get('status') != 'AWAITING_HUMAN_SELECTION' or {s['date'] for s in child['sources']} != {date}:
            raise ValueError('Invalid or wrong-date child review')
        if set(child['sessions']) != {s.session_id for s in groups[date]['sources']}:
            raise ValueError('Collected date review must cover exactly that date target sessions')
        verify_sources(root, child['sources'])
        index['date_reviews'][date] = {'manifest': str(path), 'sha256': file_sha256(path),
                                      'representative_session': child.get('preview_sessions', child['sessions'])[0]}
        lines.append(f'- {date}: [{path.parent.name}]({path.parent}/REVIEW.md)')
    write_new(out/'REVIEW_MANIFEST.json', index)
    (out/'REVIEW.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(f'[collect] STOP: date_sets={len(groups)} review={out}/REVIEW.md; no processing started', flush=True)
    return out

