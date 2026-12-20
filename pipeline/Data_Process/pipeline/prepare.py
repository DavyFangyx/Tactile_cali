"""Freeze pressure evidence and source identity before any modality processing."""
from pathlib import Path
import json
import shutil

from Data_Process.common.sources import resolve_pressure_identity, resolve_target_sessions
from Data_Process.common.storage import file_sha256, payload_sha256, write_json_atomic
from Data_Process.pressure.processing import discover_session_inputs, CONFIG_ROOT


def source_inventory(project_root, target, *, quality_root, anchors_path, raw_manifest_path):
    root = Path(project_root)
    sessions = []
    for session in resolve_target_sessions(root, target, require_alignment=False):
        entry = {'session_id': session}
        try:
            identity = resolve_pressure_identity(root, session)
            entry.update(date=identity.date, group_id=identity.group_id,
                         recording=identity.session_dir.name, session_dir=str(identity.session_dir))
            sides = discover_session_inputs(identity, quality_root=quality_root)
            entry['sides'] = {side: {key: {'path': str(path), 'sha256': file_sha256(path)} if path else None
                                   for key, path in fields.items()} for side, fields in sides.items()}
            entry['limitations'] = sorted({('missing_quality_rows' if key == 'quality_path' else 'missing_metadata')
                                          for fields in sides.values() for key, path in fields.items()
                                          if key in ('quality_path', 'metadata_path') and path is None})
            entry['status'] = 'LIMITED' if entry['limitations'] else 'READY'
        except (OSError, ValueError) as exc:
            entry.update(status='BLOCKED', error=str(exc))
        sessions.append(entry)
    material = {}
    for name, path in [('anchors', anchors_path), ('raw_manifest', raw_manifest_path)]:
        material[name] = {'path': str(path), 'sha256': file_sha256(path)} if path else None
    return dict(schema_version=1, sessions=sessions, materials=material,
                configs={p.name:file_sha256(p) for p in sorted(CONFIG_ROOT.glob('*.json'))},
                counts={s:sum(x['status']==s for x in sessions) for s in ('READY','LIMITED','BLOCKED')})


def freeze_pressure_inputs(artifacts, inventory, *, requested_modalities):
    artifacts = Path(artifacts)
    dest = artifacts / 'pressure_inputs'
    if dest.exists():
        old = json.loads((dest / 'MANIFEST.json').read_text())
        if old['source_inventory'] != inventory or old['requested_modalities'] != requested_modalities:
            raise ValueError('Pressure inputs/modalities changed; use a new artifacts directory')
        verify_frozen_inputs(dest)
        return old
    dest.mkdir(parents=True, exist_ok=False)
    frozen_files = {}
    material_paths = {}
    for name, item in inventory['materials'].items():
        if item is not None:
            relative = Path(name + Path(item['path']).suffix)
            shutil.copyfile(item['path'], dest / relative)
            frozen_files[str(relative)] = item['sha256']
            material_paths[name] = str(dest / relative)
        else:
            material_paths[name] = None
    for session in inventory['sessions']:
        for fields in session.get('sides', {}).values():
            item = fields['quality_path']
            if item:
                relative = Path('quality_rows') / session['date'] / session['group_id'] / (session['recording']+'.npz')
                output = dest / relative
                if not output.exists():
                    output.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(item['path'], output)
                frozen_files[str(relative)] = item['sha256']
    payload = dict(schema_version=1, source_inventory=inventory, requested_modalities=requested_modalities,
                   frozen_files=frozen_files, paths={**material_paths, 'quality_root':str(dest/'quality_rows')})
    payload['identity_sha256'] = payload_sha256(payload)
    write_json_atomic(dest/'MANIFEST.json', payload)
    verify_frozen_inputs(dest)
    return payload


def verify_frozen_inputs(directory):
    directory = Path(directory)
    payload = json.loads((directory/'MANIFEST.json').read_text())
    identity = payload.pop('identity_sha256')
    if payload_sha256(payload) != identity:
        raise ValueError('Frozen pressure manifest identity changed')
    payload['identity_sha256'] = identity
    for relative, digest in payload['frozen_files'].items():
        if file_sha256(directory/relative) != digest:
            raise ValueError(f'Frozen pressure material changed: {relative}')
    for entry in payload['source_inventory']['sessions']:
        for fields in entry.get('sides', {}).values():
            for key, item in fields.items():
                if item and file_sha256(item['path']) != item['sha256']:
                    raise ValueError(f'Pressure source changed: {entry["session_id"]}/{key}')
    for name, item in payload['source_inventory'].get('materials', {}).items():
        if item and file_sha256(item['path']) != item['sha256']:
            raise ValueError(f'Pressure source material changed: {name}')
    for name, digest in payload['source_inventory']['configs'].items():
        if file_sha256(CONFIG_ROOT/name) != digest:
            raise ValueError(f'Pressure configuration changed: {name}')
    return payload
