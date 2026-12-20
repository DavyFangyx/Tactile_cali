"""Shared provenance and narrowly scoped, non-overwriting output policy."""
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import hashlib
import json

_SCOPES = ContextVar('data_process_output_scopes', default=())


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def payload_sha256(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False,
                                    separators=(',', ':')).encode()).hexdigest()


def overlaps(a, b):
    a, b = Path(a).resolve(), Path(b).resolve()
    return a.is_relative_to(b) or b.is_relative_to(a)


def validate_output_path(path, project_root, *, explicit=False):
    root = Path(project_root).resolve()
    entry = root / Path(path)
    # Reject redirected paths even when the final target appears permissible.
    for component in (entry, *entry.parents):
        if component.is_symlink():
            raise ValueError(f'Output path contains a symlink: {component}')
        if component == root:
            break
    target = entry.resolve()
    if target == root or not target.is_relative_to(root):
        raise ValueError(f'Output must be inside workspace: {target}')
    for name in ('0_Calibration', 'AlignReviews_csv', 'RGB_Process', 'tactile_pipeline', 'fixpipe', '2_Code_preprocess'):
        if overlaps(target, root / name):
            raise ValueError(f'Output overlaps protected input/source: {target}')
    scoped = any(target.is_relative_to(scope) for scope in _SCOPES.get())
    for name in ('1_Data', '4_Dataset'):
        protected = (root / name).resolve()
        if overlaps(target, protected):
            if target == protected or protected.is_relative_to(target):
                raise ValueError(f'Cannot use protected root or ancestor: {target}')
            if not (explicit or scoped):
                raise ValueError(f'Protected output requires exact explicit target: {target}')
            if explicit and target.exists() and not scoped:
                receipt = target / '.data_process_output.json'
                expected = {'schema': 'data_process_owned_artifacts/v1', 'root': str(target), 'workspace': str(root)}
                if not receipt.is_file() or receipt.is_symlink() or json.loads(receipt.read_text()) != expected:
                    raise ValueError(f'Explicit protected target must be new or owned by this pipeline: {target}')
            return target
    if not target.is_relative_to(root / '3_Result/processed') and not (explicit or scoped):
        raise ValueError(f'Default output must be below 3_Result/processed: {target}')
    return target


@contextmanager
def output_scope(project_root, roots):
    scopes = tuple(validate_output_path(p, project_root, explicit=True) for p in roots)
    token = _SCOPES.set(scopes)
    try:
        yield
    finally:
        _SCOPES.reset(token)


def ensure_new_output(path, project_root=None):
    root = Path(project_root) if project_root else Path(__file__).resolve().parents[2]
    target = validate_output_path(path, root)
    if target.exists() or Path(path).is_symlink():
        raise FileExistsError(f'Output already exists: {target}')
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def write_json_atomic(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def capture_output_scopes():
    return tuple(str(p) for p in _SCOPES.get())


@contextmanager
def restore_output_scopes(scopes):
    # Internal worker handoff of the exact roots validated by the parent CLI.
    paths = tuple(Path(p) for p in scopes)
    for path in paths:
        if not path.is_absolute() or any(p.is_symlink() for p in (path, *path.parents)):
            raise ValueError(f'Invalid worker output scope: {path}')
    token = _SCOPES.set(paths)
    try:
        yield
    finally:
        _SCOPES.reset(token)


def mark_artifact_root(path, project_root):
    """Record an explicitly created protected artifact root for later seven-step calls.

    This does not authorize arbitrary pre-existing recordings. Call only after
    validate_output_path accepted a new target or verified this exact receipt.
    Dataset roots are never created here (preflight remains non-writing).
    """
    root, target = Path(project_root).resolve(), Path(path).resolve()
    if any(target.is_relative_to(root/name) for name in ('1_Data','4_Dataset')):
        target.mkdir(parents=True, exist_ok=True)
        receipt = target / '.data_process_output.json'
        if not receipt.exists():
            with receipt.open('x') as handle:
                json.dump({'schema':'data_process_owned_artifacts/v1', 'root':str(target), 'workspace':str(root)}, handle)
