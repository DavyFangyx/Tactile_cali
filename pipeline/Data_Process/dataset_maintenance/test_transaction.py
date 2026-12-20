import hashlib
import os

import pytest

from Data_Process.dataset_maintenance import transaction
from Data_Process.dataset_maintenance.transaction import FileIdentity, Move, Transaction, TransactionError


@pytest.fixture
def paths(tmp_path):
    dataset, build = tmp_path / "dataset", tmp_path / "build"
    recording = dataset / "rgb" / "recording"
    recording.mkdir(parents=True)
    build.mkdir()
    return dataset, build, recording


def _write(path, data):
    path.write_bytes(data)
    return path


def _move(source, destination, *, check_bytes=False):
    digest = hashlib.sha256(source.read_bytes()).hexdigest() if check_bytes else None
    return Move(source, destination, FileIdentity.capture(source), digest)


def _fixture(paths):
    dataset, build, recording = paths
    old_rgb = _write(recording / "frame120_1_162854.762.jpg", b"selected original")
    extra_rgb = _write(recording / "frame121_1_162854.762.jpg", b"distinct unselected original")
    old_meta = _write(recording / "meta.json", b'{"frames":[]}')
    candidate = _write(build / "candidate.json", b'{"schema":"new"}')
    new_rgb = recording / "1_162854.762.jpg"
    extra_archive = build / "archive" / extra_rgb.name
    meta_archive = build / "archive" / old_meta.name
    operations = [
        _move(old_rgb, new_rgb),
        _move(extra_rgb, extra_archive),
        _move(old_meta, meta_archive),
        _move(candidate, old_meta, check_bytes=True),
    ]
    return Transaction(dataset, build, batch_size=16), operations


def _assert_state(operations, *, applied):
    present = {op.destination if applied else op.source: op.identity for op in operations}
    absent = {op.source if applied else op.destination for op in operations} - present.keys()
    assert all(FileIdentity.capture(path) == identity for path, identity in present.items())
    assert all(not path.exists() for path in absent)


def test_transaction_apply_verify_rollback_repeat(paths):
    tx, operations = _fixture(paths)
    assert tx.freeze(iter(operations))["state"] == "frozen"
    assert tx.verify()["verified"]

    def verify_during_apply():
        assert tx.marker.is_file()
        assert tx.status()["state"] == "applying"
        assert tx.status()["applied"] == len(operations)
        _assert_state(operations, applied=True)

    assert tx.apply(verify=verify_during_apply)["state"] == "applied"
    assert not tx.marker.exists()
    assert tx.apply()["applied"] == len(operations)
    assert tx.verify()["verified"]
    assert tx.rollback()["state"] == "rolled_back"
    assert tx.rollback()["applied"] == 0
    assert tx.verify()["verified"]
    _assert_state(operations, applied=False)
    assert tx.apply()["state"] == "applied"


@pytest.mark.parametrize("resume_operation", ["resume", "rollback"])
def test_recovers_uncheckpointed_moves_with_replaced_source(paths, monkeypatch, resume_operation):
    tx, operations = _fixture(paths)
    tx.freeze(operations)
    checkpoint = tx._checkpoint

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(tx, "_checkpoint", interrupt)
    with pytest.raises(KeyboardInterrupt):
        tx.apply()
    assert tx.status()["applied"] == 0
    assert tx.status()["pending_low"] == 1
    assert tx.status()["maintenance"]
    _assert_state(operations, applied=True)
    monkeypatch.setattr(tx, "_checkpoint", checkpoint)

    recovered = Transaction(tx.dataset_root, tx.build_root, batch_size=2)
    forward = resume_operation == "resume"
    assert getattr(recovered, resume_operation)()["state"] == ("applied" if forward else "rolled_back")
    _assert_state(operations, applied=forward)
    assert recovered.verify()["verified"]


def test_recovers_uncheckpointed_rollback(paths, monkeypatch):
    tx, operations = _fixture(paths)
    tx.freeze(operations)
    tx.apply()

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(tx, "_checkpoint", interrupt)
        with pytest.raises(KeyboardInterrupt):
            tx.rollback()
    assert tx.status()["applied"] == len(operations)
    assert tx.status()["state"] == "rolling_back"
    assert tx.status()["maintenance"]
    _assert_state(operations, applied=False)
    assert tx.resume()["state"] == "rolled_back"
    assert tx.verify()["verified"]


def test_recovers_subset_of_pending_batch(paths, monkeypatch):
    tx, operations = _fixture(paths)
    tx.freeze(operations)
    rename = transaction._rename

    def interrupt(source_fd, source, destination_fd, destination):
        if source == operations[1].source.name:
            raise KeyboardInterrupt
        rename(source_fd, source, destination_fd, destination)

    with monkeypatch.context() as patch:
        patch.setattr(transaction, "_rename", interrupt)
        with pytest.raises(KeyboardInterrupt):
            tx.apply()
    assert operations[0].destination.is_file()
    assert operations[1].source.is_file()
    assert tx.status()["applied"] == 0
    assert tx.resume()["state"] == "applied"
    _assert_state(operations, applied=True)


@pytest.mark.parametrize("change", ["source", "destination", "candidate-bytes", "symlink"])
def test_preflight_rejects_changed_source_candidate_or_destination(paths, change):
    tx, operations = _fixture(paths)
    tx.freeze(operations)
    if change == "source":
        operations[1].source.write_bytes(b"modified")
    elif change == "candidate-bytes":
        candidate = operations[3].source
        before = candidate.stat()
        candidate.write_bytes(b"x" * before.st_size)
        os.utime(candidate, ns=(before.st_atime_ns, before.st_mtime_ns))
    elif change == "symlink":
        operations[1].destination.parent.symlink_to(tx.dataset_root, target_is_directory=True)
    else:
        operations[1].destination.parent.mkdir()
        operations[1].destination.write_bytes(b"conflict")

    with pytest.raises(TransactionError, match="identity changed|conflict|digest changed|Cannot open directory"):
        tx.apply()
    assert tx.status()["state"] == "frozen"
    assert not tx.marker.exists()
    assert operations[0].source.is_file()
    assert not operations[0].destination.exists()


def test_rename_refuses_destination_race(paths, monkeypatch):
    tx, operations = _fixture(paths)
    tx.freeze(operations)
    rename = transaction._rename

    def add_conflict(source_fd, source, destination_fd, destination):
        if source == operations[1].source.name:
            operations[1].destination.write_bytes(b"created during rename")
        rename(source_fd, source, destination_fd, destination)

    with monkeypatch.context() as patch:
        patch.setattr(transaction, "_rename", add_conflict)
        with pytest.raises(TransactionError, match="File exists"):
            tx.apply()
    assert operations[1].destination.read_bytes() == b"created during rename"
    assert operations[1].source.is_file()
    assert tx.status()["maintenance"]
    operations[1].destination.unlink()
    assert tx.rollback()["state"] == "rolled_back"
    _assert_state(operations, applied=False)


def test_failed_verification_keeps_marker_and_excludes_other_builds(paths):
    tx, operations = _fixture(paths)
    tx.freeze(operations)
    other_build = tx.build_root.parent / "other_build"
    other_build.mkdir()
    other = Transaction(tx.dataset_root, other_build)
    other.freeze([])

    def fail():
        with pytest.raises(TransactionError, match="lock is held"):
            other.apply()
        raise ValueError("validation failed")

    with pytest.raises(ValueError, match="validation failed"):
        tx.apply(verify=fail)
    assert tx.status()["state"] == "applying"
    assert tx.status()["maintenance"]
    with pytest.raises(TransactionError, match="another transaction"):
        other.apply()
    with pytest.raises(TransactionError, match="requires its verification callback"):
        tx.resume()
    assert tx.status()["maintenance"]
    assert tx.resume(verify=lambda: _assert_state(operations, applied=True))["state"] == "applied"
    assert not tx.marker.exists()


@pytest.mark.parametrize("invalid", ["order", "duplicate", "outside", "unsigned", "archive-parent"])
def test_freeze_rejects_invalid_moves(paths, invalid):
    tx, operations = _fixture(paths)
    if invalid == "order":
        operations[-2:] = reversed(operations[-2:])
    elif invalid == "duplicate":
        operations.append(operations[0])
    elif invalid == "outside":
        source = operations[0].source
        operations = [_move(source, tx.dataset_root.parent / "outside")]
    elif invalid == "archive-parent":
        archive_file = operations[1].destination
        operations[0] = _move(operations[0].source, archive_file / "nested.jpg")
    else:
        operations[-1] = _move(operations[-1].source, operations[-1].destination)
    with pytest.raises(TransactionError):
        tx.freeze(operations)
    assert tx.status()["state"] == "not_frozen"
