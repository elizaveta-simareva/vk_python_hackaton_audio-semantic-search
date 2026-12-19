"""Юнит-тесты FileManager."""
from __future__ import annotations

import io

import pytest
from fastapi import HTTPException, UploadFile

from api.file_manager import FileManager


def make_upload(filename: str, content: bytes = b"data") -> UploadFile:
    return UploadFile(file=io.BytesIO(content), filename=filename)


# --- validate_file ---

def test_validate_accepts_uppercase_extension(tmp_path):
    fm = FileManager(tmp_path)
    assert fm.validate_file(make_upload("LECTURE.MP4")) == ".mp4"


def test_validate_rejects_unknown_extension(tmp_path):
    fm = FileManager(tmp_path)
    with pytest.raises(HTTPException) as exc:
        fm.validate_file(make_upload("notes.txt"))
    assert exc.value.status_code == 415


def test_validate_rejects_missing_extension(tmp_path):
    fm = FileManager(tmp_path)
    with pytest.raises(HTTPException) as exc:
        fm.validate_file(make_upload("lecture"))
    assert exc.value.status_code == 415


# --- save_file ---

async def test_save_file_writes_under_lecture_id(tmp_path):
    fm = FileManager(tmp_path / "uploads")
    path = await fm.save_file(make_upload("лекция.mp4", b"videodata"), "abc123")
    assert path == tmp_path / "uploads" / "abc123.mp4"
    assert path.read_bytes() == b"videodata"


async def test_save_file_enforces_size_limit(tmp_path):
    fm = FileManager(tmp_path / "uploads", max_bytes=10)
    with pytest.raises(HTTPException) as exc:
        await fm.save_file(make_upload("big.mp4", b"x" * 100), "abc123")
    assert exc.value.status_code == 413
    # частично записанный файл должен быть удалён
    assert not (tmp_path / "uploads" / "abc123.mp4").exists()


# --- delete_file ---

def test_delete_file_removes_and_ignores_missing(tmp_path):
    existing = tmp_path / "f.mp4"
    existing.write_bytes(b"x")
    fm = FileManager(tmp_path)

    fm.delete_file(existing)
    assert not existing.exists()

    fm.delete_file(tmp_path / "nope.mp4")  # не падает на несуществующем
