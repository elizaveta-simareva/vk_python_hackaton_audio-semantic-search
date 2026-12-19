"""Проверка, сохранение и удаление загруженных файлов."""
from __future__ import annotations

from pathlib import Path

from fastapi import HTTPException, UploadFile

ALLOWED_EXTENSIONS = {
    ".mp4", ".mkv", ".webm", ".mov", ".avi",
    ".mp3", ".wav", ".m4a", ".ogg", ".flac",
}
DEFAULT_MAX_BYTES = 500 * 1024 * 1024  # 500 МБ
_CHUNK_SIZE = 1024 * 1024  # 1 МБ


class FileManager:
    def __init__(self, upload_dir: str | Path = "uploads", max_bytes: int = DEFAULT_MAX_BYTES) -> None:
        self.upload_dir = Path(upload_dir)
        self.max_bytes = max_bytes

    def validate_file(self, file: UploadFile) -> str:
        """Возвращает нормализованное расширение или поднимает HTTPException(415)."""
        filename = file.filename or ""
        ext = Path(filename).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=415,
                detail=f"Неподдерживаемый формат файла: {ext or '(без расширения)'}",
            )
        return ext

    async def save_file(self, file: UploadFile, lecture_id: str) -> Path:
        """Сохраняет файл как <upload_dir>/<lecture_id><ext> и возвращает путь."""
        ext = self.validate_file(file)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        dest = self.upload_dir / f"{lecture_id}{ext}"

        size = 0
        with dest.open("wb") as out:
            while True:
                chunk = await file.read(_CHUNK_SIZE)
                if not chunk:
                    break
                size += len(chunk)
                if size > self.max_bytes:
                    out.close()
                    dest.unlink(missing_ok=True)
                    raise HTTPException(status_code=413, detail="Файл слишком большой")
                out.write(chunk)
        return dest

    def delete_file(self, file_path: str | Path) -> None:
        path = Path(file_path)
        if path.exists():
            path.unlink()
