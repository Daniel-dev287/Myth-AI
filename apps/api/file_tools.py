import json
import os
import stat
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

from config import get_settings
from schemas import ToolResult


class SandboxError(Exception):
    def __init__(self, error_type: str, message: str):
        super().__init__(message)
        self.error_type = error_type
        self.message = message


def _get_root(root: Optional[Path] = None) -> Path:
    return (root or get_settings().workplace_dir).resolve()


def _check_no_symlink_components(root: Path, target: Path) -> None:
    try:
        rel = target.relative_to(root)
    except ValueError as exc:
        raise SandboxError("path_outside_sandbox", "Path keluar dari folder workplace.") from exc
    current = root
    for part in rel.parts:
        current = current / part
        try:
            st = os.lstat(current)
        except FileNotFoundError:
            break
        if stat.S_ISLNK(st.st_mode):
            raise SandboxError("symlink_rejected", f"Symlink ditolak: {current.relative_to(root)}")


def resolve_sandbox_path(user_path: str, root: Optional[Path] = None, allow_root: bool = False) -> Path:
    base = _get_root(root)
    if not isinstance(user_path, str) or not user_path.strip():
        raise SandboxError("path_outside_sandbox", "Path tidak boleh kosong.")
    p = Path(user_path.strip())
    if p.is_absolute():
        raise SandboxError("path_outside_sandbox", "Path absolut tidak diizinkan; gunakan path relatif terhadap workplace.")
    if any(part == ".." for part in p.parts):
        raise SandboxError("path_outside_sandbox", "Traversal '..' ditolak.")
    target = (base / p).resolve(strict=False)
    if target != base and base not in target.parents:
        raise SandboxError("path_outside_sandbox", f"Path '{user_path}' keluar dari folder workplace.")
    if target == base and not allow_root:
        raise SandboxError("path_outside_sandbox", "Path root workplace tidak diizinkan untuk operasi file.")
    _check_no_symlink_components(base, target)
    return target


def _ensure_parent_dir(root: Path, parent: Path, create_parents: bool) -> None:
    if parent == root:
        return
    try:
        parent.relative_to(root)
    except ValueError as exc:
        raise SandboxError("path_outside_sandbox", "Parent di luar workplace.") from exc
    _check_no_symlink_components(root, parent)
    if parent.exists():
        if not parent.is_dir():
            raise SandboxError("not_found", f"Parent bukan direktori: {parent.name}")
        return
    if not create_parents:
        raise SandboxError("not_found", f"Folder parent belum ada: {parent.relative_to(root)}")
    current = root
    for part in parent.relative_to(root).parts:
        current = current / part
        try:
            os.mkdir(current, 0o755)
        except FileExistsError:
            if current.is_symlink() or not current.is_dir():
                raise SandboxError("symlink_rejected", f"Komponen parent tidak valid: {current.name}")
    _check_no_symlink_components(root, parent)
    

def list_files(subdir: str = ".", root: Optional[Path] = None, max_entries: int = 1000) -> ToolResult:
    settings = get_settings()
    base = _get_root(root)
    try:
        target = resolve_sandbox_path(subdir or ".", base, allow_root=True)
        if target == base:
            target = base
        if not target.exists():
            return ToolResult.failure("not_found", f"Direktori '{subdir}' tidak ditemukan.")
        if not target.is_dir():
            return ToolResult.failure("invalid_arguments", f"'{subdir}' bukan direktori.")
        entries = []
        truncated = False
        for idx, entry in enumerate(sorted(target.iterdir())):
            if idx >= max_entries:
                truncated = True
                break
            item = {"name": entry.name, "type": "other", "size": None, "is_symlink": False}
            try:
                st = os.lstat(entry)
                item["is_symlink"] = stat.S_ISLNK(st.st_mode)
                if stat.S_ISLNK(st.st_mode):
                    item["type"] = "symlink"
                elif stat.S_ISDIR(st.st_mode):
                    item["type"] = "dir"
                elif stat.S_ISREG(st.st_mode):
                    item["type"] = "file"
                    item["size"] = st.st_size
                item["mtime"] = st.st_mtime
            except PermissionError:
                item["unreadable_error"] = "permission_denied"
            except OSError as exc:
                item["unreadable_error"] = str(exc)
            entries.append(item)
        return ToolResult.success(
            {"subdir": subdir, "entries": entries, "truncated": truncated},
            metadata={"count": len(entries), "truncated": truncated},
        )
    except SandboxError as exc:
        return ToolResult.failure(exc.error_type, exc.message)
    except Exception as exc:
        return ToolResult.failure("internal_error", f"Gagal list folder: {exc}")


def read_file(
    path: str,
    offset: int = 0,
    max_bytes: Optional[int] = None,
    root: Optional[Path] = None,
) -> ToolResult:
    settings = get_settings()
    base = _get_root(root)
    try:
        if not isinstance(offset, int) or offset < 0:
            return ToolResult.failure("invalid_arguments", "offset harus integer >= 0.")
        if max_bytes is not None and (not isinstance(max_bytes, int) or max_bytes <= 0):
            return ToolResult.failure("invalid_arguments", "max_bytes harus integer > 0.")
        limit = min(max_bytes or settings.max_read_file_bytes, settings.max_read_file_bytes)
        target = resolve_sandbox_path(path, base)
        _check_no_symlink_components(base, target)
        try:
            st = os.lstat(target)
        except FileNotFoundError:
            return ToolResult.failure("not_found", f"File '{path}' tidak ditemukan.")
        if stat.S_ISLNK(st.st_mode):
            return ToolResult.failure("symlink_rejected", f"File '{path}' adalah symlink.")
        if not stat.S_ISREG(st.st_mode):
            return ToolResult.failure("invalid_arguments", f"'{path}' bukan file regular.")
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(target, flags)
        try:
            fst = os.fstat(fd)
            if not stat.S_ISREG(fst.st_mode):
                return ToolResult.failure("invalid_arguments", f"'{path}' bukan file regular.")
            file_size = fst.st_size
            if offset > file_size:
                return ToolResult.success(
                    {"path": path, "content": "", "file_size": file_size, "offset": offset,
                     "bytes_read": 0, "truncated": False, "next_offset": None},
                    metadata={"file_size": file_size, "bytes_read": 0, "truncated": False},
                )
            os.lseek(fd, offset, os.SEEK_SET)
            chunks = []
            remaining = limit
            total = 0
            while remaining > 0:
                chunk = os.read(fd, min(65536, remaining))
                if not chunk:
                    break
                chunks.append(chunk)
                total += len(chunk)
                remaining -= len(chunk)
            raw = b"".join(chunks)
            truncated = (offset + total) < file_size
            next_offset = offset + total if truncated else None
            text = raw.decode("utf-8", errors="replace")
            data = {
                "path": path,
                "content": text,
                "file_size": file_size,
                "offset": offset,
                "bytes_read": total,
                "truncated": truncated,
                "next_offset": next_offset,
            }
            return ToolResult.success(data, metadata={
                "file_size": file_size, "bytes_read": total, "truncated": truncated, "next_offset": next_offset
            })
        finally:
            os.close(fd)
    except SandboxError as exc:
        return ToolResult.failure(exc.error_type, exc.message)
    except PermissionError:
        return ToolResult.failure("permission_denied", f"Akses ditolak membaca '{path}'.")
    except Exception as exc:
        return ToolResult.failure("internal_error", f"Gagal membaca file: {exc}")


def write_file(
    path: str,
    content: str = "",
    overwrite: bool = False,
    create_parents: bool = False,
    root: Optional[Path] = None,
) -> ToolResult:
    settings = get_settings()
    base = _get_root(root)
    try:
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False, indent=2) if isinstance(content, (dict, list)) else str(content)
        raw = content.encode("utf-8")
        if len(raw) > settings.max_write_file_bytes:
            return ToolResult.failure(
                "too_large",
                f"Konten {len(raw)} byte melebihi batas {settings.max_write_file_bytes} byte.",
            )
        target = resolve_sandbox_path(path, base)
        parent = target.parent
        _ensure_parent_dir(base, parent, create_parents)
        _check_no_symlink_components(base, target)

        if not overwrite:
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
            try:
                fd = os.open(target, flags, 0o644)
            except FileExistsError:
                return ToolResult.failure("already_exists", f"File '{path}' sudah ada; gunakan overwrite=true bila ingin menimpa.")
            except OSError as exc:
                return ToolResult.failure("permission_denied" if isinstance(exc, PermissionError) else "internal_error", str(exc))
            try:
                view = memoryview(raw)
                written = 0
                while written < len(view):
                    written += os.write(fd, view[written:])
                os.fsync(fd)
            finally:
                os.close(fd)
            return ToolResult.success(
                {"path": path, "bytes": len(raw), "overwritten": False},
                metadata={"bytes": len(raw), "overwritten": False},
            )

        if target.exists():
            st = os.lstat(target)
            if stat.S_ISLNK(st.st_mode):
                return ToolResult.failure("symlink_rejected", f"Target '{path}' adalah symlink.")
            if stat.S_ISDIR(st.st_mode):
                return ToolResult.failure("invalid_arguments", f"Target '{path}' adalah direktori.")
        fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", dir=str(parent))
        tmp_path = Path(tmp_name)
        try:
            view = memoryview(raw)
            written = 0
            while written < len(view):
                written += os.write(fd, view[written:])
            os.fsync(fd)
            os.close(fd)
            fd = -1
            _check_no_symlink_components(base, parent)
            if target.exists() and os.path.islink(target):
                return ToolResult.failure("symlink_rejected", f"Target '{path}' adalah symlink.")
            os.replace(tmp_path, target)
        finally:
            if fd != -1:
                try:
                    os.close(fd)
                except OSError:
                    pass
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
        return ToolResult.success(
            {"path": path, "bytes": len(raw), "overwritten": True},
            metadata={"bytes": len(raw), "overwritten": True},
        )
    except SandboxError as exc:
        return ToolResult.failure(exc.error_type, exc.message)
    except PermissionError:
        return ToolResult.failure("permission_denied", f"Akses ditolak menulis '{path}'.")
    except Exception as exc:
        return ToolResult.failure("internal_error", f"Gagal menulis file: {exc}")


def create_folder(path: str, parents: bool = True, root: Optional[Path] = None) -> ToolResult:
    base = _get_root(root)
    try:
        target = resolve_sandbox_path(path, base)
        if target.exists():
            return ToolResult.failure("already_exists", f"Folder/file '{path}' sudah ada.")
        parent = target.parent
        _ensure_parent_dir(base, parent, parents)
        try:
            os.mkdir(target, 0o755)
        except FileExistsError:
            return ToolResult.failure("already_exists", f"Folder/file '{path}' sudah ada.")
        except FileNotFoundError:
            return ToolResult.failure("not_found", f"Parent folder untuk '{path}' belum ada.")
        return ToolResult.success({"path": path, "created": True}, metadata={"path": path})
    except SandboxError as exc:
        return ToolResult.failure(exc.error_type, exc.message)
    except PermissionError:
        return ToolResult.failure("permission_denied", f"Akses ditolak membuat folder '{path}'.")
    except Exception as exc:
        return ToolResult.failure("internal_error", f"Gagal membuat folder: {exc}")