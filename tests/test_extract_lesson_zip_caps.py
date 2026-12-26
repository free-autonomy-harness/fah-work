"""Регрессия P3 №3: капы скачивания/распаковки артефакта extract_lesson.

fail-closed: zip-slip (`../`, абсолютный путь, backslash), symlink-член,
член больше капа, суммарный размер больше капа, слишком много членов,
размер скачиваемого zip (Content-Length и фактическое тело).
"""
from __future__ import annotations

import io
import sys
import tempfile
import unittest
import zipfile
from contextlib import redirect_stderr
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import extract_lesson as extractor  # noqa: E402


def _zip_bytes(entries: list[tuple[str, bytes]], *, symlink: str | None = None) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries:
            zf.writestr(name, data)
        if symlink is not None:
            info = zipfile.ZipInfo(symlink)
            info.create_system = 3
            info.external_attr = (0o120777 << 16)
            zf.writestr(info, "/etc/passwd")
    return buf.getvalue()


def _extract(payload: bytes, dest: Path) -> list[Path]:
    zpath = dest.parent / "artifact.zip"
    zpath.write_bytes(payload)
    with zipfile.ZipFile(zpath) as zf:
        return extractor.safe_extract_zip(zf, dest)


class SafeExtractZipTest(unittest.TestCase):
    def test_small_normal_archive_extracts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "out"
            payload = _zip_bytes(
                [("meta.json", b'{"status": "success"}'), ("sub/answer.md", b"ok")]
            )
            written = _extract(payload, dest)
            self.assertEqual(len(written), 2)
            self.assertEqual((dest / "meta.json").read_bytes(), b'{"status": "success"}')
            self.assertEqual((dest / "sub" / "answer.md").read_bytes(), b"ok")

    def test_parent_traversal_member_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "out"
            payload = _zip_bytes([("../escape", b"pwn")])
            with self.assertRaises(extractor.ExtractError):
                _extract(payload, dest)
            self.assertFalse((Path(tmp) / "escape").exists())

    def test_absolute_and_backslash_paths_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("/etc/evil", "a\\..\\b", "C:/evil"):
                dest = Path(tmp) / "out"
                payload = _zip_bytes([(name, b"pwn")])
                with self.assertRaises(extractor.ExtractError, msg=name):
                    _extract(payload, dest)

    def test_symlink_member_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "out"
            payload = _zip_bytes([("ok.txt", b"ok")], symlink="link")
            with self.assertRaises(extractor.ExtractError):
                _extract(payload, dest)

    def test_member_over_file_cap_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "out"
            big = b"a" * (extractor.MAX_EXTRACTED_FILE_BYTES + 1)
            payload = _zip_bytes([("big.bin", big)])
            with self.assertRaises(extractor.ExtractError):
                _extract(payload, dest)

    def test_total_over_cap_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "out"
            # Каждый член в пределах per-file капа, но суммарно больше капа.
            chunk = b"b" * (extractor.MAX_EXTRACTED_FILE_BYTES)
            count = extractor.MAX_EXTRACTED_BYTES // len(chunk) + 1
            entries = [(f"f{i}.bin", chunk) for i in range(count)]
            payload = _zip_bytes(entries)
            with self.assertRaises(extractor.ExtractError):
                _extract(payload, dest)

    def test_too_many_members_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "out"
            entries = [
                (f"f{i}.txt", b"x") for i in range(extractor.MAX_EXTRACTED_FILES + 1)
            ]
            payload = _zip_bytes(entries)
            with self.assertRaises(extractor.ExtractError):
                _extract(payload, dest)


class _FakeResponse:
    def __init__(self, body: bytes, content_length: int | None = None) -> None:
        self._body = io.BytesIO(body)
        self.headers = {}
        if content_length is not None:
            self.headers["Content-Length"] = str(content_length)

    def read(self, n: int = -1) -> bytes:
        return self._body.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class DownloadArtifactCapsTest(unittest.TestCase):
    def _download_with(self, response, tmp: Path):
        class _Opener:
            def open(self, req, timeout=None):
                return response

        old_opener = extractor._opener
        extractor._opener = _Opener()
        try:
            client = extractor.GitHubAPI("", api="https://api.example")
            client.list_run_artifacts = lambda repo, run_id: [
                {"id": 1, "name": extractor.ARTIFACT_NAME, "expired": False}
            ]
            return client.download_artifact_named(
                "repo/x", "1", extractor.ARTIFACT_NAME, tmp / "out"
            )
        finally:
            extractor._opener = old_opener

    def test_content_length_over_cap_rejected(self) -> None:
        resp = _FakeResponse(b"", content_length=extractor.MAX_ARTIFACT_ZIP_BYTES + 1)
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(extractor.ExtractError):
            self._download_with(resp, Path(tmp))

    def test_body_over_cap_rejected_without_content_length(self) -> None:
        body = b"z" * (extractor.MAX_ARTIFACT_ZIP_BYTES + 1)
        resp = _FakeResponse(body)
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(extractor.ExtractError):
            self._download_with(resp, Path(tmp))

    def test_valid_artifact_downloaded(self) -> None:
        payload = _zip_bytes([("meta.json", b"{}")])
        resp = _FakeResponse(payload, content_length=len(payload))
        with tempfile.TemporaryDirectory() as tmp:
            dest = self._download_with(resp, Path(tmp))
            self.assertEqual((dest / "meta.json").read_bytes(), b"{}")
            self.assertFalse((dest.parent / "out.staging").exists())

    def test_bad_zip_raises_extract_error(self) -> None:
        resp = _FakeResponse(b"not a zip", content_length=9)
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(extractor.ExtractError):
            self._download_with(resp, Path(tmp))

    def test_corrupted_deflate_raises_extract_error(self) -> None:
        payload = _corrupted_deflate_zip()
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(extractor.ExtractError):
            self._download_with(_FakeResponse(payload, len(payload)), Path(tmp))

    def test_corrupted_deflate_main_reports_error_without_traceback(self) -> None:
        payload = _corrupted_deflate_zip()

        class _RunClient(extractor.GitHubAPI):
            def get_run(self, repo, run_id):
                return {"name": "agent worker", "conclusion": "success"}

            def list_run_artifacts(self, repo, run_id):
                return [
                    {"id": 1, "name": extractor.ARTIFACT_NAME, "expired": False}
                ]

        class _Opener:
            def open(self, req, timeout=None):
                return _FakeResponse(payload, len(payload))

        old_client = extractor.GitHubAPI
        old_opener = extractor._opener
        extractor.GitHubAPI = _RunClient
        extractor._opener = _Opener()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                stderr = io.StringIO()
                with redirect_stderr(stderr):
                    rc = extractor.main(
                        [
                            "--run-id",
                            "1",
                            "--work-repo",
                            "repo/x",
                            "--out",
                            str(Path(tmp) / "draft.json"),
                            "--quarantine",
                            str(Path(tmp) / "quarantine"),
                        ]
                    )
        finally:
            extractor.GitHubAPI = old_client
            extractor._opener = old_opener
        self.assertEqual(rc, 1)
        self.assertIn("error:", stderr.getvalue())
        self.assertNotIn("Traceback", stderr.getvalue())

    def test_staging_removal_error_raises_extract_error(self) -> None:
        payload = _zip_bytes([("meta.json", b"{}")])
        resp = _FakeResponse(payload, len(payload))
        real_rmtree = extractor.shutil.rmtree

        def _boom(path, *args, **kwargs):
            if str(path).endswith(".staging"):
                if kwargs.get("ignore_errors"):
                    return None
                raise OSError("permission denied")
            return real_rmtree(path, *args, **kwargs)

        old_rmtree = extractor.shutil.rmtree
        extractor.shutil.rmtree = _boom
        try:
            with tempfile.TemporaryDirectory() as tmp:
                stale = Path(tmp) / "out.staging"
                stale.mkdir()
                with self.assertRaises(extractor.ExtractError):
                    self._download_with(resp, Path(tmp))
        finally:
            extractor.shutil.rmtree = old_rmtree


def _corrupted_deflate_zip() -> bytes:
    """Валидная zip-сигнатура, но deflate-данные члена испорчены → zlib.error."""
    raw = _zip_bytes([("meta.json", b'{"status": "success"} ' * 20)])
    payload = bytearray(raw)
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        info = zf.getinfo("meta.json")
    start = info.header_offset + 30 + len(info.filename.encode()) + len(info.extra)
    payload[start : start + info.compress_size] = b"\xff" * info.compress_size
    return bytes(payload)


if __name__ == "__main__":
    unittest.main()
