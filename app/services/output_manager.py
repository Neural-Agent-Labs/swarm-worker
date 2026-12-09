"""Output file management for generated videos.

Handles scene folder organization, take numbering, and file serving
using the same conventions as the existing ComfyUI service:
``output/scenes/{scene_id}/take_N.mp4``.
"""
from __future__ import annotations

import logging
import re
import shutil
from pathlib import Path

logger = logging.getLogger(__name__)


class OutputManager:
    """Manages output directory structure and file organization."""

    def __init__(self, output_dir: str) -> None:
        self._root = Path(output_dir).resolve()
        self._root.mkdir(parents=True, exist_ok=True)
        self._scenes_dir = self._root / "scenes"
        self._scenes_dir.mkdir(exist_ok=True)
        logger.info("Output directory: %s", self._root)

    @property
    def root(self) -> Path:
        return self._root

    def ensure_scene_dir(self, scene_id: str) -> Path:
        """Create and return the directory for a scene.

        Performs a defense-in-depth path-traversal check even though the
        schema-level pattern validator should have already rejected any
        scene_id containing path separators or dotdot sequences.

        Args:
            scene_id: Unique scene identifier.

        Returns:
            Resolved path to ``output/scenes/{scene_id}/``.

        Raises:
            ValueError: If the resolved path escapes the scenes root.
        """
        scene_dir = (self._scenes_dir / scene_id).resolve()
        try:
            scene_dir.relative_to(self._scenes_dir.resolve())
        except ValueError as exc:
            raise ValueError(
                f"Invalid scene_id {scene_id!r}: path escapes output directory"
            ) from exc
        scene_dir.mkdir(parents=True, exist_ok=True)
        return scene_dir

    def get_next_take_number(self, scene_id: str) -> int:
        """Determine the next take number for a scene.

        Scans existing ``take_N.mp4`` files and returns N+1.

        Args:
            scene_id: Scene identifier.

        Returns:
            The next available take number (starting from 1).
        """
        scene_dir = self._scenes_dir / scene_id
        if not scene_dir.exists():
            return 1

        pattern = re.compile(r"^take_(\d+)\.\w+$")
        max_take = 0
        for entry in scene_dir.iterdir():
            match = pattern.match(entry.name)
            if match:
                take_num = int(match.group(1))
                max_take = max(max_take, take_num)

        return max_take + 1

    def organize_output(
        self,
        source_path: str | Path,
        scene_id: str | None,
        filename: str | None,
    ) -> dict:
        """Move a generated file to the organized output structure.

        If ``scene_id`` is provided, the file goes to
        ``output/scenes/{scene_id}/take_N.mp4``.
        Otherwise it stays in the output root with an optional
        custom filename.

        Args:
            source_path: Path to the source video file.
            scene_id: Optional scene to organize under.
            filename: Optional custom filename (without scene path).

        Returns:
            Dict with ``filename``, ``url``, ``scene_url``, ``take_number``.
        """
        source = Path(source_path)
        if not source.exists():
            raise FileNotFoundError(f"Source file not found: {source}")

        if scene_id:
            scene_dir = self.ensure_scene_dir(scene_id)
            take_number = self.get_next_take_number(scene_id)
            ext = source.suffix or ".mp4"
            dest_name = f"take_{take_number}{ext}"
            dest = scene_dir / dest_name

            shutil.move(str(source), str(dest))
            logger.info("Organized: %s -> %s", source, dest)

            relative = f"scenes/{scene_id}/{dest_name}"
            return {
                "filename": dest_name,
                "url": f"/api/videos/{relative}",
                "scene_url": f"/api/videos/{relative}",
                "take_number": take_number,
            }

        # No scene_id -- put in output root
        if filename:
            dest = self._root / filename
        else:
            dest = self._root / source.name

        if dest != source:
            shutil.move(str(source), str(dest))
            logger.info("Moved: %s -> %s", source, dest)

        return {
            "filename": dest.name,
            "url": f"/api/videos/{dest.name}",
            "scene_url": None,
            "take_number": None,
        }

    def collect_new_files(
        self, before: set[str], after: set[str]
    ) -> list[str]:
        """Find files that appeared between two directory snapshots.

        Args:
            before: Set of filenames before generation.
            after: Set of filenames after generation.

        Returns:
            List of new filenames.
        """
        new_files = sorted(after - before)
        if new_files:
            logger.info("New output files detected: %s", new_files)
        return new_files

    def snapshot_output_dir(self) -> set[str]:
        """Take a snapshot of all files currently in the output root.

        Only scans the immediate root, not scene subdirectories.

        Returns:
            Set of filenames.
        """
        if not self._root.exists():
            return set()
        return {
            entry.name
            for entry in self._root.iterdir()
            if entry.is_file()
        }

    def get_local_path(self, filepath: str) -> Path | None:
        """Resolve a relative video path to an absolute local path.

        Supports both root files (``video.mp4``) and scene paths
        (``scenes/abc/take_1.mp4``).

        Args:
            filepath: Relative path from the output root.

        Returns:
            Resolved absolute path, or None if file does not exist.
        """
        resolved = (self._root / filepath).resolve()

        # Security: make sure resolved path is inside our output root
        try:
            resolved.relative_to(self._root)
        except ValueError:
            logger.warning("Path traversal attempt blocked: %s", filepath)
            return None

        if resolved.exists() and resolved.is_file():
            return resolved
        return None

    def encrypt_and_store(
        self,
        source_path: Path | str,
        scene_id: str,
        key: bytes,
        aad: bytes | None = None,
    ) -> dict:
        """Encrypt source file, store as .enc, delete plaintext original."""
        from app.services.crypto import JobCrypto

        source = Path(source_path)
        scene_dir = self.ensure_scene_dir(scene_id)
        take_number = self.get_next_take_number(scene_id)
        dest_name = f"take_{take_number}.enc"
        dest = scene_dir / dest_name

        JobCrypto.encrypt_file(source, dest, key, aad=aad)
        source.unlink(missing_ok=True)

        relative = dest.relative_to(self._root)
        return {
            "filename": dest_name,
            "url": f"/api/videos/{relative}",
            "take_number": take_number,
            "encrypted": True,
        }

    @staticmethod
    def read_encrypted(enc_path: Path, key: bytes, aad: bytes | None = None) -> bytes:
        """Decrypt .enc file and return plaintext bytes."""
        from app.services.crypto import JobCrypto
        return JobCrypto.decrypt_file(enc_path, key, aad=aad)

    def list_output_files(self) -> list[str]:
        """List all video files in the output tree (recursive).

        Returns:
            List of relative paths from the output root.
        """
        results = []
        for entry in self._root.rglob("*"):
            if entry.is_file() and entry.suffix in (".mp4", ".webm", ".avi", ".mkv", ".gif", ".enc"):
                results.append(str(entry.relative_to(self._root)))
        return sorted(results)
