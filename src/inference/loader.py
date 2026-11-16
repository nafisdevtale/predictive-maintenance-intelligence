"""
Artifact Loader for Predictive Maintenance Intelligence System.
Safely resolves local model paths, prevents directory traversal, verifies SHA-256 checksums,
and caches deserialized pipeline objects.
"""

import hashlib
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import joblib

from src.config import PROJECT_ROOT
from src.registry.exceptions import (
    ArtifactIntegrityError,
    ArtifactNotFoundError,
    ArtifactSecurityError,
)


class ArtifactLoader:
    """
    Secure model artifact loading service with SHA-256 integrity validation and memory caching.
    Ensures untrusted or modified files are never deserialized.
    """

    def __init__(self, base_dir: Optional[Path] = None) -> None:
        self.base_dir = (base_dir or PROJECT_ROOT).resolve()
        self._cache: Dict[Tuple[str, str], Any] = {}

    def resolve_path(self, relative_path: str) -> Path:
        """
        Resolves a relative artifact path securely within base_dir.
        Raises ArtifactSecurityError on attempted path traversal.
        """
        target = (self.base_dir / relative_path).resolve()
        try:
            target.relative_to(self.base_dir)
        except ValueError:
            raise ArtifactSecurityError(
                f"Artifact path '{relative_path}' attempts directory traversal outside project root '{self.base_dir}'."
            )
        return target

    def verify_checksum(self, file_path: Path, expected_sha256: str) -> bool:
        """
        Computes SHA-256 digest of file and compares against expected checksum.
        Raises ArtifactIntegrityError if mismatched.
        """
        if not file_path.is_file():
            raise ArtifactNotFoundError(f"Model artifact file not found at '{file_path}'.")

        hasher = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                hasher.update(chunk)
        computed_sha = hasher.hexdigest().lower()

        if computed_sha != expected_sha256.lower():
            raise ArtifactIntegrityError(
                f"Artifact integrity verification failed for '{file_path}'. "
                f"Expected SHA-256 '{expected_sha256}', but computed '{computed_sha}'."
            )
        return True

    def load_artifact(
        self,
        relative_path: str,
        expected_sha256: str,
        force_reload: bool = False,
    ) -> Any:
        """
        Loads and verifies a joblib model artifact.

        Parameters
        ----------
        relative_path : str
            Relative path to model artifact file.
        expected_sha256 : str
            Expected SHA-256 hex digest.
        force_reload : bool, default False
            If True, bypasses cache and re-loads artifact from disk.

        Returns
        -------
        Deserialized model/pipeline object.
        """
        resolved_path = self.resolve_path(relative_path)
        cache_key = (str(resolved_path), expected_sha256.lower())

        if not force_reload and cache_key in self._cache:
            return self._cache[cache_key]

        # Verify integrity before deserializing
        self.verify_checksum(resolved_path, expected_sha256)

        try:
            artifact = joblib.load(resolved_path)
        except Exception as e:
            raise RuntimeError(f"Failed to deserialize artifact from '{resolved_path}': {e}")

        # Basic interface validation
        if not hasattr(artifact, "predict") and not hasattr(artifact, "predict_proba"):
            raise TypeError(
                f"Deserialized artifact from '{resolved_path}' does not implement 'predict' or 'predict_proba'."
            )

        self._cache[cache_key] = artifact
        return artifact

    def clear_cache(self) -> None:
        """Clears all cached model artifacts from memory."""
        self._cache.clear()


# Module-level default loader
_LOADER_INSTANCE: Optional[ArtifactLoader] = None


def get_artifact_loader() -> ArtifactLoader:
    """Returns the singleton instance of ArtifactLoader."""
    global _LOADER_INSTANCE
    if _LOADER_INSTANCE is None:
        _LOADER_INSTANCE = ArtifactLoader()
    return _LOADER_INSTANCE
