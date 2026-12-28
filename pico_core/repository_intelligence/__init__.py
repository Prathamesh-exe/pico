"""Filesystem-based repository intelligence for Pico."""

from __future__ import annotations

from .freshness_detector import FreshnessDetector
from .index_manager import (
    DocWriteResult,
    RepositoryIndexManager,
    is_generated_markdown,
)
from .manager import RepositoryIntelligenceManager
from .mapper import RepositoryMapper
from .models import (
    FileSignature,
    FreshnessReport,
    IndexValidationError,
    MappingResult,
    ModuleRecord,
    RepositoryIndex,
    RepositoryIntelligenceError,
    RepositoryScan,
    StartupStatus,
)
from .module_detector import DetectionResult, ModuleDetector
from .navigation import ExplorationState
from .scanner import RepositoryScanner

__all__ = [
    "DetectionResult",
    "DocWriteResult",
    "ExplorationState",
    "FileSignature",
    "FreshnessDetector",
    "FreshnessReport",
    "IndexValidationError",
    "MappingResult",
    "ModuleDetector",
    "ModuleRecord",
    "RepositoryIndex",
    "RepositoryIndexManager",
    "RepositoryIntelligenceError",
    "RepositoryIntelligenceManager",
    "RepositoryMapper",
    "RepositoryScan",
    "RepositoryScanner",
    "StartupStatus",
    "is_generated_markdown",
]
