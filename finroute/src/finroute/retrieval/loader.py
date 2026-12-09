"""Dynamic path-based loader for swappable FinRoute retriever modules."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import sys
from pathlib import Path
from typing import Any

from finroute.core.config import PROJECT_ROOT


def resolve_retriever_path(file_path: str | Path) -> Path:
    """Resolve a retriever Python file path relative to cwd or PROJECT_ROOT."""
    candidate = Path(file_path)
    if candidate.is_file():
        return candidate.resolve()
    from_root = PROJECT_ROOT / candidate
    if from_root.is_file():
        return from_root.resolve()
    raise FileNotFoundError(f"Retriever file not found: {file_path}")


def load_retriever_class_from_path(
    file_path: str | Path,
    *,
    class_name: str = "DenseRetriever",
) -> type:
    """Load a retriever class directly from a Python file path.

    Example:
        cls = load_retriever_class_from_path("src/finroute/retrieval/dot/dense.py")
    """
    resolved = resolve_retriever_path(file_path)
    src_root = (PROJECT_ROOT / "src").resolve()

    # Reuse canonical package module when the path lives under src/
    try:
        rel = resolved.relative_to(src_root)
        dotted = ".".join(rel.with_suffix("").parts)
        module = importlib.import_module(dotted)
    except ValueError:
        digest = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:10]
        module_name = f"finroute_dynamic_retriever_{resolved.parent.name}_{digest}"
        module = sys.modules.get(module_name)
        if module is None:
            spec = importlib.util.spec_from_file_location(module_name, resolved)
            if spec is None or spec.loader is None:
                raise ImportError(f"Cannot load retriever module from path: {resolved}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)

    if not hasattr(module, class_name):
        raise AttributeError(f"Module {resolved} does not export {class_name!r}")
    return getattr(module, class_name)


def load_retriever_from_path(
    file_path: str | Path,
    *,
    class_name: str = "DenseRetriever",
    cfg: dict[str, Any] | None = None,
    **kwargs: Any,
) -> Any:
    """Load and instantiate a retriever from a Python file path."""
    cls = load_retriever_class_from_path(file_path, class_name=class_name)
    if cfg is not None and hasattr(cls, "from_config"):
        return cls.from_config(cfg, **kwargs)
    return cls(**kwargs)
