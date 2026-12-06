"""Register existing implementations without importing model backends eagerly.

Entries keep their existing native signatures. In particular late chunking is a
joint encoding/pooling pipeline, rather than a text-only splitter.
"""
from importlib import import_module

_COMPONENTS = {
    "chunker": {
        "fixed": "finroute.chunking.chunking:make_chunks",
        "structure_aware": "finroute.chunking.master:chunk",
        "recursive": "finroute.chunking.chunking_strategies:recursive_chunks",
        "sentence": "finroute.chunking.chunking_strategies:sentence_chunks",
        "fixed_character": "finroute.chunking.chunking_strategies:fixed_character_chunks",
        "late_chunking": "finroute.chunking.late_chunking:run_pipeline",
    },
    "embedder": {"bge_m3": "finroute.embeddings.bge_m3:Embedder"},
    "retriever": {},
    "router": {},
}


def register(kind: str, name: str):
    if kind not in _COMPONENTS:
        raise ValueError(f"Unknown component kind: {kind}")

    def decorator(component):
        existing = _COMPONENTS[kind].get(name)
        target = f"{component.__module__}:{component.__name__}"
        if existing is not None and existing != target and existing is not component:
            raise ValueError(f"Component already registered: {kind}/{name}")
        _COMPONENTS[kind][name] = component
        return component

    return decorator


def registered(kind: str) -> tuple[str, ...]:
    return tuple(_COMPONENTS[kind])


def get(kind: str, name: str):
    component = _COMPONENTS[kind][name]
    if isinstance(component, str):
        module, attribute = component.split(":")
        component = getattr(import_module(module), attribute)
    return component
