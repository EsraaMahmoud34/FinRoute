# Experiment outputs

`legacy/` preserves the experiment state previously under `document ingestion module/data/`.
Existing tracked baselines, batches and manifests remain reviewable in Git; local journals and generated output remain ignored.

New experiments belong in a new directory under `runs/`. Never reuse an output directory after changing the source, prompt, model or chunk boundaries. Existing runners retain their previous resume behavior; a common run tracker is not implemented yet.

Absolute batch paths in legacy manifests are rebased in memory when loaded. The historical files themselves are preserved byte-for-byte.
