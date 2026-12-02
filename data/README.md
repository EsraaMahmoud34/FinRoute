# Raw source data

- `docs/<category>/`: original PDFs, without chunking.
- `jsons/<category>/`: complete extracted JSON documents, without chunking.
- Categories: `banking laws`, `Circulars`, `Monetary Policy Committee`, `Regulations Book`.
- Monetary Policy Committee keeps its `Arabic` and `English` subfolders.
- Extracted Circulars figure images sit beside their source JSON files.

There are 31 source JSONs and 19 available PDFs (9 banking laws, 10 monetary-policy statements).
Circulars and Regulations Book PDF folders are empty because no corresponding PDFs were found locally.

Source files are preserved byte-for-byte, including existing extraction and language metadata problems.
`source_paths.json` maps the original source names in saved chunks and experiment manifests to their current JSON locations.
Schema definitions belong in `document ingestion module/schemas/`, not in this raw dataset.
