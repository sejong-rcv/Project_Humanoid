---
name: graphify
description: "Build, update, export, or query a persistent Graphify knowledge graph when that workflow is requested."
---

# Graphify knowledge graphs

Use this for a requested persistent graph build, update, query, or export. Ordinary code navigation can inspect source directly; the presence of `graphify-out/` does not require using this workflow.

| Request | Read |
|---|---|
| Help or supported command examples | [usage.md](usage.md) |
| New build or full rebuild | [build-pipeline.md](references/build-pipeline.md) |
| Incremental update or clustering only | [update.md](references/update.md) |
| Query, path, or explanation from an existing graph | [query.md](references/query.md) |
| GitHub inputs or multiple corpora | [github-and-merge.md](references/github-and-merge.md) |
| Audio/video transcription | [transcribe.md](references/transcribe.md) |
| Wiki, database, SVG, GraphML, or other export | [exports.md](references/exports.md) |
| Add URL content or watch a folder | [add-watch.md](references/add-watch.md) |
| Requested commit-hook or AGENTS integration | [hooks.md](references/hooks.md) |

For help only, show the requested usage and stop without building. For queries, use the requested graph and inspect its source coverage/freshness; do not rebuild just to answer a question. Resolve the installed `graphify` runtime and output root before commands. A saved interpreter path must still point to the intended environment.

Keep graph evidence distinct: EXTRACTED, INFERRED, and AMBIGUOUS edges have different confidence. Cite source locations and preserve IDs, node/edge schemas, incremental hashes, and failed-file coverage. For semantic extraction only, read [extraction-spec.md](references/extraction-spec.md).

Scope inputs and outputs to the request. Existing API keys do not authorize transferring documents to another provider. Database pushes, persistent hooks/watchers, and external mutations require their actual task authorization. Preserve original inputs and important outputs during cleanup.

Validate requested graph artifacts and report missing coverage, warnings, and measured usage when available. Resolve introduced extraction or assembly failures instead of declaring a partial graph complete. The reference pipeline's corpus and visualization sizes are resource cues, not automatic requests to narrow an explicitly authorized corpus.
