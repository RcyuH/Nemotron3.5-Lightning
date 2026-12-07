# Nemotron mid-training data pipeline

This package constructs four natural-document subtypes from SWE-rebench V2 metadata and Git objects:

- Issue and pull-request documents.
- Dependency-ordered repository documents.
- Connected multi-file edit documents.
- Byte-verified code-evolution documents.

The final JSONL records contain exactly `id` and `text`. Provenance and UTF-8 byte loss spans are stored separately under `Data/auxiliary/provenance`.

CPU tokenization and offline packing are now available through
`python -m midtraining_data.prep` (or `midtraining-prep`). From `Mid-training`,
`python Code/scripts/prep.py run --config <config.yaml> --num-workers 16`
enables multiprocessing for document tokenization and loss masking. Queue limits
are configurable; packing remains ordered in the parent process. Resume still
operates at completed-source granularity, so partition very large runs explicitly.
Sample failures now default to `sample_error_policy: skip`: they are logged and
recorded in each source's `rejected.jsonl`, while good samples continue through
prep. Set `sample_error_policy: raise` for fail-fast debugging. Infrastructure
errors still abort the run. Missing whole loss-mask sidecars are a specific
recoverable case under `skip`: prep skips the corresponding text shards before
hashing and records them in `rejected_shards.jsonl`; it never trains those texts
without their masks.
Prep progress defaults to `progress: auto`: a Rich bar on terminal stderr or
periodic plain lines in redirected logs. Use `--progress log` and `tail -f` on
your log file to monitor sidecar checks, hashing and sample processing. Manifest
JSON on stdout remains clean.
Packing now reuses the pinned Nemotron first-fit algorithms and carries underfilled
packs across input buffers/files within each source. `packing_min_fill_ratio`
(default 0.95) controls normal emission; `packing_carry_tokens` and
`packing_carry_documents` bound retention. Memory-pressure packs and end-of-source
tails are preserved and reported, never silently dropped. See the packing contract
in `DATA_PREP.md` before changing these limits or restarting an old prep run.
To inspect packed output, open
[`notebooks/inspect_packed_data.ipynb`](notebooks/inspect_packed_data.ipynb): choose a
shard or folder, sample a random pack and view text with red masked targets and
green supervised targets. The notebook checks boundaries, padding, token/mask
hashes and packing counts; it runs offline with a local tokenizer.
See
[DATA_PREP.md](DATA_PREP.md) for raw replay, complete agent trajectories,
`text + auxiliary` inputs, the Build/CI character-span adapter, Bridge-compatible
Parquet, validation, and source-level resume. Example configs:
`configs/prep-pilot.yaml` (8K) and `configs/prep-pilot-256k.yaml` (256K).
Training integration remains a separate next step; the existing v0.1 corpus and
its production-quality follow-up plan are unchanged by data prep.

Build/CI logs with `text` and `masked_spans` are supported using
`format: build_ci_logs` and `log_loss_policy: masked_spans`. Pairs `[start, end)`
are Unicode character ranges excluded from loss; all remaining text is trainable.
No auxiliary sidecar is required. See `configs/prep-build-ci.yaml` for an offline
example and `DATA_PREP.md` for Unicode, validation and EOS semantics.

For `masked_text`, `root_pairs` combines multiple final/auxiliary trees in one
source, sharing packing buffers and one source weight. See
[`configs/prep-multi-root.example.yaml`](configs/prep-multi-root.example.yaml)
and the mapping rules in `DATA_PREP.md`. The existing single `final_root` /
`auxiliary_root` syntax remains supported; IDs must be unique across the source.

## Length reports and mechanical splitting

The generated final JSONL can be measured without changing it. For a quick
estimate, omit `--tokenizer`; for a context-limit decision, always pass the
same fast tokenizer used by preparation:

```bash
source /Users/rcyuh/code/base_venv/bin/activate
pip install -e '.[analysis]'
python scripts/visualize_lengths.py \
  --input ../Data/final_data \
  --tokenizer nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Base-BF16 \
  --output-dir ../Data/reports/lengths-v01 \
  --threshold 256000
```

The reader accepts canonical one-line JSONL and the legacy pretty-printed
single-object shards present in parts of v0.1. This writes `summary.json`,
per-sample `sample_lengths.jsonl`, and a
paper-style log-scale `length_histogram.png`. The tokenizer is called without
special tokens, so the count is comparable to the prep pipeline's raw text
count. If `--tokenizer` is omitted, the report labels its estimate as
`ceil(utf8_bytes / 4)` (or `--estimator words`) and must not be treated as an
exact context check.

To produce a separate tree using the default semantic strategy:

```bash
python scripts/split_samples.py \
  --input ../Data/final_data \
  --output-dir ../Data/split-256k-v01 \
  --auxiliary-dir ../Data/auxiliary/provenance \
  --auxiliary-output-dir ../Data/split-256k-v01/auxiliary \
  --tokenizer nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Base-BF16 \
  --threshold-length 256000
```

The semantic splitter uses auxiliary structural spans and never cuts through a
file, Issue/PR section, multi-file change, or commit.
It projects `loss_spans` into matching auxiliary output and writes
`split_manifest.jsonl` plus `split_report.json`. If one indivisible
file/section/commit exceeds the limit, it reports the sample as unsplittable
instead of cutting through it. The original files are never modified.

The old tokenizer-boundary fallback is explicit and has no provenance support:
add `--strategy generic` only when a mechanical last resort is acceptable.
Legacy v0.1 repository sidecars that predate `component_ranges` are reported in
`repository_component_metadata_missing` and are split only at file boundaries;
newly generated repository documents carry the paper-faithful component ranges.

## External SWE sources

`scripts/ingest_external_sources.py` normalizes three additional source families
into the same metadata contract consumed by the clone/build pipeline:

- SWE-Gym Raw (streamed from `SWE-Gym/SWE-Gym-Raw`);
- Transformers PR and PReQual PR/review data;
- GH Archive PullRequestEvent rows enriched with the GitHub PR API.

The downloader is deliberately bounded and resumable. It writes source metadata
under `Data/external/metadata`; raw caches are under `Data/external/raw` and can
be deleted after the metadata and generated corpus have been backed up. GH
Archive is streamed one hour at a time and requires an available archive hour;
an unavailable hour is recorded as zero rows rather than treated as a complete
corpus. `configs/external-pilot.yaml` runs the resulting rows through all three
document families (Issue/PR, Repository, and Diff) in a separate output tree.

Example pilot:

```bash
python scripts/ingest_external_sources.py \
  --output-dir ../Data/external/metadata \
  --raw-dir ../Data/external/raw \
  --swe-gym-limit 100 --transformers-limit 100 --preequal-limit 25
python scripts/run_full.py --config configs/external-pilot.yaml --workers 2
```

## Environment

The current workspace can use the existing environment:

```bash
source /Users/rcyuh/code/base_venv/bin/activate
python -m pip install -e /Users/rcyuh/code/VAI/Nemotron3.5-Lightning/Mid-training/Code
# Add the external-source dependencies for the downloader:
python -m pip install -e '/Users/rcyuh/code/VAI/Nemotron3.5-Lightning/Mid-training/Code[external]'
```

Installation is optional while developing; commands can also use `PYTHONPATH=src python -m midtraining_data.cli` from this directory.

## Commands

All commands use a YAML config. The checked-in pilot config is limited to 25 repositories and 20 tasks per repository.

```bash
midtraining-data show-config -c configs/pilot.yaml
midtraining-data audit -c configs/pilot.yaml
midtraining-data plan -c configs/pilot.yaml
midtraining-data run -c configs/pilot.yaml
midtraining-data validate -c configs/pilot.yaml
midtraining-data report -c configs/pilot.yaml
```

`audit` and `plan` do not clone repositories. `run` clones one repository at a time, performs every Git-dependent validation before publishing, writes per-repository JSONL shards atomically, records state, and removes the owned clone. A failed job records diagnostics and also attempts owned-clone cleanup.

`plan` streams the metadata into a temporary SQLite database and atomically
replaces the previous index only after a successful build. An interrupted
rebuild therefore leaves the last usable index intact.

## Optional LLM judge

The default `metadata_only` pipeline is deterministic and does not call an
LLM. To enable the cached, judge-only OpenAI-compatible path, set
`llm.enabled: true`, `llm.endpoint`, and `llm.model` in a config, then export
the environment variable named by `llm.api_key_environment_variable`
(`LLM_API_KEY` by default). LLM output can accept or reject an Issue–PR
document; it never rewrites source code, patches, or source prose.

## Post-generation Issue–PR judging

`midtraining-data judge-existing` evaluates existing Issue–PR documents without
Git, metadata re-ingestion, or source-corpus changes. It reads only the `issue_pr`
shards under the selected config's `final_data` and their matching provenance.
Unlike the inline judge, it sends the complete document (including available
before-code context and submitted changes). Results can differ from inline judging.

For a self-hosted vLLM judge, pass only URL and model name as provider settings:

```bash
/Users/rcyuh/code/base_venv/bin/midtraining-data judge-existing \
  -c configs/full-v0.1.yaml \
  --judge-url http://localhost:8000 \
  --model-name my-judge \
  --output ../Data/judged/full-v0.1 \
  --limit 50
```

`--judge-url` accepts the server root, a base URL ending in `/v1`, or the full
`/v1/chat/completions` endpoint. `--model-name` (alias `--model_name`) must match
the model name exposed by your server. Direct URL/model mode sends no
Authorization header and does not read `LLM_API_KEY`. The server must accept
unauthenticated chat-completions requests and support the system/user messages
used by the judge. This follows the [vLLM chat API](https://docs.vllm.ai/en/latest/serving/online_serving/openai_compatible_server/).

Add `--dry-run` to preview without calling the server, and remove `--limit 50`
for all available documents. Optional `--max-input-characters` overrides the
default 120,000-character document limit (also supported with a config file).
Provider details are separate from the source-data config and output path.

Alternatively, use `configs/judge-existing.example.yaml` as the separate provider config.
For real judging, set `enabled: true`, the full chat-completions endpoint URL,
and model. Supply credentials via `LLM_API_KEY` (or the configured environment
variable). **Do not enable the inline judge in full-v0.1.yaml for this command.**
The file-based provider config and the direct URL/model options are mutually exclusive.
No provider call has been made as part of implementing this feature.

From the Code directory, preview up to 50 existing samples without API calls or
writing output (the example config may remain disabled):

```bash
/Users/rcyuh/code/base_venv/bin/midtraining-data judge-existing \
  -c configs/full-v0.1.yaml \
  --judge-config configs/judge-existing.example.yaml \
  --output ../Data/judged/full-v0.1 \
  --limit 50 --dry-run
```

After configuring the provider, use the same command without `--dry-run` for a
small real trial. Remove `--limit 50` to evaluate all available Issue–PR samples.
Running this command sends document text to the configured provider and may incur
fees. Prefer running after generation is finished: the command snapshots the
shard list at startup and does not follow new shards. A missing or mismatched
sidecar aborts export rather than accepting unverified input.

Only `clean` verdicts are exported. Other verdicts remain in `judgments.jsonl`
for inspection. Documents exceeding `max_input_characters` are marked
`needs_review` without a provider call; no text is silently truncated. This
character limit applies to document text, not the entire HTTP payload or exact
tokenizer context length. Configure it for your model's context budget.

Output layout:

```text
Data/judged/full-v0.1/
  cache/                         successful results and oversize decisions
  latest.json                    pointer/report for the latest published export
  exports/<run-id>/
    final_data/issue_pr/part-judged.jsonl
    auxiliary/provenance/issue_pr/part-judged.jsonl
    judgments.jsonl              all decisions, including needs_review/errors
    report.json                  counts and export validation
```

The cache key includes sample ID, text checksum, model, endpoint, prompt version
and content, input limit, and generation settings. Re-running with the same
output directory reuses successful decisions and retries errors. A larger input
limit invalidates prior oversize decisions. Transport errors, HTTP 429 and 5xx
receive up to three attempts; malformed answers are recorded as errors and never
accepted. Provider exception bodies are not persisted. A completed run with any
errors returns exit code 1 while preserving its filtered export and decisions.

Each export is published as a new directory only after validation; interrupted
exports remain hidden `.pending-*` directories, and successful judgments already
cached are reusable. Do not concatenate exports from repeated runs: they contain
overlapping samples. Original `id`, `text`, provenance fields and loss spans are
preserved; only an `attributes.post_judge` entry is added to exported sidecars.
Repository and Diff outputs are not copied or changed.

## Verified pilot results

The checked-in pilot configuration was run end-to-end on 2026-12-01. This is a
functional validation run, not an attempt to reach the target corpus volume.

| Result | Value |
| --- | ---: |
| Repositories selected | 25 |
| Repositories producing data | 20 |
| Repositories skipped by license policy | 5 |
| Repository-level failures | 0 |
| Final records | 351 |
| Issue–PR records | 246 |
| Repository records | 13 |
| Connected multi-file diff records | 35 |
| Code-evolution records | 57 |
| Approximate words | 5,245,432 |
| Wall time | 1,990 seconds |
| Final JSONL size | about 60 MB |
| Clone directory after completion | 0 bytes |

`validate` passed all 351 records with no duplicate IDs, malformed `id/text`
records, checksum mismatch, missing provenance, or invalid UTF-8 byte loss
span. The durable reports are in `Data/reports/`; the full rejection breakdown
for the pilot is in `latest-run.json`.

## Safety and reproducibility

### Full v0.1 run decision — 2026-12-01

The user approved running the complete 3,819-repository index with **v0.1 as
implemented**. Finish the production roadmap in a later version; do not gate
this run on GitHub enrichment, fork-family exclusions, additional dependency
resolvers, multiple snapshots, history cutoffs, or Vietnamese augmentation.

`configs/full-v0.1.yaml` removes both the repository cap and the per-repository
task cap. Existing license, conflict, benchmark, document-size, graph and
history filters still apply; 3,819 selected repositories does not mean 3,819
repositories will produce documents. LLM judging remains disabled.

Full-run output lives in `Data/final_data/full-v0.1`, with sidecars in
`Data/auxiliary/full-v0.1/provenance`. The original pilot output remains in its
previous directories. **Do not recursively combine the parent `final_data`
directory for training:** it contains both pilot and full-run data. Use the
full config for validation and reporting. Shared repository states retain
history; different config fingerprints cause pilot jobs to rebuild for this run.

Start or resume from the Code directory:

```bash
/Users/rcyuh/code/base_venv/bin/python -u scripts/run_full.py --config configs/full-v0.1.yaml
```

The driver holds an OS lock, logs each repository, persists aggregate progress,
and validates/reports the corpus after the sweep. A resumed run reuses matching
completed/skipped states and retries failed or interrupted work. Do not run
the pilot, direct CLI `run`, or index rebuild concurrently with this driver.
The driver stops before starting the next repository if free disk falls below
15 GiB; v0.1 also checks free disk at task boundaries. This is a periodic check,
not a hard bound on disk consumed by an individual Git command or output write.

Run files are under `Data/reports/full-v0.1`: `run.log`, `progress.json`,
`full-run.json`, and, after the sweep, `validation.json` and `corpus-report.json`.
`latest-run.json` is the most recent individual repository invocation; use
`full-run.json` for the aggregate. Rejection counts describe work performed in
the current invocation; resumed cached jobs do not replay their old rejections.
A background process survives a chat/account change, but does not automatically
restart after logout/reboot and cannot progress while the computer is asleep.

### v0.1 runtime optimization — 2026-12-02

The user approved optimizing runtime and resuming the same full run. Document
builders, selection rules, serializer version, config and job fingerprints are
unchanged, so completed repositories remain reusable. Production features
listed above are still deferred to a later version.

- Before patch application, enumerate missing objects in the base **tree**,
  without traversing its full history, and fetch them in batches of up to 256
  object IDs. This avoids per-object lazy network fetches in apply/write-tree.
  Graph/history blob reads also prefetch their requested missing blobs in batches.
  The implementation works with the installed Apple Git 2.39.5. Blobs needed
  for index validation are hydrated on disk without loading them all into RAM;
  download/disk usage can rise earlier within a task.
- Add the covering SQLite index `(task_key, priority, record_id)` to both new
  indexes and existing databases. The full driver performs the idempotent
  migration under its run lock; the metadata database is not rebuilt.
- Keep one active worker and the existing disk threshold. No task/history
  sampling caps were introduced to obtain the speedup.

Verification: 23 tests passed, including partial-clone versus complete-repository
equality for all four document subtypes (text, IDs, provenance and loss spans).
On one real task from `100phlecs/tailwind_formatter`, using two fresh clones,
apply/graph/Issue–PR construction took 3.02 s with legacy fetching and 1.30 s
with bulk fetching; document hash including spans, resulting tree and graph
edges matched. This small sequential benchmark does not establish a corpus-wide
speedup. Twenty-record selection queries for three repositories fell from
273–516 ms to 0.58–2.24 ms with identical selected IDs; cache effects were not
isolated. Evidence: `Data/reports/full-v0.1/optimization-git-benchmark.json` and
`optimization-sql-benchmark.json`.

### Parallel execution on this Mac — 2026-12-03

The user approved concurrent repository processing on the current 16 GiB Mac
before moving to a server. This supersedes the earlier one-active-worker runtime
decision, without changing v0.1 document construction or the deferred production
roadmap. The full config remains unchanged: `active_repositories: 1` is still
the per-worker setting. Supervisor concurrency is selected by `--workers`, which
is outside the content/job fingerprint, so existing completed jobs are reusable.

```bash
/Users/rcyuh/code/base_venv/bin/python -u scripts/run_full.py \
  --config configs/full-v0.1.yaml --workers 2 \
  --worker-memory-gib 4 --repo-timeout-seconds 7200
```

Each worker is a fresh process for exactly one repository, owns its clone and
shards, and exits after completion. The supervisor dispatches each repository
once and exclusively writes aggregate reports under its OS lock. Workers write
separate result/log files under `Data/reports/full-v0.1/workers/<session>/`;
they do not write shared `latest-run.json`. Do not run direct CLI jobs against
the same state/clone directories concurrently with the supervisor.

The supervisor checks the RSS of each worker plus its subprocesses approximately
every two seconds. A worker exceeding 4 GiB or its two-hour repository deadline
is terminated with its Git process group, recorded as failed, and its owned
clone is cleaned; other jobs continue. These are sampled safeguards, not hard
OS memory limits. Such failures must be retried with appropriate resources;
they are not accepted as completed data. A fresh process releases its in-memory
blob/graph/document caches at the end of every repository; within a repository
those caches are not yet individually bounded.

If free disk drops below the existing 15 GiB floor, active jobs are stopped and
the sweep exits as `stopped_disk_limit`. Concurrent Git operations may briefly
exceed the threshold between checks. Operator SIGTERM/SIGINT stops all active
worker groups and preserves their owned clones for resume. A forced kill of the
supervisor cannot perform this cleanup; inspect worker PIDs before restarting.

`progress.json` has a two-second heartbeat, `active_repositories` with worker
PIDs/RSS/elapsed time, `resumed_repositories` and `completed_this_run`. The latter
counts finished attempts including failures. Aggregate `full-run.json` updates
on job transitions, not every heartbeat. Resume checks the same legacy
fingerprint using lightweight metadata identities and verifies output files
exist, without loading every patch or spawning workers for completed jobs.

Integration tests compare serial and two-worker `id/text` plus complete
provenance/loss spans, verify cached resume leaves output mtimes unchanged,
check memory-limit cleanup, and verify one repository failure does not stop the
other worker. Throughput still depends on GitHub/network and repository size;
two workers do not imply a measured 2x corpus speedup. General server path
relocation remains follow-up work; the Modal handoff below uses a disjoint work
manifest rather than rewriting existing fingerprints.

Keep the laptop lid open while running: `caffeinate -i` prevents idle sleep but
did not prevent the observed clamshell sleeps. A server migration should copy
metadata, output, sidecars and state together, with path/fingerprint migration
handled before resume rather than simply changing paths in this config.

- Dataset revisions are pinned in `configs/pilot.yaml`.
- Git commands never execute repository hooks, builds, tests, or dependency installation.
- Clone cleanup requires an ownership marker and an exact child of `Data/cloned_repo`.
- LLM judging is disabled in the current config; deterministic reconstruction does not require a provider.
- The checked-in SWE-bench Verified exclusion manifest comes from revision
  `c104f840cc67f8b6eec6f759ebc8b2693d585d4a` and excludes exact repository
  names. Fork-family discovery still requires GitHub enrichment before a
  production decontamination claim.
- `github.enrichment_mode: metadata_only` is the implemented v0.1 path. GitHub
  issue/review enrichment, multiple repository snapshots, and `history_cutoff`
  enforcement remain follow-up work; the loader rejects `github_enriched`
  rather than silently ignoring it.
- Natural-language labels are heuristic. The pilot happened to contain English
  Issue–PR prose; Vietnamese remains a preferred language but requires source
  coverage or a separately designed augmentation policy.

See [`../DATA_GENERATION_PLAN.md`](../DATA_GENERATION_PLAN.md) for the complete specification and known limitations.

## Modal CPU pilot (2026-12-03)

The user authorized using their existing ~$30 Modal credit for this v0.1 run.
Do not treat that credit as an automatic billing cap. Start with a bounded
one-hour pilot; do not silently schedule repeated runs or spend the full credit.
Production data quality/features remain deferred to the next version.

`scripts/modal_run.py` defines one Function with four physical CPU cores and
16 GiB RAM, with both requests and hard limits set to those values. It runs four
repository workers (3.5 GiB RSS watchdog each), no retries, no warm containers,
and a 4,200-second provider timeout. The application stops after at most 3,600
seconds plus initialization/cleanup overhead. At the reviewed base rates
($0.0000131/core/s and $0.00000222/GiB/s), the allocation is about $0.317/hour,
or $0.37 for the provider timeout, excluding image build/storage/egress.
Check current workspace billing and budgets before extending the run.

Completed local shards stay in `Data/final_data/full-v0.1` with their existing
sidecars. The handoff verifies their checksums and records them in a baseline
manifest. Only the remaining repository keys and compressed metadata SQLite
index go to the dedicated v2 Volume `nemotron-midtraining-v01-20261203`.
Cloud output goes to `/data/final_data/full-v0.1-modal`; sidecars/state/reports
are on the same Volume and explicitly committed every minute and at shutdown.
Clones and the working metadata SQLite database use ephemeral `/tmp` storage.
Completed clones are deleted as before. Interrupted repositories may be redone;
only completed, committed shards qualify for resume.

Handoff procedure (run from `Code`, using the configured Python environment):

1. Gracefully stop the local supervisor and verify its worker groups exited.
2. Run `python scripts/prepare_modal.py --config configs/full-v0.1.yaml --destination ../Data/modal-transfer/NEW_UNIQUE_BUNDLE`.
3. Run `python scripts/upload_modal.py ../Data/modal-transfer/NEW_UNIQUE_BUNDLE`.
4. Run `modal run --detach scripts/modal_run.py --seconds 3600`, or deploy the
   module and spawn its `run_batch` Function. Record the app/function-call ID.
5. Inspect `reports/progress.json`, `reports/full-run.json`, and
   `reports/cloud-run.json` on the Volume. A detached/spawned cloud call survives
   laptop disconnection; it stops at the configured budget of runtime.

Do not run the local supervisor on the full repository set after the cloud
handoff: it would overlap cloud work. If local processing resumes before upload,
regenerate the baseline; the uploader rejects a stale pending list. Upload does
not overwrite an existing cloud bundle. Subsequent cloud calls reuse the same
bundle and skip their own completed repositories.

Download cloud shards and sidecars into a separate local directory before
combining them with the frozen local baseline. Validate both sets, compare
repository ownership against the manifest, and check duplicate sample IDs.
Do not recursively include pilot outputs. Local-only and cloud-only reports do
not individually represent the combined corpus. An automated merge/download
command is not implemented yet.

The first deployment attempt used the old `phungquanghuy-hq8` profile and was
rejected with `Workspace ... is paused`. On 2026-12-03 the operator switched to
the `duytungihb` profile; read-only profile, workspace-settings, and billing
checks succeeded. The current app deployed successfully at
`https://modal.com/apps/duytungihb/main/deployed/nemotron-midtraining-v01`.
The one-hour pilot was launched on 2026-12-03 as detached app
`nemotron-midtraining-pilot-20261203` (run URL:
`https://modal.com/apps/duytungihb/main/ap-WhDhITYGIo9AOiAs4oPqAp`). Local
processing was stopped cleanly at 524 completed repositories and 3,295 pending
repositories. The pilot uses the fresh handoff bundle
`Data/modal-transfer/modal-transfer-20261203-113037`; its 1.4 GiB metadata
archive was uploaded as 15 independently retryable parts because one-shot
upload lost its connection. The Modal runner reassembles those parts and checks
the original SHA-256 before reading SQLite. At launch, four workers were active;
the first logs showed completed repositories with zero failures. Checkpoints and
cloud output are committed to the Volume. Local tests passed (28 tests),
including disjoint handoff selection and rejection of a corrupted baseline.

The stopped pilot was downloaded back to
`Data/cloud_download/modal-pilot-20261203-113037/`. Its `final_data`,
`auxiliary/full-v0.1-modal`, `state/repositories`, and `reports` trees are
separate from the local baseline. A post-download validation passed with
`valid=true` and 8,719 records; one truncated Issue/PR JSONL file was detected
and redownloaded before validation. The remote `state/metadata.sqlite3` is a
symlink to the container's ephemeral working SQLite file, so the canonical local
metadata index remains `Data/state/metadata.sqlite3`. Do not merge this cloud
shard into `Data/final_data` until duplicate IDs and the two recorded failed
repositories have been handled. The interrupted `full-run.json` aggregate says
8,668 documents while the post-download validator sees 8,719 unique records;
this 51-record reporting discrepancy must be reconciled before using aggregate
counts for a production corpus report.

A second detached resume was launched after the download on 2026-12-03. App:
`nemotron-midtraining-pilot-20261203-2`, call
`fc-01M8XDSR7KEY89G8ZSQNYW3AM7`, with the same four-core/16-GiB allocation and
one-hour limit. Its startup checkpoint reported `235 cached; 3060 queued`, so
the first pilot's completed/skipped repositories are being resumed from the
Volume state rather than processed again. The local supervisor remains stopped
while this cloud run is active.

An automatic coordinator is now running from
`scripts/modal_autorun.py` (controller PID recorded in
`Data/reports/modal-autorun-pid.json`). It waits for each one-hour detached
call, incrementally downloads new final-data/provenance/state/report files into
`Data/cloud_download/modal-pilot-20261203-113037`, validates the cumulative
tree, checks billing, and launches the next resume call on the same Volume. It
does not merge into the local baseline. The controller uses the user's stated
$30 credit ceiling, reserves $0.60 for the next call, and stops when billing
cannot be read, any billed cost becomes nonzero, or the estimated non-volume
usage reaches the ceiling. `caffeinate -i` is attached to the controller; keep
the laptop lid open for unattended cycles.

## Concurrent local bottom-up partition (2026-12-03)

To use the local CPU while preserving disjoint ownership, the original 3,295
cloud-pending keys were partitioned after the second cloud cycle: the last 500
keys in reverse order are assigned to local processing, and the remaining
2,795 keys are assigned to Modal. The local list has zero case-insensitive
overlap with the 524-repository local baseline and with all 599 repository
states observed on the Volume. The partition evidence is in
`Data/reports/local-bottom-20261203-151000/partition.json`.

The local bottom-up run uses two workers and the normal local output/state tree;
its log and PID are in that same directory. Modal receives the disjoint list as
`/data/input/pending-cloud.json`; `modal_run.py` validates the original handoff
bundle and selects this cloud-specific list when present. The cloud controller
was restarted only after the partition file was uploaded and the runner was
redeployed. Do not restore the original `/input/pending.json` while both runs
are active.


## Mid-training launcher — 2026-12-05

Use `python -m midtraining_data.training.budget --manifest PATH --batch-size 64
--target-tokens 31.5B` to size iterations from packed source statistics. Supports
JSON and JSONL source summaries, training-weight overrides, an expected epoch cap
(`--max-epochs`), and per-source exposure/coverage reports. See
[TRAINING.md](TRAINING.md#tính-iteration-và-epoch-từ-manifest-sau-packing) for the
input schema and commands. This CPU-only planner uses the training sampler's
input-token weighting and does not require model weights or tokenizer files.

Training code is now in `src/midtraining_data/training/`. See [TRAINING.md](TRAINING.md)
for Base initialization, mixed packed datasets, loss masks, optional frozen MoE routers
(including MTP and expert-bias updates), checkpoint/resume, and multi-node launch instructions.
The user plans B200 on approximately 10 nodes and will size parallelism themselves.
`configs/train-midtraining.yaml` is a reference pointing to small pilot data, not a
production corpus or a validated hardware sizing. GPU integration remains to be tested.

Training also writes `output/source-progress.json` and the append-only
`output/source-progress.jsonl`. These files show per-source samples, estimated tokens
and equivalent epochs. They are rebuilt from the deterministic global sample cursor on
resume; a crash can replay only the work after the latest durable checkpoint. See
[TRAINING.md](TRAINING.md#theo-dõi-source-và-resume-không-trùng) for the exact semantics.

The launcher explicitly prefers the adjacent custom `Megatron-Bridge` checkout and
fails if Python resolves another copy. Set `MEGATRON_BRIDGE_DIR` to the shared path on
the cluster before running `scripts/train.sh`.

Training startup uses metadata checks only, on every rank. Full corpus validation
belongs to the standalone `plan` / prep validation step; `run` never scans all
shards or recursively checks file inventory before NCCL. Bridge owns distributed
setup, tokenizer creation, training, loss, optimizer and checkpoint/resume. Router
freezing now uses the existing Bridge hook directly. Nonfinite-check precedence
is handled by Bridge config finalization. See TRAINING.md for the integration boundary.

The reference training YAML is intentionally a minimal override config. `python -m
midtraining_data.training export-config --config INPUT --output NEW` expands every
supported launcher setting and its defaults into a separate YAML. `skip_nonfinite_loss_and_grad: true` enables the
existing Bridge global-batch rejection guard for invalid losses/gradient norms; it
is false by default. See TRAINING.md for precedence over fatal NaN checks.
