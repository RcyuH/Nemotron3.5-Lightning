# Mid-training data prep and packing

This CPU-only pipeline converts heterogeneous documents into tokenized, packed
Parquet for the **checked-in Megatron-Bridge packed dataset contract**. It does
not start training, import model weights, or launch Modal jobs.

The implementation is in `src/midtraining_data/prep`. Existing corpus generation
and its `final_data`/`auxiliary` files are not modified.

## Quick start

From `Mid-training/Code`, using the existing environment:

```bash
export PYTHONPATH="$PWD/src"
PYTHON=/Users/rcyuh/code/base_venv/bin/python

# 32 input records per enabled source; explicitly drops oversized documents.
$PYTHON -m midtraining_data.prep run --config configs/prep-pilot.yaml
$PYTHON -m midtraining_data.prep validate --output ../Data/prepared/pilot-8k-v1
$PYTHON -m midtraining_data.prep inspect \
  --output ../Data/prepared/pilot-8k-v1 --source issue_pr --max-tokens 300

# Reuse completed sources only if config, inputs, tokenizer and implementation match.
$PYTHON -m midtraining_data.prep run --config configs/prep-pilot.yaml --resume
```

Alternatively install this project with the `tokenizer` extra; the entry point is
`midtraining-prep`. Transformers is optional for corpus generation, but required
for this preparation pipeline. No CUDA or PyTorch dependency is required for prep.

`configs/prep-pilot-256k.yaml` prepares 16 records per enabled source at 262,144
model slots, with CP2/TP2/SP alignment. Those settings only control data padding;
they do not launch GPUs or establish a validated 256K training topology.

The sample configs deliberately limit data. For a full run, copy a config, change
the output directory, remove `max_records`, and choose source weights, sequence
length and oversize policy explicitly. Source paths and local tokenizer/template
paths resolve relative to the YAML file. Inputs must be completed immutable shards.
Use `allow_empty: false` for real runs; the 8K inspection pilot allows empty sources
because repository documents can all exceed 8K.

## Multiprocessing on an offline CPU server

Set these **top-level** YAML fields; no additional dependencies are needed:

```yaml
num_workers: 16
max_in_flight: 32
max_in_flight_bytes: 67108864  # 64 MiB of serialized inputs in submitted tasks
```

`num_workers` defaults to 1 (the original in-process path). Values above 1 use
spawned worker processes for JSONL decoding, tokenization, loss masking, chat
rendering and per-document token/mask checksums. Workers send 32-bit token IDs
and one-byte masks. The parent retains these buffers through packing.
`max_in_flight` defaults to twice `num_workers`; it bounds submitted
documents whose results have not yet been consumed, including completed results
waiting behind an earlier document. The byte budget defaults to 64 MiB. A single
input larger than this budget runs alone; the reader may hold one lookahead input.
This is **not a total RAM limit**: each worker has its own tokenizer and document
working memory, and tokenized results, reader batches, packing buffers and Parquet
row groups also use RAM. Lower worker count/queue limits for long documents.

From `Mid-training`, with an existing `Code/configs/prep-server.yaml`:

```bash
mkdir -p logs
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$PYTHON" -u Code/scripts/prep.py run \
  --config Code/configs/prep-server.yaml \
  --num-workers 16 \
  > logs/prep-full.manifest.json 2> logs/prep-full.log
```

`--num-workers` overrides YAML; queue limits come from YAML. Use a local tokenizer
directory with `local_files_only: true` as before. Workers load the tokenizer
snapshot saved under the output directory with local-only loading; they never
request model weights or download a tokenizer. A pool is reused across sources.
Tokenizer/BLAS/OpenMP thread counts are restricted in workers to avoid multiplying
native thread pools by the number of processes. Custom Python callers must put
`prepare(...)` behind an `if __name__ == "__main__":` guard for spawn.

Start with 8–16 workers if the server has enough cores and RAM, then measure on a
representative subset. Adding workers does not promise linear speedup: input
hashing/reading, duplicate-ID checking, packing and output writing remain in the
parent process. Results are consumed in input order, so worker scheduling does
not change token IDs, masks, seeded packing or provenance. One slow document can
temporarily block consumption of later results; the queue remains bounded.
Each completed source logs elapsed processing time and packed model tokens/s
(excluding the earlier input hashing phase) to stderr for tuning.

On a 128-core, 512-GiB allocation, compare 32, 64 and 96 workers using the same
representative shards, tokenizer, seed and packing settings. Use a fresh output
directory per run. Size the input queue for at least two documents per worker
and their typical serialized bytes (for example, 192 documents and 512 MiB at
96 workers). If documents average 8 MiB as serialized inputs, that byte limit
holds only about 64 documents. Track RSS for the entire job and swap as well
as tokens/s. The best worker count can differ between text, CI and chat.

The progress field `pack_write_s` shows cumulative seconds the parent spends
forming packs, materializing buffers and writing shards. Compare its increase
to wall time over a sustained interval after workers start. A high fraction
at steady state points to packing/writing as a limit. When that fraction is low, use process CPU and disk utilization to distinguish
input reads, worker startup, IPC and worker computation. On a shared filesystem, a same-data run with output
on local SSD can isolate a slow write path. Parquet and provenance from each
run can be compared directly with the same software versions and input paths.

For a corpus around 50B tokens, first measure throughput, peak RAM and output disk
usage on representative data. Use immutable, reasonably sized input partitions
and separate run/output directories for independent jobs. **Resume remains at
completed-source granularity**; a failed source restarts from its beginning. This
change does not add distributed processing or checkpoints within a source. Do not
run multiple writers against the same output directory. Worker/queue settings
are part of the run fingerprint: changing them (or upgrading from the older prep
implementation) requires a new output directory, rather than resuming old output.

## Visual inspection notebook

For visual inspection **after packing**, open
[`notebooks/inspect_packed_data.ipynb`](notebooks/inspect_packed_data.ipynb).
Set `INPUT_PATH` to one shard, a source directory or a whole run. The notebook
uniformly picks a random pack across rows, reads only its Parquet row group,
and uses the saved local tokenizer. It can also inspect a copied standalone
shard with an explicit `TOKENIZER_PATH`. All core inspector code is embedded in
the notebook; no installation of this project is needed for that inspection.

Text is colored red for masked targets and green for supervised targets, applying
the required per-document label shift. Document boundaries, first-token context,
padding, special tokens and a detailed token table are shown. The default view
is a 4,096-token window; optional widgets page through a pack or pick another one,
and optional export saves the complete pack as escaped HTML plus decoded text.
Unicode byte-token boundaries can affect decoding individual colored spans; the
notebook also provides continuous decoding for comparison.

Checks cover token ranges, binary masks, lengths/boundaries, alignment/capacity,
zero padding/boundary loss, provenance token/mask hashes and aggregate counts.
Missing provenance/run metadata produces `SKIP`, not a false `PASS`. It includes
optional random/all-pack auditing and a separate opt-in call to the full pipeline
validator for file checksums and run-wide counts. Full auditing can be expensive;
start with a small random subset. Inspection does not modify prepared data.

The notebook needs Jupyter/IPython, PyArrow and Transformers in the prebuilt
offline environment; `ipywidgets` is optional. Tokenizer loading is local-only.
Inspect completed shards, not active writes or half-written staging directories.

Verification: the notebook was executed end-to-end in a Jupyter kernel against
the real local 256K pilot (13 packs), including all-pack audit, the full pipeline
validator, HTML/text export and widget callbacks. All 13 pack audits passed.
Four focused tests in `tests/test_packed_notebook.py` additionally exercise row
selection, per-document mask shifting, HTML escaping, corrupt data detection and
missing-metadata reporting. Delivered notebook cells contain no saved data output.

## Progress monitoring

Progress uses the existing Rich dependency; no extra installation is needed.
Top-level settings:

```yaml
progress: auto
progress_interval_seconds: 10
```

`auto` displays a live bar when stderr is a terminal and plain periodic lines when
redirected to a file. `bar` forces terminal output, `log` forces plain lines, and
`off` disables progress displays (ordinary warnings/errors remain). The CLI flag
`--progress auto|bar|log|off` overrides YAML. Progress goes only to **stderr**;
stdout remains the final JSON manifest. Workers do not create progress bars.

Three phases are reported per source:

- `Sidecars`: checked shard count, percentage/ETA and missing-sidecar count.
- `Hash`: bytes hashed, percentage/ETA, average bytes/s and current filename.
  Byte counts update inside each file, including very large input shards.
- `Prep`: consumed sample count, average samples/s, accepted/rejected/error
  counts, packs created, packed model tokens and missing-sidecar shards. Rejected
  samples advance progress too. `packed_tokens` excludes documents still waiting
  in the packing buffer. Rejection counts are per sample; missing-sidecar counts
  are per whole input shard.

Sample totals are unknown for streaming input. Prep deliberately shows no overall
sample percentage or ETA instead of making a second pass over a large corpus.
Rates include time spent waiting for ordered worker results and packing. Log
updates are emitted at most once per configured interval as work advances, plus
phase start/end; this is not a heartbeat during a stalled read or one long-running
document. Hashing and sidecar phases have known totals. Terminal bars refresh at
2 Hz; the configured interval controls plain log output.

From `Mid-training` (using your own server config):

```bash
mkdir -p logs
"$PYTHON" -u Code/scripts/prep.py run \
  --config Code/configs/prep-server.yaml --progress log \
  > logs/prep-full.manifest.json 2> logs/prep-full.log

# In another terminal:
tail -f logs/prep-full.log
```

For a live terminal bar, omit the `2> ...` redirect and use `--progress auto`.
The display settings are excluded from run identity, so changing only the mode
or update interval is compatible with `--resume` within this code version.
Upgrading implementation code still changes the fingerprint and requires a new
output directory if the old directory already contains a run.

## Supported inputs

### Sample error policy

The default is now **log, reject and continue**, for both single-process and
multiprocessing runs. No new CLI argument is required. The top-level YAML switch is:

```yaml
sample_error_policy: skip  # default; use raise for fail-fast debugging
```

Malformed/blank/non-object JSONL records, invalid UTF-8 lines, invalid text/chat/
tool-call fields, bad spans, sidecar ID/checksum/row-count mismatches and duplicate
IDs are recorded in `<output>/<source>/rejected.jsonl`. Each sample error includes
`id` when available, `source_name`, input `path`, zero-based `row_index`, `reason`,
`error_type` and `error` (message capped at 2,000 characters). The parent also emits
an ERROR log. The failed sample is not retried or included in packs. Worker results
and rejection records retain input order. Duplicate IDs keep the first document
that reached the ID check; subsequent occurrences are rejected.

JSONL errors preserve one slot per physical line, including blank lines, before
pairing with auxiliary records. A bad row consumes its paired sidecar; no search,
guessing or positional shifting is used to recover alignment. Missing/extra
sidecar rows are rejected individually; subsequent pairs still require matching
IDs and text checksums. This also applies to gzipped JSONL when the gzip stream is
readable. Corrupt gzip streams or Parquet files are file-level errors and abort.

For `masked_text`, a **missing whole sidecar file** is checked before input hashing
and before applying a pilot's `max_records` limit. With `sample_error_policy: skip`,
the entire corresponding text shard is skipped: its text is never treated as
fully supervised text without masks. The parent emits an ERROR log and records
the text path, expected sidecar path and reason in each source's
`rejected_shards.jsonl`. The receipt/manifest counter
`skipped_missing_sidecar_shards` counts skipped files, not samples; the skipped
files are not read, so their samples are not included in `input_records` or
`dropped_errors`. Pilot row limits apply to the remaining paired shards.

The skipped-shard list is also part of `run.json` and its fingerprint. Restoring
a missing sidecar changes the run identity and requires a new output directory.
If all shards in a source lack sidecars, that source publishes an empty receipt
and the pipeline continues to the next source. Under `sample_error_policy: raise`,
a missing sidecar still aborts. Permission errors, non-file sidecar paths and
inputs disappearing after preflight are not covered by this exception.

`oversize: error` raises a sample error: under `skip` it is logged and rejected;
under `raise` it stops the run. Explicit `drop` and raw-text `split_raw` keep their
existing behavior. `dropped_errors` counts sample errors in receipt/manifest stats;
`dropped_duplicate_ids` and oversized errors are also included in their respective
category counters, so these counters must not simply be summed.

A source left with no documents after sample errors publishes an empty receipt
and a warning, allowing later sources to proceed even if `allow_empty` is false.
Exclude such zero-document sources when configuring the training blend.
`allow_empty` still controls error-free sources with no trainable documents.

Configuration/tokenizer-loading failures, unreadable or missing files (except
sidecars absent at the preflight described above), output/DB
I/O errors, memory exhaustion, worker-process death, changed inputs and packing
invariant failures remain fatal. Output validation remains strict; it never skips
corrupted prepared records. Code/policy changes require a new output directory.

### Formats

All sources accept local JSONL, gzipped JSONL, or Parquet files/globs. Directory
globs are sorted deterministically. Dataset downloading is a separate step.

| `format` | Required input | Loss policy |
|---|---|---|
| `raw_text` | `text`; optional `id` | All text tokens, excluding document-start tokens without a preceding input |
| `masked_text` | `id`, `text`, and matching auxiliary sidecar | Preserve the supplied UTF-8 byte `loss_spans` |
| `messages` | OpenAI-style `messages`; optional `tools` | Every assistant turn including reasoning already present, tool calls, and assistant delimiters |
| `build_ci_logs` | `text`; optional `id`; inline `masked_spans` or `loss_spans` according to policy | `masked_spans`: character ranges excluded from loss; legacy `all_text`/`explicit_spans` also supported |

Use source fields `text_field`, `id_field`, `messages_field`, `tools_field` to map
different column names. For SWE-Zero/Hero use `messages_field: trajectory` and
`id_field: trajectory_id`; for Open-SWE-Traces use `messages_field: messages`.
Sources without IDs get deterministic IDs from input path and row index. IDs
must be unique within each source; a disk-backed SQLite check catches duplicates.
Deduplication and benchmark decontamination across sources remain corpus-curation
tasks, not claims made by this packer. Declare train/valid/test inputs separately
before packing; different splits should use different source names.

### Raw replay

```yaml
- name: replay_cpt
  format: raw_text
  paths: [/data/replay/*.jsonl]
  split: train
  weight: 0.2
  append_eos: true
  oversize: split_raw
```

`split_raw` is opt-in. It splits tokenized text with a one-token carry so every
original next-token target is supervised once. It does not insert artificial EOS
tokens at internal cuts. Use `oversize: error` for long-context replay when losing
the full document context is unacceptable. Existing Megatron `.bin/.idx` input
is not supported by this first implementation; raw JSONL/Parquet is supported.

### Existing Issue/PR, Repository and Diff documents

```yaml
- name: diff_multi_file
  format: masked_text
  paths: [/data/final_data/full-v0.1/diff/multi_file/*.jsonl]
  final_root: /data/final_data/full-v0.1
  auxiliary_root: /data/auxiliary/full-v0.1
  oversize: error
```

For `final_root/<relative>.jsonl`, the sidecar is
`auxiliary_root/provenance/<relative>.jsonl`. The existing generator writes records
in matching order. Prep streams the two files together and verifies each ID and
text SHA-256; **reordered/missing/extra rows are sample errors** handled by
`sample_error_policy`, never silently joined.
Pilot `max_records` intentionally checks only the selected prefix.

To combine several final/auxiliary trees into **one source**, replace the two
scalar roots with `root_pairs` (complete offline example:
[`configs/prep-multi-root.example.yaml`](configs/prep-multi-root.example.yaml)):

```yaml
sources:
  - name: issue_pr
    format: masked_text
    paths:
      - /data/part1/final/issue_pr/**/*.jsonl
      - /data/part2/final/issue_pr/**/*.jsonl
    root_pairs:
      - final_root: /data/part1/final
        auxiliary_root: /data/part1/auxiliary
      - final_root: /data/part2/final
        auxiliary_root: /data/part2/auxiliary
    oversize: drop
```

Each input file must belong to exactly one `final_root`; its sidecar uses the
paired `auxiliary_root/provenance/<relative path>`. Roots must be distinct and
must not contain one another, including after resolving symlinks. An unmapped
input or ambiguous configuration is an error even with `sample_error_policy:
skip`. A missing sidecar follows the existing shard-skip policy; prep never
searches another pair for a same-named sidecar. Relative paths resolve against
the YAML directory. Do not combine `root_pairs` with the old scalar root fields;
the old single-pair syntax remains supported.

All files share one packing buffer, carry state, output source and source weight.
`max_records` and duplicate-ID checks apply across all pairs: with the default
skip policy, later records with an already registered ID are dropped (IDs are
registered before oversize/no-target filtering). Glob matches
are deduplicated by resolved file path and sorted before processing; pair order
does not define a data mixture or a sampling ratio. Keep IDs unique when the
records are distinct. Changing the roots/config or upgrading prep requires a new
output directory rather than resuming an old fingerprint.

Span offsets are `[start, end)` UTF-8 byte offsets in the decoded `text`, not JSON
file byte offsets. Spans must completely partition the text and end at Unicode
character boundaries. Text is tokenized once; character offsets from the fast
tokenizer are converted to byte offsets. A token is supervised only when its
entire text interval is in a trainable region. Tokens crossing different policies
or having empty offsets are masked and counted. Adjacent spans with the same
policy are merged before mapping, to avoid unnecessary loss of supervision.

This faithfully carries **v0.1 masks**, including their limitations. It does not
retroactively implement paper-level diff-header/license-block masking. That needs
a separately versioned corpus/span upgrade. No automatic regex modification of
the source text is performed here.

### Agent trajectories

The bundled `lightning35.jinja` is downloaded from Hugging Face checkpoint
`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, pinned to revision
`a9904d24bcc1d289a1950fa9d2b978c47cf903b9`. The Base checkpoint has no published
chat template; the tokenizer still comes from Base. The original download is kept
as `templates/lightning35.upstream.jinja`; `templates/lightning35.source.json`
records its source URL, revision and both file hashes. Only Jinja `generation`
tags were added around the assistant branch, with no other changes to the upstream
file. The template does not change rendered text. HF's public
`return_assistant_tokens_mask` API tokenizes the entire rendered conversation and
returns role-based masks. A custom template path is also accepted; it must mark
assistant outputs with generation blocks and must be verified by its owner.

Prep explicitly sets `truncate_history_thinking=False`, `medium_effort=False`,
`add_generation_prompt=False`. It preserves complete trajectories and existing
reasoning across user turns rather than splitting at each user message. System,
user and tool observations are retained as context with no direct loss.
Reference patches in metadata are never inserted into the conversation.

Tool schemas may be dictionaries or JSON-encoded strings. Tool argument strings
are decoded to objects before rendering. Outstanding tool-call IDs are checked.
When a published dataset omits a response ID, an unambiguous single outstanding
call (or unique matching tool name) is allowed; ambiguous/orphan responses are rejected.
Only text messages are supported. Multimodal content, unfinished tool interactions
and trajectories not ending in an assistant completion produce explicit sample errors.

Message sources do not append an extra EOS by default: the template owns its
delimiters. Text sources append the tokenizer's EOS unless already present. Its
loss flag follows the last text token, so an entirely masked document does not
become an EOS-only training example. `append_eos` can override the source default.
EOS is read from the actual tokenizer and recorded; no ID such as 2 is hardcoded.

### Build and CI logs: text + masked character spans

The Build/CI adapter accepts the supplied `text` and `masked_spans` schema without
chat formatting or an auxiliary sidecar. Set the policy explicitly:

```yaml
- name: build_ci_logs
  format: build_ci_logs
  paths: [/data/build-ci/*.jsonl]
  text_field: text
  id_field: id
  log_loss_policy: masked_spans
  masked_spans_field: masked_spans
  append_eos: true
  oversize: error
```

A complete offline example is `configs/prep-build-ci.yaml`. Replace its input,
output and tokenizer paths and match sequence length/CP/TP/SP to the other sources
you intend to train together. It processes all records by default; use
`max_records` on the source for a pilot. From `Mid-training`:

```bash
mkdir -p logs
"$PYTHON" -u Code/scripts/prep.py run \
  --config Code/configs/prep-build-ci.yaml --num-workers 8 --progress log \
  > logs/build-ci.manifest.json 2> logs/build-ci.log
```

Input example:

```json
{"id":"log-1","text":"[12:00] Build passed","masked_spans":[[0,8]]}
```

Here `[12:00] ` remains in the model context but receives no direct loss; `Build
passed` is trainable. Every pair is a zero-based **Unicode code-point** interval
`[start, end)` into the decoded Python string (`text[start:end]`), with an exclusive
end. Offsets are not UTF-8 bytes, token indices, UTF-16 units or grapheme clusters.
The adapter never strips text, normalizes Unicode, replaces newlines, or inserts
headers. Thus CRLF, emoji and Vietnamese characters retain their original offsets.

The intervals describe only **masked** regions. Their complement is supervised.
Internally they are validated, sorted, and overlapping/adjacent intervals merged,
then converted into a complete UTF-8-byte loss partition for the existing shared
masking implementation. The whole text is tokenized once. A token is supervised
only when its complete offset interval lies outside all masked regions; boundary
straddlers and zero-width-offset tokens are masked conservatively. Original token
IDs are retained. Packing later shifts the mask once per document for Bridge.

- An empty list `[]` means no character spans are excluded (zero-width tokenizer
  offsets are still masked). It is different from a missing/null field.
- Empty intervals `[i, i]` are valid no-ops. Duplicate/unsorted intervals are safe
  and merged deterministically.
- Offsets must be integers, not bool, and satisfy
  `0 <= start <= end <= len(text)`. Invalid/missing spans are sample errors;
  `sample_error_policy: skip` records them and continues, `raise` stops.
- An entirely masked sample is rejected as `no_trainable_targets`; appended EOS
  does not create an EOS-only example. EOS supervision follows the final text
  token's mask. `append_eos: false` disables appending EOS.
- No automatic text splitting or truncation is introduced. Overlength Build/CI
  records follow `oversize: error|drop`; `split_raw` remains restricted to raw text.
- Extra input fields do not become training text or override the configured loss
  policy. `id` is preserved; if absent, the existing path/row-derived ID is used.

Provenance records the text hash, character-offset convention, input/merged span
counts, total masked characters and normalized span hash. It avoids repeating a
potentially very large span list in every output provenance record. The existing
input-file hashes still identify the exact raw records. JSONL, gzipped JSONL and
Parquet use the same adapter, with deterministic serial/multiprocess results.
The packed schema and visualization notebook are unchanged: masked log regions
show red and supervised log content shows green.

The older policies remain available: `explicit_spans` expects a complete inline
`loss_spans` partition in **UTF-8 bytes**, and `all_text` deliberately ignores span
fields and supervises all text tokens. Do not select `all_text` for the supplied
masked dataset. Selecting `masked_spans` requires no separate sidecar file.

This implements preparation of already-collected logs, not log downloading,
window construction, timestamp detection, workflow reconstruction or LLM labeling.

Verification: 107 prep/packing/notebook tests passed after adding this adapter.
Coverage includes Unicode/emoji/CRLF offsets, exclusive endpoints, union of spans,
invalid/missing fields, zero-width token offsets, boundary masking, EOS behavior,
custom field names and serial/2-worker output parity. The supplied 10-record
Build/CI sample was prepared offline with the real Base tokenizer and 2 workers:
10 accepted documents, 10 packs, 1,782,375 model tokens and 872,051 supervised
tokens, with no rejected records. Output validation passed, and all packed
token/target-mask hashes matched a separate character-occupancy mask calculation.
These samples are approximately 178K tokens each, so two cannot fit together in
a 262,144-token pack; the resulting 67.99% efficiency is expected for this pilot.
The user-supplied logs and generated pilot are local-only, not checked into Git.

## Packing contract

There are two mask coordinate systems:

1. Adapter output: `token_mask[k]` says whether token `input_ids[k]` is a target.
2. Packed output: `loss_mask[j]` says whether **`input_ids[j+1]`** is a target,
   within its own document. The mask is shifted exactly once at materialization.

Bridge's collator removes the last token of each stored document for inputs and
the first token for labels. `seq_start_id` lists stored-document start offsets;
it does **not** include the final endpoint. No cross-document prediction is made.

`sequence_length` is the number of model input slots **after** these per-document
shifts. Consequently, a Parquet row can contain more stored tokens than
`sequence_length` (one extra label token per document). Do not truncate the stored
arrays to `sequence_length` before Bridge collates them.

Each document's model input length is aligned to:

```text
lcm(2*CP if CP>1 else 1, CP*TP if SP else 1, pad_to_multiple_of)
```

Padding uses the actual tokenizer EOS ID with zero loss, matching the checked-in
Bridge collator's logical/physical boundary convention. Packer capacity includes
alignment padding; tail padding is left for Bridge's `pad_to_max_length=True`.

Packing now directly calls Nemotron's `get_packer()` algorithms, with a rolling
carry buffer across input batches **and files within the same source**. The old
implementation finalized every buffer, including very short remainder packs.
The replacement keeps those remainders available for later documents.

```yaml
packing_algorithm: first_fit_decreasing  # or first_fit_shuffle
packing_buffer_tokens: 1048576          # new documents before a packing round
packing_buffer_documents: 64            # new-document count trigger
packing_min_fill_ratio: 0.95
packing_carry_tokens: 4194304           # retained original token count, not bytes
packing_carry_documents: 16384
```

Each round packs retained documents plus the new buffer using Nemotron. Packs
whose aligned model slots reach `ceil(sequence_length * packing_min_fill_ratio)`
are emitted. Shorter packs are retained and can be regrouped in later rounds.
If either carry budget is exceeded, the fullest remaining packs are emitted
until both budgets hold. At end-of-source every remaining pack is written,
including short tails. No document is discarded, repeated or truncated to improve
packing efficiency. Setting either carry budget to zero disables retention.
The fill target is **not a guarantee**: pressure, source tails and indivisible
document lengths can still produce short packs. Large documents may be unable
to share a pack even with a large buffer.

Carry limits bound retained token/document counts after each round, not total
RSS. Peak memory additionally includes the incoming buffer, the largest input
document, worker queues/working memory, metadata, Python objects and Parquet row
groups. No source-wide token spool is created. The upstream first-fit search is
linear over bins; increasing buffers arbitrarily can also increase CPU time.

The exact upstream `algorithms.py` is bundled as
`src/midtraining_data/prep/_nemotron_packing_algorithms.py`, pinned to local
Nemotron revision `68c3751f8cf2eccbb5e9c20a63c27869c3473fed`. Its SHA256 and source
path are in `nemotron_packing_source.json`, with the original Apache license in
`NEMOTRON_PACKING_LICENSE`. This is actual code reuse, not a renamed copy of our
old best-fit algorithm. Bundling its dependency-free module makes offline servers
independent of a separately installed Nemotron/Ray/Cosmos pipeline. Its bytes are
included in the existing prep implementation fingerprint.

We deliberately retain our Bridge materializer: upstream's generic builder
budgets unshifted stored lengths and permits truncation. Our adapter supplies
aligned **post-shift model lengths** to the original algorithm and rejects all
overcapacity input before calling it; output preserves exact original tokens,
loss masks, per-document shifts, CP/SP padding and provenance. Seeded tie/bin
ordering remains deterministic, including with multiple tokenizer workers.

Manifest/receipt stats now include `packing_emitted_fill`,
`packing_emitted_pressure`, `packing_emitted_tail`, `packing_peak_carry_tokens`,
`packing_peak_carry_documents`, `underfilled_packs` and
`underfilled_pack_fraction`. Underfilled means below the configured fill target
in aligned model slots; `packing_efficiency` still excludes alignment padding.
Progress includes `carry_tokens`, `carry_docs` and `pressure_packs`. A high pressure
count indicates retention limits may be too small for the document distribution.

Sources and splits remain packed independently; prep does not oversample,
duplicate or mix sources to implement weights. Prep `weight` is recorded in the
manifest; the training config controls its own blend. Track input/model tokens
and supervised tokens separately. Existing prepared output remains readable,
but getting denser packs requires a new prep run/output; old packs are not
rewritten and an old run cannot be resumed with changed packing code/config.

Verification of this change: 83 prep/packing/notebook tests passed, including
upstream-module SHA256 identity, calls to the original Nemotron algorithms,
multi-buffer/file carry, deterministic serial/multiprocess output, retention
limits and exact token/target-mask conservation. Repacking the existing 57-document
256K pilot in a temporary directory preserved all document hashes and supervised
token counts: repository went from 6 to 5 packs (72.56% to 87.07% efficiency),
while the other three sources kept their pack counts. Original pilot files were
not modified. A synthetic 3,000-document length-only case (repeated buffers of
256,000 + 256,000 + 10,000 model tokens at capacity 262,144) went from 3,000 packs
with independent buffers to 2,040 with carry, increasing efficiency from 66.38%
to 97.61%. These checks are not a throughput or efficiency guarantee for 50B tokens.

Structured documents over capacity support `error` (default) or explicit `drop`,
recorded in `rejected.jsonl`. Arbitrary splitting of trajectories/repositories/diffs
is intentionally rejected. Semantic chunking belongs upstream and remains future
work. Documents with no trainable targets are rejected and counted.

## Outputs, validation and resume

```text
prepared/<run>/
  run.json                       # config, input checksums, tokenizer/code fingerprint
  tokenizer/                     # exact saved fast tokenizer
  chat_template.jinja             # exact mask-aware template
  manifest.json                  # all-source success marker and future blend manifest
  <source>/
    part-000000.parquet           # input_ids:int32[], loss_mask:uint8[], seq_start_id:int32[]
    part-000000.provenance.jsonl  # per-pack source IDs, ranges, token/mask hashes
    packing_metadata.json         # Bridge list-form metadata for padded cu_seqlens
    rejected.jsonl               # IDs/locations/reasons, not entire source text
    rejected_shards.jsonl        # Whole input shards skipped for missing sidecars
    receipt.json                 # output checksums and exact counts
```

HF model revisions are resolved to immutable SHAs before tokenization. The sample
config already pins a Base revision. A local tokenizer directory or offline cache
with an explicit SHA can also be used (`local_files_only: true`). Tokenizer model
weights are never downloaded. Run identity includes the tokenizer backend hash,
template hash, source-file SHA-256, configuration, implementation hashes, and
Transformers/tokenizers versions.

Sources write into owned staging directories and are renamed into place only on
success. Completed sources have verified receipts and can be resumed. An interrupted
source is restarted from its beginning; tokenization is not resumed at an arbitrary
record. Failed staging directories are cleaned on normal exceptions. A hard kill
can leave `.source.staging-*` and `.prep.lock`; inspect the PID in the lock before
manually removing stale artifacts. Concurrent writers to the same output are
rejected. Changing inputs, config or implementation requires a new output directory.

`validate` verifies checksums, schema, token ranges, complete pack/document mapping,
alignment, zero padding/boundary losses, exact original-token/target-mask hashes,
and aggregate counts. `inspect` decodes supervised and masked TARGET spans for
human inspection; it does not confuse input positions with prediction targets.

## Future Bridge integration

For each enabled source, use its Parquet path and `packing_metadata.json` with
`GPTSFTPackedParquetDataset`. Required runtime settings include:

```text
answer_only_loss = True   # preserve custom masks, also for raw-text sources
micro_batch_size = 1
return_cu_seqlen = True
pad_to_max_length = True
max_seq_length = manifest.sequence_length
pad_seq_to_mult = manifest.pad_seq_to_mult
```

Changing CP/TP/SP may require rebuilding packs. `pad_cu_seqlens=True` additionally
uses the metadata JSON; the writer supplies `max_samples_per_bin`,
`dataset_max_seqlen`, and `min_packed_seqlen`. This release tests actual checked-in
CPU collator methods against these outputs, including padded cu_seqlens. It does
not claim GPU attention/Mamba isolation, MTP, CP execution, gradient normalization,
256K training performance, or a complete mixed-source training provider has been
validated. Those belong to the deferred training work.

## Tests

```bash
PYTHONPATH=src /Users/rcyuh/code/base_venv/bin/python -m pytest tests/test_prep.py tests/test_prep_parallel.py tests/test_prep_progress.py -q

# Include real-Base-tokenizer integration checks without network access:
MIDTRAINING_TEST_TOKENIZER="$PWD/../Data/prepared/pilot-8k-v1/tokenizer" \
  PYTHONPATH=src /Users/rcyuh/code/base_venv/bin/python -m pytest tests/test_prep.py tests/test_prep_parallel.py tests/test_prep_progress.py -q
```

Tests cover Unicode spans, boundary-straddling tokens, complete multi-turn/tool
masking, template render parity, unfinished calls, raw chunk target conservation,
determinism, all source formats, resume, corrupted output, bad sidecars, duplicate
IDs, exclusive output locking, oversize behavior, and the real Bridge CPU collator.
The collator test extracts its checked-in Python methods to avoid importing the
entire CUDA dependency graph; it skips without PyTorch or the adjacent checkout.
Multiprocessing checks cover identical output artifacts at 1 and 2 workers across
all formats, bounded input submission, oversized queue entries, cancellation,
worker exceptions, duplicate IDs, oversize policies and environment restoration.

After adding sample-error skipping, 41 prep tests passed with the local Base
tokenizer. Added coverage includes malformed JSON/UTF-8, blank rows, sidecar
alignment, duplicate/oversized samples, invalid chats/CI spans, fully rejected
sources, serial/parallel rejection parity and strict-mode fallback. Memory/I/O
failures and broken worker pools are verified to propagate rather than becoming
sample rejections.

After adding missing-sidecar preflight, 46 prep tests passed. Additional cases
cover full and pilot runs, 1/2 workers, all-sidecars-missing sources, strict mode,
resume identity after sidecar restoration and propagation of permission errors.

With progress reporting, 52 prep tests passed, including byte-count accuracy,
log throttling, terminal cleanup on failure, rejected-sample progress and resuming
with different display settings. An offline CLI smoke test with the real Base
tokenizer and 2 workers verified clean JSON stdout, plain progress on stderr,
sample skipping, output validation and `log` to `off` resume.

Multiprocessing verification: 32 prep tests passed with the local Base tokenizer.
A separate offline CLI smoke test using `scripts/prep.py --num-workers 2` (under
the `run` subcommand), the real Base tokenizer and 8 chat records passed run,
validation and resume. These are correctness checks, not a 50B-token throughput
or capacity benchmark.

## Verification performed on 2026-12-05

- 22 selected tests passed: prep tests (including the real Base tokenizer) and
  existing serialization/storage tests. Ruff check and formatting check passed.
- Built a wheel and checked that it contains the CLI, chat template and license.
- Ran the 256K pilot on 16 existing v0.1 records per source, using the pinned Base
  tokenizer, alignment 4 for CP2/TP2/SP, and explicit oversized-record rejection.
- Validated output checksums and token/mask conservation, then successfully resumed
  all four completed sources without rebuilding them.
- Passed all 13 real pilot packs through the checked-in Bridge CPU collator methods,
  both with and without padded `cu_seqlens`. Supervised labels matched exactly;
  alignment padding and tail padding had no loss. This does not exercise GPU kernels.

| Source | Input records | Accepted | Over 256K | Packs | Model input tokens | Supervised tokens |
|---|---:|---:|---:|---:|---:|---:|
| Issue/PR | 16 | 16 | 0 | 5 | 1,103,336 | 1,042,202 |
| Repository | 16 | 9 | 7 | 6 | 1,141,284 | 1,126,327 |
| Multi-file diff | 16 | 16 | 0 | 1 | 220,084 | 151,963 |
| Code evolution | 16 | 16 | 0 | 1 | 138,001 | 112,408 |
| Total | 64 | 57 | 7 | 13 | 2,602,705 | 2,432,900 |

Local artifacts are in `../Data/prepared/pilot-256k-v1`; machine-readable collator
results are in `../Data/reports/prep-bridge-cpu-verification.json`. The short 8K
pilot is for inspection only: all first 32 repository records exceed 8K. Real
tokenization also shows that some v0.1 documents exceed 256K despite their upstream
estimated token budget, so production generation needs semantic splitting or an
explicit rejection policy. No source document was modified by these pilots.

### Post-generation length inspection and safety split

`../Code/scripts/visualize_lengths.py` streams final JSONL records and writes
per-sample lengths, aggregate percentiles, and a log-scale histogram. Pass the
exact fast tokenizer used by preparation for a real limit check; the fallback
`ceil(utf8_bytes / 4)` and word estimators are only labelled approximations.

`../Code/scripts/split_samples.py` is an opt-in finalization step. Its default
semantic strategy requires matching provenance and cuts only at structural
boundaries: repository component ranges, Issue/PR sections, multi-file file
blocks, and code-evolution commits. It projects byte loss spans into the
matching auxiliary output and records parent/chunk/range metadata in
`split_manifest.jsonl`. A single oversized structural unit is reported rather
than cut arbitrarily. `--strategy generic` retains the old tokenizer-boundary
fallback, but that mode intentionally has no auxiliary sidecar support and is
not recommended for training.
