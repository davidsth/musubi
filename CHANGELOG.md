# v0.28.5 — Apply formatting corrections on repository-owned pull requests

- Added a narrowly scoped formatter job for same-repository pull requests; it checks out the PR head branch, runs `cargo fmt --all`, and commits only Rust formatting changes back to that branch.
- Fork pull requests remain read-only and do not receive write permissions; their formatting check remains non-mutating.
- Platform tests/builds remain independent of formatting. No application or wire-protocol behavior changed.

# v0.28.4 — Fix activation compilation blockers

- Populate the allocation lease ID, coordinator node ID, and model digest in the activation stream test fixture after envelope v2 made these fields mandatory.
- Check replay-table capacity before taking a mutable entry borrow, avoiding the cross-platform Rust borrow-checker error while retaining fail-closed capacity behavior.
- No production wire format or transport behavior changed.

# v0.28.3 — Keep platform validation independent of formatting

- Split pull-request formatting checks from the main-branch formatting/commit job; pull requests no longer receive write permissions for the formatter.
- Removed the formatting dependency from Ubuntu, Windows, and macOS test/build jobs so formatting failures do not skip compilation and test validation.
- Pull-request jobs explicitly check out the PR head SHA to avoid testing a stale merge ref.
- The original UDP data-plane header, activation protocol, and runtime behavior are unchanged.

# v0.28.2 — Verify successful allocation-authorized activation publication

- Added a positive receiver integration test that creates and authenticates a real allocation lease, then sends a signed activation envelope and payload through the receiver's duplex TCP stream.
- Verifies the assigned layer is admitted, the exact payload is published, and replay state is recorded only after successful payload verification.
- Preserves the existing negative test for inactive leases and does not change the activation wire format, UDP header, or runtime execution behavior.

# v0.28.0 — Allocation-bound activation admission

- Extended the signed activation envelope with allocation lease ID, coordinator node ID, and full-model SHA-256.
- Worker activation receiver now checks the authenticated envelope against its live `NodeAllocationBook` and rejects inactive/released/expired leases, wrong worker sessions, wrong model digests, and layers outside the assigned half-open range before creating a staging file or reading tensor payload bytes.
- Node startup shares the same allocation book used by model/shard staging with the activation listener.
- `send-activation` now requires allocation lease, coordinator identity, and model digest arguments.
- Existing unbound receiver tests explicitly use the low-level `None` authorization mode; production node service always supplies the live allocation book.

## v0.27.9 — Add exact allocation-layer authorization primitive

- Added `NodeAllocationBook::authorize_activation_layer`, composing existing coordinator, worker node/session, model digest, lease-expiry, and exact allocation-range checks with a per-activation layer-index membership check.
- Added tests covering every in-range layer, the exclusive upper bound, wrong coordinator, wrong worker session, wrong model digest, and expired lease.
- This is an authorization primitive only; the current activation envelope and TCP listener are not yet wired to carry or enforce a lease ID. No claim of end-to-end allocation-bound activation admission is made.
- Existing control-plane messages and the fixed 32-byte UDP tensor data-plane header are unchanged.

## v0.27.8 — Restore CI for stacked activation branches

- Aligned the activation feature branch workflow with the corrected main-branch workflow: pull-request validation is no longer restricted to PRs targeting `main`.
- Restored least-privilege workflow defaults (`contents: read`), retaining write permission only for the formatter job that commits formatting on direct pushes to main.
- Keeps Ubuntu, Windows, and macOS test/release-build jobs gated on formatting.
- This repairs workflow configuration only; it does not claim that Rust compilation or tests have passed.

## v0.27.6 — Start the activation listener with the node agent

- Wired the authenticated inter-worker activation TCP listener into normal `node` startup whenever `AITP_CLUSTER_KEY` is configured.
- Binds the listener to the node's persistent identity and the current process-session UUID, using the same cluster secret as the other authenticated worker services.
- Adds `--activation-bind` (default `0.0.0.0:9006`) and `AITP_ACTIVATION_DIR` (default `./aitp-activations`) configuration.
- Keeps activation TCP separate from UDP discovery/control and the fixed 32-byte tensor data plane; no listener is started without the shared key.
- Listener remains sequential and applies a 10-minute transfer deadline; it stores verified artifacts but does not execute model code.

## v0.27.5 — Add bounded TCP activation worker listener

- Added a real Tokio TCP listener that admits authenticated activation envelopes and delegates payload verification/publication to the existing receiver.
- Processes one connection at a time, bounding active transfer resource use; per-connection metadata and payload deadlines remain enforced.
- Rejects failed peers without terminating the listener and publishes successful transfers under generated, non-user-controlled filenames.
- Added a loopback TCP integration test covering authenticated framing, streamed payload verification, and disk publication.
- Listener is a library service, not yet exposed as a CLI command or wired to transformer execution. Existing UDP formats remain unchanged.

## v0.27.4 — Bound activation metadata admission

- Apply a wall-clock timeout to reading and authenticating the length-prefixed activation envelope, closing the slowloris gap before payload reception begins.
- Treat destination metadata lookup errors other than NotFound as failures instead of proceeding after an indeterminate path check.
- Make successful hard-link publication the explicit commit point; staging-link cleanup is best-effort after publication so cleanup failure cannot be reported as a failed transfer after the destination is already visible.
- Added a stalled unauthenticated-peer regression test asserting no destination or replay state is created.

## v0.27.3 — Add safe activation-file receiver

- Added an authenticated activation receiver that streams to a unique create-new staging file, enforces the existing deadline and SHA-256 checks, syncs the file, then accepts the replay sequence.
- Publishes verified bytes with same-filesystem hard-link semantics, which fails rather than overwriting an existing destination; temporary files are removed on errors and future cancellation.
- Added tests for successful publication, overwrite rejection, and digest-failure non-publication.
- The receiver is a reusable library entry point, not yet wired to a long-running worker listener or model execution service.

# Changelog

## v0.27.2 — Add activation payload transfer deadline

- Added a deadline-bounded wrapper around the fixed-buffer activation payload receiver so stalled peers cannot hold a transfer task indefinitely.
- Timeout and verification failures leave the caller-provided staging sink untrusted; callers must discard it and must not publish it.
- Added an async regression test for a peer that sends no payload bytes.
- The underlying receiver remains caller-composed with socket admission, cancellation, temporary-file cleanup, and replay-guard application; this change does not claim a complete listener or distributed inference.



## v0.27.1 — Stream and verify activation payload bytes

- Added bounded asynchronous payload copying with a fixed 64 KiB scratch buffer and incremental SHA-256.
- Enforces the declared payload length and canonical lowercase digest; rejects truncation and digest mismatch.
- Writes only to a caller-supplied staging sink. Callers must publish the staged artifact only after successful verification; bytes beyond the declared payload remain unread.
- Added loopback tests for multi-buffer payloads, exact-length framing, truncation, and digest mismatch.
- Does not yet provide a socket listener, filesystem publication policy, timeout orchestration, or model execution.


## v0.27.0 — Add bounded activation envelope framing

- Added a four-byte big-endian length-prefixed JSON codec for activation metadata on the separate worker-to-worker TCP stream.
- Rejects zero-length and over-limit frames before allocating the metadata buffer.
- Receiver authenticates the HMAC and verifies the exact destination node and process session before returning metadata to the caller; payload bytes remain unread until these checks succeed.
- Added async loopback tests for valid round-trip, oversized prefix, truncated metadata, wrong key, and wrong recipient.
- Does not yet stream or publish activation payloads, implement socket listeners, or execute model layers. Existing UDP control/data protocols remain unchanged.

# Changelog

## v0.26.0 — Bound activation replay state

- Added a bounded in-memory replay guard keyed by sender node ID and worker process-session ID; accepts only strictly increasing activation sequence numbers.
- Caps tracked sender sessions at 4,096 and fails closed at capacity instead of evicting replay history and reopening replay windows.
- Documents that the guard must run only after envelope authentication, recipient/session validation, and payload digest verification; its lifetime must match the authenticated worker process session.
- Requires canonical lowercase hexadecimal SHA-256 strings in activation envelopes.
- Added tests for duplicate/stale sequence rejection, independent sequence spaces after worker restart, replay-table capacity, and digest canonicalization.
- No wire-format change, network listener, model execution, or claim of distributed inference.


## v0.25.0 — Define authenticated inter-worker activation envelopes

- Added a typed activation metadata envelope binding one intermediate tensor to an inference request, sender/receiver node identities and process sessions, sequence number, transformer layer index, exact tensor descriptor, payload length, and SHA-256 digest.
- Added HMAC-SHA256 signing and verification over deterministic serialized envelope fields; receiver identity/session and request metadata are covered by the signature.
- Enforces metadata size, identifier, digest, sequence, descriptor-size, payload-size, and distinct-worker-session limits before a future data channel accepts a frame.
- Added tests for valid signatures, wrong keys, metadata tampering, zero sequence, descriptor-length mismatch, malformed digests, and same-session routing.
- This is the authenticated activation-frame contract only. It does not yet open sockets, stream activation bytes, execute model layers, or claim distributed inference. Existing UDP data-plane header and control-plane message schema remain unchanged.

# Changelog

## v0.24.0 — Add bounded concurrent GGUF shard staging

- Added coordinator-side shard transfer fan-out with a bounded 1–8 concurrency limit (default 2), using the existing authenticated TCP shard-staging protocol.
- Validates every selected local shard and its lease/session/layer/reservation binding before starting any network transfer; a local preflight failure prevents a partial rollout.
- Keeps each worker-specific request and signed receipt independently bound to the worker process session, allocation lease, shard digest, and exact byte length.
- Collects each worker's outcome without allowing one unreachable or rejecting worker to prevent attempts to remaining workers; returns results in lease order.
- Caps aggregate serialized shard-manifest metadata at 64 MiB per batch, in addition to the 256-worker and 8-transfer limits.
- Keeps the worker listener serial so each node has one bounded shard writer at a time; concurrency is across different workers.
- Adds tests for fan-out limits, duplicate-target rejection, empty batches, and a multi-chunk (>1 MiB) authenticated TCP transfer with signed receipt verification.
- No JSON control-plane schema, TCP shard-stage frame, or fixed 32-byte UDP tensor data-plane wire-format changes. No inference runtime or arbitrary remote execution added.


## v0.22.0 — Verify lease-bound GGUF layer shards

- Added `verify-shard` to validate a generated shard before any network transfer.
- Binds the sidecar manifest to the saved, unexpired allocation lease, coordinator, worker process session, and exact assigned layer range.
- Revalidates the complete lease layer partition and checks that each tensor belongs to the worker's assigned range, non-layer tensor inventory matches the manifest, and tensor storage bytes equal the worker's logical reservation.
- Opens the shard without following symbolic links/reparse points, verifies byte length and SHA-256 through the opened handle, reparses the GGUF container, and compares every tensor name, type, shape, relative offset, and storage length with the manifest.
- Re-hashes the same opened file handle after parsing; rejects expired leases, mismatched manifests, altered payloads, and non-regular artifacts.
- Adds round-trip, altered-manifest, altered-payload, wrong-lease, and Unix symbolic-link regression tests.
- No network staging, runtime loading, or tensor/control-plane wire-format changes are included.


## v0.21.0 — Generate lease-specific GGUF layer shards

- Added an offline shard writer that preserves the source metadata block byte-for-byte, rebuilds aligned tensor descriptors, and copies only tensors assigned by each worker's contiguous layer range.
- Validates the complete unexpired allocation lease, exact tensor-byte accounting, full layer coverage, worker/session identities, and single ownership of non-layer tensors before generating any shard.
- Streams source ranges with a fixed 1 MiB buffer, hashes the source before and after generation through one no-follow handle, reparses each generated container, and records source/shard digests and tensor provenance in a per-worker manifest.
- Adds `shard-gguf` and tests for structurally valid output, raw metadata preservation (including opaque tokenizer bytes), exact tensor payload bytes, digest mismatch, reservation mismatch, node filtering, symlink rejection, and idempotent retry of existing artifacts/manifests.
- Re-checks lease expiry before publication and reuses a matching existing manifest without treating its original generation timestamp as a conflict.
- Shards are partial GGUF containers for a future runtime adapter, not complete models for stock llama.cpp. No network staging, inference execution, or data-plane/control-plane wire changes are included.

## v0.20.0 — Add bounded parallel GGUF staging

- Added coordinator-side multi-worker TCP staging fan-out with a bounded 1–8 concurrency limit (default 2); requests remain independently authenticated and lease/session/layer-range bound.
- Results are collected in placement order and reported per worker; one worker's connection or transfer error no longer prevents the coordinator from attempting the remaining selected workers.
- Added tests for the concurrency limit and multi-worker artifact integrity across transfers larger than the 1 MiB copy buffer.
- Added the `stage-model --parallelism` option and documented trade-offs for constrained LANs. Each worker still serves one upload at a time.
- No control-plane schema, TCP staging frame, or fixed 32-byte UDP tensor data-plane wire-format changes; no model sharding or inference execution added.

## v0.19.0 — Harden staged model file opens

- Open coordinator source models and existing content-addressed worker artifacts without following symbolic links or Windows reparse points; validate and hash the opened file handle rather than reopening a path after a metadata check.
- Added a Unix regression test proving that staged-model hash verification rejects symbolic-link paths.
- Kept the JSON control plane, TCP staging protocol, and fixed 32-byte UDP tensor data-plane framing unchanged.

## v0.18.0 — Add lease-bound GGUF artifact staging over TCP

- Added a separate TCP model-staging service (default port 9004) for reliable, backpressured GGUF artifact delivery; the UDP control-plane schema v9 and fixed 32-byte tensor data-plane header are unchanged.
- Added HMAC-SHA256 stage requests and signed receipts bound to coordinator identity, worker process session, active lease ID, request UUID, model basename, SHA-256, exact byte count, and assigned transformer-layer range.
- Workers accept staging only when the exact allocation lease is active and re-check the lease before publication; mismatched coordinator, node/session, digest, or layer-range requests are rejected.
- Streamed exact model bytes with a 1 MiB bounded buffer, per-read/write idle timeouts, a 256 GiB model-size ceiling, and SHA-256 verification on both ends.
- Publish content-addressed `<sha256>.gguf` artifacts and per-lease JSON receipts only after full verification; interrupted uploads remove their temporary files, and already-verified artifacts are idempotently reused.
- Added `stage-model` CLI and an optional `--node-id` filter; managed workers expose a dedicated `--stage-bind` listener. The complete GGUF is copied to each target at this stage; files are not yet sharded or loaded into llama.cpp.
- Added tests for exact lease binding, signed request tampering, multi-chunk TCP staging, idempotent retry, and interrupted-upload cleanup.
- Bound requests to the actual worker process identity, added a short unauthenticated-header timeout, and tested rejection when a lease is revoked during upload. Staging must complete within the active lease TTL (maximum 300 seconds); renewal/resume is deferred.
- No arbitrary remote execution, model invocation, or UDP congestion-control claim added.

## v0.17.0 — Add authenticated lease status inspection

- Bumped the JSON control-plane schema to version 9; the fixed 32-byte tensor data-plane header and payload framing are unchanged.
- Added HMAC-SHA256, read-only allocation-status queries and replies bound to the coordinator, target node/session, lease ID, and returned active/reserved/expiry state.
- Added worker-side status lookup that reports a lease active only for the current worker process session and owning coordinator; stale-session queries report inactive without reviving or changing a lease.
- Added the `lease-status` CLI command to inspect all nodes in a saved lease record, verifying replies and distinguishing active, inactive, stale-session, mismatched, and unreachable targets.
- Added tests for control datagram bounds, query/reply authentication and field binding, active-session matching, and coordinator isolation.
- No changes to the binary tensor data plane, lease mutation semantics, or remote execution surface; status queries are read-only.

# Changelog

## v0.16.0 — Add authenticated, expiring logical memory leases

- Bumped the JSON control-plane schema to version 8; the fixed 32-byte tensor data-plane header and payload framing are unchanged.
- Added HMAC-SHA256 allocation prepare/reply/release messages bound to the coordinator, target node, target process session, lease ID, GGUF SHA-256, layer range, byte count, and expiry.
- Added a bounded worker-side lease book with 1–300 second TTLs, idempotent prepare/release, current-session checks, available-RAM admission, expiration, and replay tombstones.
- Extended authenticated heartbeats with active reserved-memory totals; the manager dashboard and GGUF planner now report/use schedulable RAM after subtracting those reservations.
- Added `reserve-plan` and `release-lease` CLI commands. The coordinator rechecks GGUF metadata, hashes the exact model file, persists recovery information before contacting workers, and attempts rollback if any worker rejects or times out.
- Placement plans now carry the authenticated worker process-session IDs; stale plans are rejected by the lease command.
- Added allocation message size, HMAC field-binding, lease accounting, idempotence, expiry, session-mismatch, overcommit, and replay tests.
- Reservations are logical accounting only: no OS memory is pinned, no model weights are moved or loaded, and no inference work is executed. Manager inventory and worker leases remain in-memory.
- No change to the binary tensor data plane, no arbitrary remote execution, and no claim of UDP congestion control or production reliability.

## v0.15.0 — Authenticate cluster-manager membership

- Bumped the JSON control-plane schema to version 7; the fixed 32-byte tensor data-plane header is unchanged.
- Required the shared AITP_CLUSTER_KEY on the cluster manager and on nodes that register with it.
- Added HMAC-SHA256 authentication for node registration and heartbeats, binding node metadata, an ephemeral process-session UUID, heartbeat sequence, and available-memory report.
- The manager now rejects invalid registration tags and accepts heartbeats only for the registered session with a strictly increasing sequence.
- Kept discovery requests/announcements metadata-only and unauthenticated; they cannot register a node or authorize workload actions.
- Documented the shared-key trust model, macOS/Linux and Windows setup, and remaining replay/identity limitations.
- Added unit coverage for authenticated registration and heartbeat field binding.
- No tensor data-plane header, payload format, transfer window, or remote execution behavior changed.


## v0.14.0 — Add advisory memory-aware GGUF layer placement

- Added a bounded node-inventory reader that accepts the manager's read-only /api/cluster JSON snapshot or a bare node array.
- Added a deterministic dry-run planner that uses online nodes' current available RAM, with a configurable reserve and stable capacity ordering.
- Groups canonical blk.<layer>.* tensors into transformer layers and finds contiguous layer ranges that minimize the highest planned weight-memory utilization.
- Charges non-layer tensors (including embedding/output tensors) once to the largest-capacity node.
- Fails closed on missing layer metadata, missing layer indices, unsupported tensor sizes, duplicate node IDs, and insufficient usable RAM.
- Added the plan-gguf CLI command with JSON stdout and optional create-new file output.
- Added tests for contiguous placement, shared tensors, offline-node filtering, deterministic ordering, insufficient memory, unsupported tensors, invalid layer indices, duplicate node IDs, and dashboard snapshot parsing.
- No control-plane or data-plane wire changes, remote allocation, model loading, or remote execution.


## v0.13.1 — Correct GGUF tensor-data section offset

- Fixed the GGUF parser to calculate the aligned tensor-data section after reading the complete tensor-info table, rather than after metadata.
- Validate absolute byte ranges only after the correct data-section base is known; unknown-size tensors still require an in-file starting offset.
- Expanded the cross-format synthetic test to read every mapped tensor range byte-for-byte, which exposed this pre-existing offset bug.
- Bumped the package patch version to 0.13.1; the control-plane schema remains version 6.
- No data-plane header, admission, or transfer framing changes.

## v0.13.0 — Expanded GGML quantized tensor transfer descriptors

- Added exact AITP block encodings for Q8_1, Q2_K through Q8_K, and IQ1/IQ2/IQ3/IQ4 variants, including IQ1_M.
- Added raw I16 and F64 descriptor widths and GGUF type-ID mappings.
- Added cross-coverage tests that open synthetic GGUF files, validate supported type descriptors and exact byte lengths, and read selected source ranges back byte-for-byte.
- Bumped the control-plane schema to version 6 for the expanded descriptor variants and the package to 0.13.0.
- Preserved the 32-byte binary data-plane header, authenticated range streaming, bounded transfer path, and fail-closed behavior for unverified types.
- No dequantization, arbitrary strided views, llama.cpp layer execution, workload scheduler, or remote code execution added.

## v0.12.0 — Direct GGUF tensor range transfer

- Added a secure GGUF tensor-source API that parses and validates metadata on the same opened file handle returned for streaming.
- Added exact AITP descriptor mappings for F32/F16/BF16/I8/I32/I64 and Q4_0/Q4_1/Q5_0/Q5_1/Q8_0 tensor formats; unsupported encodings fail closed.
- Added `send-gguf-tensor` to authenticate a worker tensor offer and stream only the selected tensor's validated byte range directly from the original GGUF file.
- Generalized the authenticated sender with a bounded file-range API; ordinary `send-tensor` remains supported.
- Kept the 32-byte binary packet header, authenticated payload framing, worker admission, and 1 GiB per-tensor ceiling unchanged.
- Added tests for raw GGUF range reading, quantized descriptor mapping, unsupported format rejection, and multi-chunk ranged loopback transfer.
- No complete-model loading, tensor extraction copy, llama.cpp execution, layer scheduling, or arbitrary remote execution added.

## v0.11.0 — GGUF metadata inspector and dashboard model catalog

- Added a bounded little-endian GGUF v2/v3 reader for headers, selected architecture metadata, and tensor descriptors.
- Skips tokenizer arrays and tensor payload data without allocating model-sized buffers.
- Calculates storage sizes for a documented subset of GGML tensor formats and reports unknown/newer types without guessing.
- Validates file bounds, metadata/tensor count limits, dimensions, alignment, duplicate names, known tensor ranges, and overlapping known-size tensors.
- Added `inspect-gguf` and `gguf-catalog` CLI commands.
- Added a local `AITP_MODEL_DIR` scanner (16 top-level files per scan) and model cards in the read-only dashboard, refreshed every 30 seconds.
- Added synthetic GGUF fixtures for metadata, tokenizer string arrays, supported/unknown types, metadata-only files, truncation, invalid alignment, and overlapping ranges.
- No GGUF weights are loaded; no model allocator, llama.cpp adapter, workload scheduler, or remote execution was added. The 32-byte tensor data-plane header remains unchanged.

## v0.10.0 — Verified streaming runtime handoff

- Added a read-only runtime handoff API that validates a tensor manifest and opens its payload as a streaming reader.
- Verifies regular-file type, exact byte length, and SHA-256 using the same open file handle returned to the adapter; rewinds the reader to byte zero.
- Rejects final-component symbolic links on Unix and Windows reparse points on Windows.
- Avoids copying the complete tensor into a second in-memory buffer.
- Added the `prepare-tensor` CLI command for bounded sidecar parsing and targeted pre-handoff verification.
- Added tests for reader contents, digest mismatch, and symbolic-link rejection on Unix.
- No llama.cpp integration, model loading, workload scheduler, or remote execution added; the 32-byte data-plane header is unchanged.

## v0.9.0 — Durable tensor manifests and local catalog

- Added versioned JSON sidecars for completed authenticated tensor payloads, including the typed descriptor, sender identity, offer sequence, transfer ID, exact byte length, commit timestamp, payload basename, and SHA-256 digest.
- Publish payload and manifest through same-directory staging/rename steps; the catalog ignores manifests whose payload is absent, not a regular file, or has the wrong length.
- Added a bounded local tensor-store scanner and an explicit SHA-256 verification helper.
- Added the `catalog` CLI command with optional `--verify-hashes` and custom `--directory`.
- Expanded the existing read-only dashboard with recent local tensor artifacts, tensor count, total bytes, descriptor metadata, and digest.
- Clarified that the dashboard catalog scans only the dashboard host's local AITP_TENSOR_DIR; remote node stores are not aggregated.
- Added manifest validation, path-safety, catalog filtering, post-commit mutation detection, and end-to-end manifest assertions.
- No runtime loader, model execution, arbitrary remote commands, or change to the 32-byte data-plane header.

## v0.8.0 — Authenticated tensor payload transfer

- Connected authenticated tensor offers to a worker-side UDP data receiver.
- Added the `send-tensor` CLI path: signed metadata admission followed by authenticated chunk transfer using the same sender socket/peer identity.
- Preserved the existing 32-byte binary header; appended HMAC-SHA256 tags after payloads and kept authenticated datagrams at or below 1200 bytes.
- Added exact file-size, per-chunk length, source endpoint, transfer ID, CRC32, HMAC, sequence-coverage, and final-length checks.
- Added bounded temporary-file staging and final-name commit after complete verification; retained a 1 GiB per-tensor cap and one active transfer per worker.
- Bounded duplicate-FIN response state to 256 completed transfers.
- Added a multi-chunk loopback integration test that verifies committed bytes match the sender input.
- No model loading, tensor allocator, or remote execution was introduced; UDP fixed-window retry is not congestion control.

## v0.7.0 — Read-only cluster dashboard

- Added a responsive web dashboard served by the cluster manager over HTTP.
- Added a read-only JSON snapshot endpoint at /api/cluster with node status, addresses, CPU, RAM, accelerator inventory, and heartbeat age.
- Dashboard refreshes every two seconds and reports online/offline node counts and aggregate CPU/RAM.
- Dashboard binds to 127.0.0.1:9003 by default; LAN exposure requires an explicit --dashboard-bind override.
- Kept dashboard/control-plane HTTP separate from the UDP tensor data plane.
- Added dashboard snapshot serialization and static UI smoke tests.
- No remote execution, workload-control endpoints, or tensor transfer behavior added.

## v0.6.0 — Authenticated tensor-offer admission

- Added HMAC-SHA256 authentication for tensor-offer requests and replies using a shared 32+ byte AITP_CLUSTER_KEY.
- Added worker-side descriptor validation, a 1 GiB per-offer ceiling, a 32-entry pending queue, a 30-second expiry, and per-sender replay-sequence checks.
- Added an offer CLI command that submits a JSON descriptor and verifies the worker's signed reply.
- Persisted offer sequence counters alongside the persistent node identity.
- Kept tensor bytes off the control plane; no payload buffers are allocated and the 32-byte data-plane header is unchanged.
- Bumped the control-plane version to 5.
- Added HMAC, replay, admission-limit, expiry, and control-message serialization tests.

## v0.5.0 — Typed tensor descriptors

- Added bounded tensor metadata with dtype, shape, layout, storage encoding, tensor ID, and exact byte length.
- Added raw tensor sizing plus GGML Q4_0/Q4_1/Q5_0/Q5_1/Q8_0 block-size calculations.
- Added checked arithmetic, rank/name/size limits, and descriptor validation.
- Added a versioned TensorOffer control-plane message; the existing 32-byte binary data-plane header is unchanged.
- Added tests for raw and quantized sizing, invalid dimensions, overflow, incompatible layout/dtype, and control-message round trips.

## v0.4.0 — CPU and accelerator inventory

- Added CPU model reporting.
- Added best-effort NVIDIA GPU detection via nvidia-smi.
- Added macOS system_profiler GPU detection and Apple Silicon unified-memory labeling.
- Added Windows video-controller detection via PowerShell CIM and Linux display-controller detection via lspci.
- Included accelerator inventory in node registration/discovery and manager output.
- Added tests for unified-memory reporting.
- Bumped the control-plane version to 3 for the expanded registration schema.
- Probes fail gracefully when optional vendor tools are unavailable.

## v0.3.1 — Hardware memory inventory

- Added cross-platform total and available system RAM reporting through sysinfo.
- Included available RAM in sequence-numbered heartbeats so the manager sees changing memory pressure.
- Bumped the control-plane protocol version to 2 for the expanded node/heartbeat schema.
- Added metadata validation and a 256-node registration cap to limit accidental or hostile LAN registry growth.
- Retained offline node entries for a bounded period, then pruned them.
- Added serialization and validation tests for memory metadata and heartbeats.

## v0.3.0 — Persistent identity and cluster heartbeats

- Persisted a UUID node identity locally across agent restarts.
- Added manager registration and sequence-numbered heartbeat control messages.
- Added a cluster manager that tracks registered nodes and marks them OFFLINE after a configurable heartbeat timeout.
- Kept control-plane messages separate from the binary tensor data plane.
- Added control-message round-trip tests for registration and heartbeat messages.
- Documented manager/node startup, identity storage locations, firewall requirements, and security limitations.

## v0.2 — LAN discovery

- Added a separate Serde/JSON control-plane message model in src/control.rs.
- Added the node command as a lightweight UDP discovery responder.
- Added the discover command for IPv4 broadcast discovery with nonce matching and duplicate suppression.
- Added node metadata for hostname, OS, architecture, logical CPU count, and inference port.
- Added control-message serialization tests and documented firewall, broadcast, and security limitations.
- Preserved the v0.1 UDP tensor data-plane wire format and sender/receiver commands.

## v0.1 — Initial transport prototype

- Added a fixed 32-byte binary packet header.
- Added chunked UDP file/tensor-stand-in transfers.
- Added per-chunk CRC32 checks, acknowledgments, retries, and a final transfer confirmation.
- Added sender and receiver CLI commands.


## [0.23.0] - Authenticated GGUF shard staging

- Added a dedicated TCP shard-staging listener (default port 9005), separate from the full-model staging listener, UDP control plane, and fixed 32-byte UDP tensor data plane.
- Added \`stage-shards\` to locally verify worker-specific GGUF shards, authenticate the complete lease/manifest/request binding with HMAC-SHA256, and stream only the selected shard to its assigned worker.
- Workers validate coordinator, worker process session, layer range, exact reserved bytes and lease expiry against the active in-memory allocation; received artifacts are SHA-256 checked, reparsed by the GGUF shard verifier, and published without overwriting existing files.
- Added idempotent checks for already-staged matching artifacts and tests for request authentication, lease/manifest tampering, expired leases, and exact reservation checks.
- Bulk shard transfers use bounded TCP streaming with a 1 MiB buffer and idle timeouts. No inference runtime or remote code execution was added.
- No change to UDP control protocol v9 or the fixed 32-byte tensor data-plane header.


## Authenticated activation sender CLI (v0.27.7)

Added `send-activation` to stream a local tensor payload to a worker's authenticated activation TCP listener. The command requires `AITP_CLUSTER_KEY`, explicit sender/receiver node and process-session IDs, a nonzero monotonic sequence, layer index, and a JSON `TensorDescriptor`. It validates that the descriptor byte length matches a regular non-empty input file within the 1 GiB protocol limit, hashes the file before sending, signs the activation envelope, streams in 64 KiB chunks, and hashes the second pass to detect local file changes during transfer. The receiver independently authenticates the envelope and verifies the exact payload length and SHA-256 before publication. This command transfers an artifact only; it does not execute a layer or acknowledge runtime consumption.


## v0.28.1

- Fix the digest-failure receiver test to pass the new optional allocation-book argument explicitly.
- Preserve the test's intended no-allocation helper path; the live TCP service continues to require a shared allocation book.
