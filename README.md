# AITP — AI Transport Protocol

AITP is an experimental Rust prototype for transporting tensor-like payloads between machines for distributed LLM inference. It separates a binary UDP data plane from a JSON control plane for LAN discovery and node liveness.

This is an early prototype, not production-ready networking software. Do not expose its unauthenticated UDP services to untrusted networks.

## Requirements

- Stable Rust toolchain
- Machines reachable on the same LAN

## Build and test

    cargo build --release
    cargo test

## Run a cluster manager

Start the manager on one machine:

    cargo run --release -- manager --bind 0.0.0.0:9002 --timeout-ms 5000

Open the read-only cluster dashboard at http://127.0.0.1:9003. The HTTP listener binds to localhost by default. To view it from another trusted LAN machine, explicitly set `--dashboard-bind 0.0.0.0:9003` and allow TCP port 9003 through the manager firewall. Do not expose the dashboard to the public internet.

The dashboard polls `/api/cluster` every two seconds and displays registered nodes, online/offline state, CPU model/core count, total RAM, schedulable RAM after AITP leases, reserved bytes, accelerator inventory, node address, and heartbeat age. It has no workload-control or remote-execution endpoints.

The manager accepts node registrations and periodic heartbeats. It prints a cluster inventory and marks nodes OFFLINE when no heartbeat has arrived within the configured timeout.

## Join a node to the manager

On each Mac, Windows, or Linux machine:

    cargo run --release -- node --bind 0.0.0.0:9001 --data-port 9000 --manager 192.168.1.10:9002 --heartbeat-ms 1000

The node reports CPU model, logical CPU count, total RAM, current available RAM, and best-effort GPU inventory. When AITP_CLUSTER_KEY is configured, it also starts an authenticated inter-worker activation TCP listener (default port 9006); set --activation-bind to change its bind address. Verified activation payloads are stored under ./aitp-activations by default; set AITP_ACTIVATION_DIR to choose another trusted, process-owned directory. NVIDIA devices are queried through nvidia-smi; macOS uses system_profiler (Apple Silicon GPUs are marked as sharing unified system memory); Windows uses PowerShell CIM; Linux falls back to lspci. Available RAM is refreshed in each sequence-numbered heartbeat.

Replace 192.168.1.10 with the manager machine's LAN address.

Each node creates a UUID once and stores it locally:
- macOS/Linux: ~/.aitp/node-id
- Windows: %APPDATA%\aitp\node-id

Restarting the agent preserves its node ID. Deleting this file creates a new identity. The node sends a registration on startup and then sequence-numbered heartbeats at the configured interval.

The manager keeps its inventory in memory; restarting the manager clears the current inventory. The manager does not issue remote commands or execute workloads.

## Discover nodes without a manager

Start the node agent:

    cargo run --release -- node --bind 0.0.0.0:9001 --data-port 9000

Discover from another machine:

    cargo run --release -- discover --target 255.255.255.255:9001 --wait-ms 1500

For networks with a specific subnet broadcast address, use that address instead (for example 192.168.1.255:9001).

Discovery advertises hostname, operating system, CPU architecture, logical CPU count, and inference/data port. Discovery is IPv4 broadcast only. Some Wi-Fi access points block client-to-client traffic or broadcast packets.

## Transfer a tensor stand-in

Start a receiver:

    cargo run --release -- receive --bind 0.0.0.0:9000 --output received.tensor

Send a file from another machine:

    cargo run --release -- send --target 192.168.1.50:9000 --input test-tensor.bin --tensor-id 1

Replace the address with the receiver's LAN IP. Allow inbound UDP port 9000 through the receiver's firewall.

## Data-plane wire format v0.1

All integers are big-endian. Header size is 32 bytes.

| Offset | Size | Field |
|---:|---:|---|
| 0 | 4 | Magic AITP |
| 4 | 1 | Version |
| 5 | 1 | Packet kind: DATA=1, ACK=2, FIN=3, FIN_ACK=4 |
| 6 | 2 | Flags |
| 8 | 4 | Message ID |
| 12 | 4 | Tensor ID |
| 16 | 4 | Sequence number |
| 20 | 2 | Payload length |
| 22 | 2 | Reserved |
| 24 | 4 | CRC32 of payload |
| 28 | 4 | Worker ID |

Datagrams are capped at 1200 bytes to reduce IP fragmentation risk. Payload chunks are at most 1168 bytes.

## Tensor descriptor metadata v0.5

AITP now defines a bounded `TensorDescriptor` schema for the worker-execution milestone. A descriptor carries the tensor ID (matching the existing 32-byte data-plane header), name, logical dtype, shape, layout, storage encoding, and exact byte length. Raw F32/F16/BF16/integer storage is supported, along with initial GGML Q4_0, Q4_1, Q5_0, Q5_1, and Q8_0 block-size calculations. Descriptors are validated with checked arithmetic, a maximum rank of 8, and a 1 TiB safety ceiling.

`ControlMessage::TensorOffer` carries an authenticated metadata offer. The node agent verifies its HMAC, descriptor size, sender sequence, and bounded pending-queue capacity, then returns a signed admission reply. The data plane remains separate and the 32-byte header is unchanged; this milestone does not allocate tensor buffers or receive payload bytes.

## Authenticated tensor-offer admission v0.6

A node validates incoming tensor metadata offers when the AITP_CLUSTER_KEY environment variable is configured. A node that registers with a cluster manager must use the same key as the manager; manager membership is authenticated in v0.15. Use the same random secret (at least 32 bytes) on all participating machines. Generate one with openssl rand -hex 32 and set it in each process environment.

macOS/Linux:

    export AITP_CLUSTER_KEY="paste-the-same-secret-on-each-machine"
    cargo run --release -- node --bind 0.0.0.0:9001 --data-port 9000

Windows PowerShell:

    $env:AITP_CLUSTER_KEY = "paste-the-same-secret-on-each-machine"
    cargo run --release -- node --bind 0.0.0.0:9001 --data-port 9000

Submit a descriptor from another machine for metadata-only admission:

    cargo run --release -- offer --target 192.168.1.50:9001 --descriptor examples/tensor-descriptor.json

## Authenticated tensor payload transfer v0.8

Transfer a matching tensor file in one authenticated operation:

    cargo run --release -- send-tensor --target 192.168.1.50:9001 --descriptor examples/tensor-descriptor.json --input layer-weights.bin

The `send-tensor` command first obtains a signed admission response, then streams the file over the authenticated binary data plane. The descriptor's `byte_len` must exactly match the input file size. The worker's data port defaults to UDP 9000; override it with `--data-target 192.168.1.50:9000` when needed. The sender reuses the same UDP socket for the offer and payload transfer so the worker can bind the data packets to the peer endpoint recorded during admission.

When `AITP_CLUSTER_KEY` is configured, the node binds its data receiver on `--data-port` and stores completed tensors in `AITP_TENSOR_DIR` (default: `aitp-tensors/`). Each binary datagram keeps the existing 32-byte header and appends a 32-byte HMAC-SHA256 tag after the payload. Authenticated payload chunks are sized so the complete datagram remains at or below 1200 bytes.

The worker validates the HMAC, source endpoint, message ID, tensor ID, sequence, exact per-chunk length, CRC32, full chunk coverage, and declared final length. It writes to a bounded temporary file and renames it to a `.tensor` file only after all chunks verify. The current receiver admits one active transfer at a time, enforces a 1 GiB tensor ceiling, and keeps a bounded 256-entry duplicate-FIN response cache for 60 seconds.

This transfers tensor bytes to disk; it does **not** load the tensor into an inference runtime or execute a model layer. The older generic `send`/`receive` commands remain unauthenticated compatibility paths and should only be used on a trusted network.

## Durable tensor manifests and local catalog v0.9

Every completed authenticated transfer now publishes a JSON sidecar next to its payload. For example, `<generated-id>.tensor` is paired with `<generated-id>.json`. The manifest contains a schema version, sender node identity, offer sequence, transfer message ID, the complete typed tensor descriptor, exact byte length, commit timestamp, payload basename, and SHA-256 digest computed from the staged bytes before commit.

The receiver stages the manifest, renames the verified payload into place, then publishes the sidecar. The dashboard catalog accepts only bounded, valid manifests whose referenced payload is a regular file with the declared length. It does not re-hash payloads on every refresh; use the explicit catalog verification option before runtime handoff.

List the most recent local artifacts:

    cargo run --release -- catalog

Recompute SHA-256 for the displayed artifacts:

    cargo run --release -- catalog --verify-hashes

Use `--directory /path/to/aitp-tensors` to inspect a different store. The catalog displays at most the 32 most recent valid manifests; verification checks those displayed entries. The default store directory is `AITP_TENSOR_DIR`, or `aitp-tensors/` when the variable is unset.

## Verified runtime handoff v0.10

AITP now exposes a local runtime-handoff API for committed tensor artifacts. `runtime::open_verified_tensor(directory, manifest)` validates the typed manifest, opens the payload read-only without following a final-component symbolic link/reparse point on supported desktop platforms, checks the exact byte length, computes SHA-256 through that same open file handle, and rewinds it to byte zero. The returned `VerifiedTensor` exposes the descriptor and manifest plus the already-open streaming reader. A runtime adapter should consume that reader rather than reopening a payload path from untrusted metadata; tensor bytes are not copied into a second full-size buffer.

Validate one artifact from the command line:

    cargo run --release -- prepare-tensor --manifest aitp-tensors/<artifact>.json

Use `--directory /path/to/aitp-tensors` when the sidecar and payload are stored separately. The command reads only a bounded JSON sidecar, verifies the corresponding payload, and prints its descriptor and digest. It does not load the tensor into a model, allocate a tensor-sized buffer, or execute any remote workload. The API is the handoff point for a future llama.cpp adapter; model/runtime compatibility and layer execution are not implemented yet.

## GGUF model inspection and local model catalog v0.11

AITP includes a bounded, read-only GGUF v2/v3 inspector. It reads the header, selected architecture metadata, and tensor descriptor table; it seeks over tokenizer arrays and tensor payload bytes instead of loading model weights. Tensor dimensions are preserved in GGML order (dimension zero is the innermost axis).

Inspect one model:

    cargo run --release -- inspect-gguf --input /path/to/model.gguf --tensor-limit 20

List models in the local catalog:

    cargo run --release -- gguf-catalog

Set `AITP_MODEL_DIR` to choose the model directory (default: `./aitp-models/`). The cluster dashboard scans up to 16 top-level `.gguf` files in this directory every 30 seconds and displays model name, architecture, file size, layer/context/embedding metadata, tensor count, parameter estimate, and the observed tensor-type mix. This is a local inventory on the dashboard host; model files are not copied to workers.

The initial inspector accepts little-endian GGUF v2/v3. It calculates storage sizes for a defined subset of GGML types (F32/F16, Q4/Q5/Q8, K-quants, IQ types, integer types, and BF16). Unknown/newer tensor type IDs are reported without guessing their byte sizes. Big-endian GGUF is not supported. The reported parameter estimate is the sum of tensor element counts; it is not a model-quality or runtime-memory estimate.

**This is metadata inspection only.** AITP still does not load GGUF weights, map tensors into a llama.cpp context, partition layers, or execute inference.


### Direct GGUF tensor transfer v0.13

Send one supported tensor from a GGUF file directly to a node without first extracting it to a separate temporary tensor file:

    export AITP_CLUSTER_KEY="same-32-byte-or-longer-secret-used-by-worker"
    cargo run --release -- send-gguf-tensor \
      --target 192.168.1.50:9001 \
      --model ./aitp-models/model.gguf \
      --tensor-name blk.0.attn_q.weight \
      --tensor-id 17

The command parses and validates the GGUF tensor table from a securely opened model file, constructs a typed descriptor for the selected tensor, obtains authenticated worker admission, then streams only that tensor's byte range from the same open file handle. It does not load the complete model or create an extracted copy. The existing 32-byte packet header and authenticated chunk format are unchanged.

The v0.13 transfer mapping covers raw F32/F16/BF16/I8/I16/I32/I64/F64 plus Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q8_1, Q2_K through Q8_K, and IQ1/IQ2/IQ3/IQ4 variants (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, and IQ4_XS). Block sizes and type IDs are cross-checked against llama.cpp ggml-common.h; descriptors preserve the opaque encoding and GGML dimension order (dimension zero is the innermost block axis), and validate exact per-row storage sizes with checked arithmetic. Q8_1 and Q8_K are included for format completeness and commonly support intermediate quantization/dot-product paths rather than ordinary model weights. TQ1_0, TQ2_0, MXFP4, and other unverified/newer encodings still fail closed. This metadata mapping does not dequantize bytes or prove that a tensor is executable by a particular runtime. The control-plane schema is version 6 so older workers reject the expanded descriptor encoding set rather than misinterpreting it. The existing worker limit of 1 GiB per tensor still applies. This sends a single tensor artifact, not a complete model and not an executable model layer.


## Memory-aware GGUF layer-placement preview v0.14

The **plan-gguf** command creates a read-only placement proposal from one local GGUF file and a JSON snapshot of the manager's current node inventory. It never contacts workers, reserves remote memory, transfers weights, or starts inference.

Export the current manager snapshot (run the manager and node agents first):

    curl http://127.0.0.1:9003/api/cluster --output cluster.json

Generate a placement preview:

    cargo run --release -- plan-gguf \
      --model ./aitp-models/model.gguf \
      --nodes cluster.json \
      --reserve-percent 20 \
      --output model-placement.json

The input may be the full /api/cluster response or a bare JSON array of node objects. Offline nodes are ignored. The planner uses each online node's latest available_memory_bytes, subtracts the requested reserve (20% by default), and sorts nodes by usable RAM with a stable node-ID tie-break. It sums the known storage bytes of each canonical blk.<layer>.* tensor, then finds a contiguous layer partition that minimizes the highest planned weight-memory utilization. Layer order is preserved. Tensors outside blk.<layer>.* names (for example embeddings and output weights) are charged once to the largest-RAM node.

Planning fails closed when GGUF layer metadata or a layer index is missing, tensor sizes are unsupported, node IDs are duplicated, or the estimated weights do not fit within usable RAM. The default output is JSON on stdout. The --output option writes a new file and refuses to overwrite an existing path.

This is a weight-storage estimate, not an inference-memory guarantee. It excludes KV cache, activations, runtime workspaces, allocator overhead, model replicas, transfer buffers, and network/compute performance. The planner does not use GPU VRAM or accelerator capability yet. It is a precursor to live workload allocation, not a llama.cpp loader or execution path.

## Cluster dashboard v0.7

The manager serves a responsive, read-only web dashboard over HTTP. The dashboard is intentionally separate from the UDP tensor data plane and reads a snapshot of the manager's in-memory node inventory. It does not issue commands to nodes, allocate workloads, or execute code. The default bind is localhost; LAN exposure requires an explicit bind-address override. The dashboard currently has no authentication or TLS, so keep it on localhost or a trusted isolated LAN.

The v0.9 dashboard also shows valid tensor manifests found in the dashboard host's local `AITP_TENSOR_DIR`. This is a local-store view, not a remote cluster-wide tensor inventory: worker directories on other machines are not scanned or fetched yet. The UI checks manifest structure and payload length but does not hash large tensors on each refresh.

## Current limitations

- The legacy generic send/receive path uses batches of up to 512 chunks. The authenticated tensor path uses a fixed 32-packet window with bounded pacing and retries; it is not congestion control.
- No congestion control, adaptive rate control, selective ACK ranges, adaptive MTU, encryption, or multi-transfer multiplexing. The authenticated tensor path uses HMAC-SHA256 per datagram, but UDP retransmission and fixed pacing are still experimental and LAN-only.
- UDP reliability is experimental; this implementation is not a replacement for a mature congestion-controlled transport.
- The authenticated tensor receiver handles one active transfer per worker. The legacy generic receiver writes to one configured output path.
- The legacy generic sender reads its input file into memory. The authenticated `send-tensor` path reads bounded windows from disk.
- IPv4 discovery requests and announcements remain unauthenticated metadata-only beacons; an announcement is a discovery hint, not proof of node identity. Manager registration and heartbeats require HMAC authentication with AITP_CLUSTER_KEY. A managed node refuses to start without the key, and the manager refuses to start without it.
- Manager membership uses one shared cluster key, not per-node certificates. Any holder of that key can impersonate a node ID; HMAC does not encrypt metadata or protect against a compromised endpoint. Heartbeat sequence numbers are checked within the current registered process session; manager inventory and replay state are in-memory and reset on manager restart.
- Manager inventory is in-memory and is lost when the manager restarts.
- The authenticated tensor receiver stages completed payloads to disk and publishes a SHA-256 manifest. v0.10 adds a verified streaming file handle for runtime adapters, but there is not yet a tensor allocator, mmap-backed adapter, model loader, or inference execution path. Verification occurs when the handle is opened; keep the local tensor store trusted and do not modify a payload while a runtime is consuming its open handle. The dashboard's artifact catalog is local to the manager host and does not aggregate remote worker stores.
- The GGUF v0.11 inspector reads bounded model metadata and tensor descriptors only. It is not a GGUF loader; unsupported tensor type sizes are left unknown, and big-endian GGUF is rejected.
- GGUF transfer descriptors currently describe contiguous GGML tensor storage only; arbitrary tensor views/strides, dequantization, and runtime operation compatibility are not implemented.
- No inference-runtime integration, GPU-direct networking, RDMA, or zero-copy path. The v0.14 planner remains an advisory weight-placement estimate; v0.16 adds expiring logical RAM leases only. Leases do not pin OS memory, transfer weights, or load models.
- Hardware inventory includes CPU model, OS, architecture, logical CPU count, total RAM, periodically refreshed available RAM, and best-effort accelerator names/vendors/memory. NVIDIA VRAM is reported when nvidia-smi is installed. Apple Silicon is represented as an integrated GPU sharing unified system memory. Some platform probes identify devices without reliable VRAM data. Compute capability, utilization, and measured throughput are not yet reported.

## Roadmap

1. Add congestion control, pacing, selective acknowledgments, and robust transfer IDs.
2. Add persistent node identities, heartbeats, and disconnect detection. (Implemented in v0.3.)
3. Report CPU model and best-effort GPU/accelerator inventory. (Initial probes added in v0.4.)
4. Define and validate tensor descriptors and control-plane offers. (Schema added in v0.5.)
5. Authenticate and bound worker tensor-offer admission. (Initial metadata-only path added in v0.6.)
6. Bind accepted offers to an authenticated, bounded tensor receive path without changing the 32-byte data-plane header. (Initial disk-staging transfer path and loopback integration test added in v0.8.)
7. Publish durable tensor manifests and provide a local artifact catalog with explicit SHA-256 verification. (Added in v0.9.)
8. Add a verified streaming runtime handoff from a manifest to an open payload reader. (Added in v0.10.)
9. Inspect GGUF model metadata and tensor tables, and surface a local model catalog in the dashboard. (Added in v0.11; metadata inspection only.)
10. Stream validated GGUF tensor byte ranges from the original model file to workers for the initial supported type subset. (File-backed range transfer added in v0.12; llama.cpp mapping remains to be validated.)
11. Add exact GGML storage/stride coverage for common K-quants and IQ formats, then validate tensor mapping against llama.cpp. (Descriptor mapping and synthetic file-range tests added in v0.13; runtime decoding remains unverified.)
12. Integrate llama.cpp on CPU first and execute a remote layer on a worker.
13. Implement pipeline partitioning: place contiguous transformer layer ranges on workers, transfer activations, and stream generated tokens.
14. Add automatic memory-aware placement, then GPU/Metal/CUDA acceleration and performance tuning. (CPU-RAM dry-run planning added in v0.14; authenticated, expiring logical reservations added in v0.16. Runtime-aware memory sizing and actual allocation remain future work.)
15. Add congestion control and end-to-end benchmarking. (Manager registration and heartbeat HMAC authentication were added in v0.15; the shared key is not encryption or per-node identity.)
16. Add a cluster dashboard for live node inventory. (Initial read-only dashboard added in v0.7; local tensor catalog added in v0.9; local GGUF catalog added in v0.11.)

## Authenticated manager membership v0.15

The cluster manager now requires AITP_CLUSTER_KEY. A node started with --manager also requires the same key. Registration signs the complete node announcement and a fresh UUID process-session ID; heartbeats sign the node ID, session ID, sequence number, raw available-memory value, and active logical-reservation total. The manager accepts heartbeats only for the currently registered session and only when the sequence increases. The control-plane schema is version 9; older agents must be upgraded together.

macOS/Linux:

    export AITP_CLUSTER_KEY="$(openssl rand -hex 32)"
    cargo run --release -- manager --bind 0.0.0.0:9002
    cargo run --release -- node --bind 0.0.0.0:9001 --data-port 9000 --manager 192.168.1.10:9002

Windows PowerShell (set the same secret on the manager and every node):

    $env:AITP_CLUSTER_KEY = "paste-the-same-64-character-hex-secret-on-each-machine"
    cargo run --release -- manager --bind 0.0.0.0:9002
    cargo run --release -- node --bind 0.0.0.0:9001 --data-port 9000 --manager 192.168.1.10:9002

Discovery requests and announcements remain unauthenticated so nodes can be found before joining a managed cluster. They expose metadata only and do not authorize registration or workload actions. The shared key is a cluster-wide trust boundary: it is not encryption, does not create distinct per-node credentials, and should be protected like a password. No remote command or arbitrary code execution endpoint is exposed.

## Live logical memory leases v0.16

The `plan-gguf` command remains a dry-run planner. v0.16 adds a separate, explicit operator step that asks each selected worker to hold a **short-lived logical RAM reservation** for its assigned tensor bytes. This is admission/accounting state in the worker process, not an OS memory allocation and not a model deployment.

Create a fresh plan from the current manager snapshot, so the plan contains the currently registered worker process-session IDs:

    curl http://127.0.0.1:9003/api/cluster --output cluster.json
    cargo run --release -- plan-gguf \
      --model ./aitp-models/model.gguf \
      --nodes cluster.json \
      --reserve-percent 20 \
      --output model-placement.json

Acquire the reservations (the default lease is 120 seconds; the allowed range is 1–300 seconds):

    cargo run --release -- reserve-plan \
      --plan model-placement.json \
      --model ./aitp-models/model.gguf \
      --output model-lease.json \
      --ttl-secs 120

Release them early:

    cargo run --release -- release-lease --lease model-lease.json

Inspect the live worker-side state at any time:

    cargo run --release -- lease-status --lease model-lease.json

The status command sends an authenticated, read-only query to each recorded worker. It distinguishes active reservations from expired/released leases, replaced worker process sessions, inconsistent reservation details, and unreachable workers. It does not change lease state; use `release-lease` to release active reservations.

Run these commands with the same `AITP_CLUSTER_KEY` used by the manager and worker agents. The coordinator re-inspects the exact GGUF metadata, streams a SHA-256 hash of the model file, then sends authenticated prepare requests directly to the selected workers' control-plane UDP endpoints. Workers validate the target node ID and process-session ID, expiry, replay state, and current unreserved system RAM. The manager dashboard and subsequent plans show schedulable RAM after the reserved total is subtracted.

The coordinator writes the lease record with create-new semantics before contacting workers. It attempts to release all targets if any prepare is rejected or times out. When rollback cannot be confirmed, it retains the record and prints the `release-lease` recovery command. A lease also expires automatically; a worker restart clears that worker's in-memory reservations and changes its process-session ID, so make a fresh cluster snapshot and placement after restarts.

The v0.16 lease mechanism is logical accounting only: it does **not** pin or allocate physical memory, and it cannot stop unrelated processes from consuming memory after a lease is granted. Worker lease state is in-memory. The v0.18 staging command below transfers the full GGUF artifact to disk over a separate TCP stream; it does not load model weights, allocate runtime tensors, or execute a llama.cpp context. Allocation/status control messages remain small authenticated UDP datagrams with bounded retries, not a production congestion-controlled transport. Anyone with the shared cluster key can request or release reservations or stage artifacts against leases they control; there is no per-user authorization or per-node credential system.

## Authenticated lease status v0.17

The `lease-status` command queries every target in a saved lease record and verifies a signed status reply from each worker. Replies bind the coordinator, node, current worker process session, lease ID, a fresh per-query UUID, active flag, reserved byte count, and expiry. The UUID prevents a captured response from satisfying a later status query. A worker restarted since planning reports its new session and an inactive lease, which helps identify stale records after process restarts. Unreachable workers are reported separately; their leases expire automatically within the configured TTL. Status queries are read-only and do not renew, release, or recreate reservations. The control-plane schema is version 9; upgrade the manager and all workers together.

## Lease-bound GGUF artifact staging v0.18

A managed worker with `AITP_CLUSTER_KEY` starts a dedicated TCP model-staging listener on `0.0.0.0:9004` by default. Override it with `--stage-bind` when starting the node. Allow that TCP port through the trusted-LAN firewall. This is a separate stream service; it does not use the fixed-header UDP tensor data plane for large model files.

After creating and reserving a placement:

    cargo run --release -- stage-model --lease model-lease.json --model ./aitp-models/model.gguf

The coordinator must be the node identity that created the lease, and the source model's basename, file length, and SHA-256 must match the saved record. The command stages to every target in the lease. To retry or inspect one worker only:

    cargo run --release -- stage-model --lease model-lease.json --model ./aitp-models/model.gguf --node-id WORKER_UUID

For a worker using a non-default TCP port, pass the same port to the coordinator:

    cargo run --release -- stage-model --lease model-lease.json --model ./aitp-models/model.gguf --stage-port 9104

The coordinator can upload to several workers concurrently while keeping the number of open streams bounded:

    cargo run --release -- stage-model --lease model-lease.json --model ./aitp-models/model.gguf --parallelism 4

`--parallelism` accepts 1–8 and defaults to 2. A low value is preferable on Wi-Fi or when disk bandwidth is constrained. The coordinator keeps at most that many worker transfers active, collects a result for every target, and reports failures after the other transfers finish. Each worker still serves one staging upload at a time. Parallel uploads do not extend the lease TTL; create a lease long enough for the slowest target, up to the existing 300-second limit.

The upload must finish before the allocation lease expires. For larger files, create the reservation with a longer TTL (up to the current 300-second maximum), for example `reserve-plan --ttl-secs 300`. If the lease is released or expires during transfer, the worker rejects publication and removes the partial file. Automatic lease renewal and resumable uploads are not implemented yet.

The worker authenticates a bounded request with HMAC-SHA256 and requires a current, unexpired lease matching the coordinator, worker process session, model digest, and assigned layer range. It streams exactly the declared number of bytes into a hidden temporary file using a 1 MiB buffer. Both ends compute SHA-256; the worker rechecks the lease immediately before publishing the artifact. A disconnected, timed-out, or mismatched transfer removes the partial file and never publishes a manifest. A worker crash or power loss can leave a hidden `.part` file; it is never catalogued as a completed model and can be removed during offline store maintenance.

Verified files are stored under `AITP_MODEL_DIR` (default `aitp-models/`) as content-addressed `<sha256>.gguf` artifacts, with a per-lease `<sha256>.<lease-id>.aitp.json` receipt. Repeating a completed transfer reuses the existing file only after rechecking its file type, size, and digest. The manifest records the target layer range and current worker process session.

When opening the coordinator's source model or rechecking an existing content-addressed worker artifact, AITP opens the file handle without following symbolic links (Unix `O_NOFOLLOW`) or Windows reparse points, then hashes through that same handle. This prevents a path from being swapped to a link between a metadata check and the read. This v0.19 hardening does not change the staging wire protocol.

**Current scope:** this increment copies the complete GGUF file to each selected worker; it does not yet build layer-only shards, load the model, reserve physical RAM, or run inference. Workers process one staging upload at a time to bound disk writers. TCP provides an ordered stream with transport-level flow control and backpressure; the small UDP manager/lease messages remain a separate control plane.

## Selective GGUF layer-shard generation v0.21

The `shard-gguf` command builds one separate, structurally valid GGUF container per worker from the exact model and allocation lease. It copies the original metadata block byte-for-byte (including tokenizer arrays and metadata the inspector does not decode), rebuilds each selected tensor descriptor with a shard-local offset, and copies only the tensors assigned to that worker.

Generate all shard files locally after creating a fresh allocation lease:

    cargo run --release -- shard-gguf --lease model-lease.json --model ./aitp-models/model.gguf --output-dir ./aitp-shards

To generate only one assigned worker artifact while still validating the complete layer assignment:

    cargo run --release -- shard-gguf --lease model-lease.json --model ./aitp-models/model.gguf --output-dir ./aitp-shards --node-id WORKER_UUID

The output directory receives one `aitp-shard-<lease>-<node>.gguf` file and matching JSON sidecar per selected worker. The filename uses the full lease and worker UUIDs. The manifest binds the shard to the original model filename, SHA-256 and byte count, allocation lease, coordinator identity, worker process session, assigned layer interval, exact tensor names/types/shapes, source byte offsets, shard-relative offsets, shard byte count and shard SHA-256.

Generation is offline and does not contact workers. It requires an unexpired lease and validates that layer ranges cover every model layer exactly once, tensor storage sizes are known, each reservation equals the exact bytes assigned to that worker, and non-layer tensors are assigned exactly once. It hashes the source through one no-follow file handle before and after copying. Shards are streamed with a 1 MiB buffer, re-parsed with the GGUF reader before publication, and published without overwriting conflicting files. Existing matching files/manifests are safe to reuse on a retry.

**Important runtime limitation:** a shard preserves the full source metadata, but contains only a subset of the model tensors. It is not a complete standalone model and stock llama.cpp should not be expected to load it as an ordinary GGUF model. This milestone creates a transport artifact for a future AITP runtime adapter; it does not stage shards over the network, load weights, reserve physical memory, or execute inference. A partial set of fully verified artifacts may remain on disk if publication fails after an earlier shard was committed; rerunning with the same lease is idempotent for matching outputs.

## GGUF shard verification v0.22

Before transferring a generated partial GGUF artifact, verify it against the saved allocation lease:

    cargo run --release -- verify-shard --lease model-lease.json --manifest ./aitp-shards/aitp-shard-LEASE_UUID-WORKER_UUID.json

The command rejects expired leases and verifies that the manifest names an assigned worker with the recorded process session and exact layer range. It also revalidates the lease's complete, non-overlapping layer partition; checks that every shard tensor belongs to the assigned range (and that non-layer tensors agree with the manifest flag); and requires the tensor-byte sum to equal the worker's logical reservation.

The verifier opens the shard without following symbolic links or Windows reparse points, checks its byte length and SHA-256, reparses the GGUF header/metadata/tensor table, and compares each tensor's name, GGML type, dimensions, shard-relative offset, and storage length with the manifest. Hashing is repeated through the same opened file handle after parsing to detect content changes during verification.

Run the command once for each generated shard. It is a local preflight check only: it does not contact the worker, renew the lease, transfer the artifact, or load tensors into an inference runtime. A successful result means the local GGUF container and sidecar agree with the saved lease; it does not prove that the worker has received or can execute the shard.

## Security

The manager's UDP registration and heartbeat messages, allocation-lease prepare/release/status requests and replies, tensor offers, authenticated tensor payload datagrams, and TCP model-stage requests/receipts use HMAC-SHA256 with the shared environment-provided key; this provides integrity/authentication but not confidentiality. Discovery announcements and the legacy generic send/receive path remain unauthenticated metadata/compatibility paths. The HTTP dashboard is read-only but has no authentication or TLS; keep its default localhost bind unless using a trusted isolated LAN. The receiver enforces a 1 GiB per-tensor ceiling and writes to bounded temporary files. Do not expose these services to the public internet.

## License

MIT


## Authenticated partial-GGUF shard staging v0.24

After generating and locally verifying worker-specific partial GGUF files, transfer only each worker's assigned shard:

    cargo run --release -- stage-shards \
      --lease model-lease.json \
      --shard-dir ./aitp-shards

To retry or stage one worker only:

    cargo run --release -- stage-shards \
      --lease model-lease.json \
      --shard-dir ./aitp-shards \
      --node-id WORKER_UUID

Managed workers run a separate shard-staging TCP listener on \`0.0.0.0:9005\` by default. Override it with \`node --shard-stage-bind\` and pass the matching \`stage-shards --stage-port\` value. The worker stores received partial GGUF files under \`AITP_SHARD_DIR\` (default \`aitp-models/shards\`). Allow this TCP port only on the trusted cluster LAN.

The coordinator re-verifies each local shard against the saved allocation lease before sending it. Each request carries the complete lease and shard manifest under an HMAC-SHA256 signature, bound to a fresh request UUID, the coordinator identity, target worker process session, shard digest, and exact byte length. The worker checks the authenticated request against its own active reservation, receives the exact declared byte count with a bounded 1 MiB buffer, checks SHA-256, writes the manifest, reparses the GGUF shard through the existing verifier, rechecks the live reservation, and publishes the artifact and sidecar without overwriting existing files. A repeated completed transfer is accepted only when the existing artifact and manifest verify against the same lease.

The coordinator accepts `--parallelism 1..=8` (default 2), for example:

    cargo run --release -- stage-shards \
      --lease model-lease.json \
      --shard-dir ./aitp-shards \
      --parallelism 4

Before opening any worker connection, the coordinator verifies every selected local shard against the saved lease. If local preflight fails for any target, no uploads are started. The aggregate serialized shard manifests in one batch are capped at 64 MiB (in addition to the 256-target maximum). Otherwise, uploads are fanned out across distinct workers with a bounded number of concurrent TCP streams; each worker still processes one shard upload at a time. The command reports each worker's result in lease order and continues the other transfers when one worker is unreachable or rejects its request.

The new TCP service is independent of the v9 UDP control plane, the fixed 32-byte UDP tensor data-plane header, and the full-model TCP staging service on port 9004. The worker listener handles one shard upload at a time. There is no resumable transfer or automatic lease renewal yet; all selected shards must finish before the logical lease expires (maximum current TTL: 300 seconds). HMAC provides authentication and integrity, not confidentiality; shard bytes and model metadata are not encrypted. This feature transfers partial GGUF artifacts only; it does not load them into llama.cpp or execute inference.

## Activation protocol hardening (v0.26)

The activation envelope includes a sender process-session ID and monotonically increasing sequence. Receivers should use the public `activation::ActivationReplayGuard` after verifying the HMAC, intended receiver node/session, and streamed payload SHA-256. The guard tracks at most 4,096 sender sessions and rejects new sessions at capacity; it never evicts old sequence state to make room. Keep one guard for the lifetime of the authenticated worker process and discard it when that process session ends. It is in-memory protection, not durable replay protection across restarts. Activation payload transport and transformer execution are not implemented by this milestone.


## Authenticated activation TCP listener v0.27.5

The library now exposes `activation_service::serve_activation_listener`, a Tokio TCP listener that accepts the authenticated activation envelope, streams and verifies the exact payload length and SHA-256, applies the receiver replay guard, and publishes the verified artifact under a generated filename. It reuses the safe staging/publication path described above. The listener intentionally processes one connection at a time, so active transfer memory and disk pressure are bounded; per-connection metadata and payload deadlines are enforced. The destination directory must be trusted and writable only by the AITP process. This is currently a library API, not a CLI command or transformer runtime. A caller must bind the TCP listener, provide the worker's current node/session identity and shared authentication key, and retain the service future for the worker lifetime.


## Sending an authenticated worker activation (v0.27.7)

A worker started with the same cluster secret runs its activation TCP listener on port 9006 by default. The sender requires a JSON file containing one valid `TensorDescriptor` (the same descriptor schema used by the existing tensor commands) and a raw tensor payload file whose byte length matches `descriptor.byte_len`.

Set `AITP_CLUSTER_KEY` on the sender to the same secret configured on the receiver, then run:

    cargo run --release -- send-activation \\
      --target 192.168.1.22:9006 \\
      --input hidden-states.bin \\
      --descriptor hidden-states.json \\
      --sender-node WORKER_A_UUID \\
      --sender-session WORKER_A_PROCESS_SESSION \\
      --receiver-node WORKER_B_UUID \\
      --receiver-session WORKER_B_CURRENT_PROCESS_SESSION \\
      --layer-index 12 \\
      --sequence 1

Use the current receiver process-session ID from the manager's live node inventory; a worker restart changes it and invalidates stale destinations. The sender hashes the file before transfer and again while streaming. The receiver authenticates the envelope before staging, then verifies exact length and SHA-256 before publishing. The command has a 10-minute overall deadline and uses a 64 KiB copy buffer. The receiver stores accepted artifacts under `AITP_ACTIVATION_DIR` (default `aitp-activations/`).

This is a transport smoke-test path, not an inference scheduler: it does not establish that a sender owns an allocation lease, does not bind the activation to a verified shard manifest, and does not load or execute the tensor. Only use trusted cluster workers and the shared secret. The TCP activation service remains separate from UDP discovery/control and the fixed 32-byte UDP tensor data plane.


### Allocation-bound activation transfers

The `send-activation` command requires the receiver's current allocation lease, its coordinator node ID, and the SHA-256 digest of the complete model. These values are included in the HMAC-signed activation envelope. A managed worker checks the envelope against the same live `NodeAllocationBook` used by GGUF staging before it creates a staging file or reads tensor bytes. Transfers for released/expired leases, stale worker sessions, a different model digest, or layers outside the assigned half-open range are rejected.

Example additional arguments:

```bash
--allocation-lease 00000000-0000-4000-8000-000000000001 \
--coordinator-node 00000000-0000-4000-8000-000000000002 \
--model-sha256 <64-character-lowercase-model-sha256>
```
