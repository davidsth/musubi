pub mod activation;
pub mod activation_receiver;
pub mod activation_service;
pub mod activation_stream;
mod allocation;
mod auth;
mod control;
mod dashboard;
mod gguf;
mod hardware;
mod model_stage;
mod planner;
mod protocol;
mod runtime;
mod shard;
mod shard_stage;
mod storage;
mod tensor;
mod tensor_transfer;
mod worker;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use control::{
    AllocationPrepare, AllocationRelease, AllocationReleaseReply, AllocationReply,
    AllocationStatusReply, AllocationStatusRequest, ControlMessage, NodeAnnouncement,
    TensorOfferMessage, TensorOfferReply, CONTROL_VERSION, MAX_CONTROL_DATAGRAM,
};
use protocol::*;
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    io::Write,
    net::SocketAddr,
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};
use sysinfo::System;
use tensor::TensorDescriptor;
use tokio::{
    fs,
    io::{AsyncReadExt, AsyncSeekExt, AsyncWriteExt},
    net::{TcpListener, TcpStream, UdpSocket},
    sync::Mutex,
    time::timeout,
};
use worker::OfferAdmission;

const CHUNK_SIZE: usize = MAX_PAYLOAD;
const WINDOW_PACKETS: usize = 512;
const RETRY_LIMIT: usize = 20;
const ACK_WAIT: Duration = Duration::from_millis(250);
const MAX_CLUSTER_NODES: usize = 256;

#[derive(Parser)]
#[command(
    name = "aitp",
    version,
    about = "Experimental distributed-inference transport"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Listen for incoming AITP transfers and write received payloads to a file.
    Receive {
        #[arg(long, default_value = "0.0.0.0:9000")]
        bind: SocketAddr,
        #[arg(long, default_value = "received.tensor")]
        output: PathBuf,
    },
    /// Send a file as tensor chunks to an AITP receiver.
    Send {
        #[arg(long)]
        target: SocketAddr,
        #[arg(long)]
        input: PathBuf,
        #[arg(long, default_value_t = 1)]
        tensor_id: u32,
    },
    /// Submit authenticated tensor metadata to a worker. No tensor bytes are sent.
    Offer {
        #[arg(long)]
        target: SocketAddr,
        #[arg(long)]
        descriptor: PathBuf,
    },
    /// Offer a tensor and transfer its bytes to an authenticated AITP node.
    SendTensor {
        /// Worker control-plane address (normally UDP port 9001).
        #[arg(long)]
        target: SocketAddr,
        /// Worker tensor data-plane address (defaults to the same IP on UDP port 9000).
        #[arg(long)]
        data_target: Option<SocketAddr>,
        #[arg(long)]
        descriptor: PathBuf,
        #[arg(long)]
        input: PathBuf,
    },
    /// Stream one supported tensor directly from a GGUF model file to a worker.
    SendGgufTensor {
        /// Worker control-plane address (normally UDP port 9001).
        #[arg(long)]
        target: SocketAddr,
        /// Worker tensor data-plane address (defaults to the same IP on UDP port 9000).
        #[arg(long)]
        data_target: Option<SocketAddr>,
        /// Source GGUF model file.
        #[arg(long)]
        model: PathBuf,
        /// Exact tensor name from the GGUF tensor table.
        #[arg(long)]
        tensor_name: String,
        /// AITP tensor ID for this transfer.
        #[arg(long, default_value_t = 1)]
        tensor_id: u32,
    },
    /// Send an authenticated intermediate tensor activation to a worker over TCP.
    SendActivation {
        #[arg(long)]
        target: SocketAddr,
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        descriptor: PathBuf,
        #[arg(long)]
        sender_node: String,
        #[arg(long)]
        sender_session: String,
        #[arg(long)]
        receiver_node: String,
        #[arg(long)]
        receiver_session: String,
        #[arg(long)]
        layer_index: u32,
        /// Active allocation lease ID authorizing the receiver layer.
        #[arg(long)]
        allocation_lease: String,
        /// Coordinator node ID that issued the allocation lease.
        #[arg(long)]
        coordinator_node: String,
        /// SHA-256 digest of the complete model being executed.
        #[arg(long)]
        model_sha256: String,
        #[arg(long)]
        sequence: u64,
    },
    /// Run a LAN node agent with a persistent identity.
    Node {
        #[arg(long, default_value = "0.0.0.0:9001")]
        bind: SocketAddr,
        #[arg(long, default_value_t = 9000)]
        data_port: u16,
        #[arg(long)]
        name: Option<String>,
        /// Optional authenticated manager endpoint; requires AITP_CLUSTER_KEY.
        #[arg(long)]
        manager: Option<SocketAddr>,
        #[arg(long, default_value_t = 1000)]
        heartbeat_ms: u64,
        /// Dedicated TCP listener for lease-bound GGUF artifact staging.
        #[arg(long, default_value = "0.0.0.0:9004")]
        stage_bind: SocketAddr,
        /// Dedicated TCP listener for authenticated partial-GGUF shard staging.
        #[arg(long, default_value = "0.0.0.0:9005")]
        shard_stage_bind: SocketAddr,
        /// Authenticated inter-worker activation TCP listener (enabled when AITP_CLUSTER_KEY is set).
        #[arg(long, default_value = "0.0.0.0:9006")]
        activation_bind: SocketAddr,
    },
    /// Discover AITP nodes using IPv4 UDP broadcast.
    Discover {
        #[arg(long, default_value = "255.255.255.255:9001")]
        target: SocketAddr,
        #[arg(long, default_value_t = 1500)]
        wait_ms: u64,
    },
    /// List catalogued tensor artifacts in the local AITP tensor store.
    Catalog {
        #[arg(long)]
        directory: Option<PathBuf>,
        /// Recompute SHA-256 for each displayed payload (slower for large tensors).
        #[arg(long, default_value_t = false)]
        verify_hashes: bool,
    },
    /// Prepare one committed tensor for a runtime adapter after same-handle SHA-256 verification.
    PrepareTensor {
        /// Path to the tensor's JSON sidecar manifest.
        #[arg(long)]
        manifest: PathBuf,
        /// Directory containing the payload (defaults to the manifest's parent directory).
        #[arg(long)]
        directory: Option<PathBuf>,
    },
    /// Inspect GGUF model metadata and tensor descriptors without loading model weights.
    InspectGguf {
        #[arg(long)]
        input: PathBuf,
        /// Number of tensor descriptors to print (maximum 128).
        #[arg(long, default_value_t = 20)]
        tensor_limit: usize,
    },
    /// List GGUF models in AITP_MODEL_DIR (default: ./aitp-models).
    GgufCatalog {
        #[arg(long)]
        directory: Option<PathBuf>,
    },
    /// Create a read-only memory-aware layer-placement preview from a GGUF model and cluster snapshot.
    PlanGguf {
        /// Source GGUF model file.
        #[arg(long)]
        model: PathBuf,
        /// JSON exported from the manager's /api/cluster endpoint (or a bare node array).
        #[arg(long)]
        nodes: PathBuf,
        /// Percentage of each node's currently available RAM to keep unused.
        #[arg(long, default_value_t = 20)]
        reserve_percent: u8,
        /// Optional new JSON output file; existing files are never overwritten.
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Acquire short-lived logical RAM leases for every node in a GGUF placement plan.
    ReservePlan {
        /// JSON output from plan-gguf.
        #[arg(long)]
        plan: PathBuf,
        /// Exact GGUF model file used to produce the placement.
        #[arg(long)]
        model: PathBuf,
        /// New path for the lease record; an existing file is never overwritten.
        #[arg(long)]
        output: PathBuf,
        /// Lease time-to-live in seconds (1–300).
        #[arg(long, default_value_t = allocation::DEFAULT_LEASE_TTL_SECS)]
        ttl_secs: u64,
    },
    /// Release all node reservations recorded in a lease file.
    ReleaseLease {
        #[arg(long)]
        lease: PathBuf,
    },
    /// Query each worker for the live state of a recorded allocation lease.
    LeaseStatus {
        #[arg(long)]
        lease: PathBuf,
    },
    /// Stage the complete GGUF artifact on workers with an active matching allocation lease.
    StageModel {
        /// Saved lease record produced by reserve-plan.
        #[arg(long)]
        lease: PathBuf,
        /// Exact GGUF file used to create the reservation.
        #[arg(long)]
        model: PathBuf,
        /// Optional target node UUID; omit to stage to every worker in the lease.
        #[arg(long)]
        node_id: Option<String>,
        /// TCP port used by worker staging listeners.
        #[arg(long, default_value_t = model_stage::DEFAULT_STAGE_PORT)]
        stage_port: u16,
        /// Maximum simultaneous worker uploads (1–8, default 2).
        #[arg(long, default_value_t = model_stage::DEFAULT_STAGE_PARALLELISM)]
        parallelism: usize,
    },
    /// Generate valid GGUF containers containing each worker's assigned layer tensors.
    /// These are partial artifacts and are not standalone models for stock llama.cpp.
    ShardGguf {
        /// Saved allocation lease produced by reserve-plan.
        #[arg(long)]
        lease: PathBuf,
        /// Exact source GGUF model named by the lease.
        #[arg(long)]
        model: PathBuf,
        /// Directory for generated shard files and JSON manifests.
        #[arg(long, default_value = "aitp-shards")]
        output_dir: PathBuf,
        /// Optional worker UUID; the complete lease is validated before filtering.
        #[arg(long)]
        node_id: Option<String>,
    },
    /// Verify a generated GGUF shard, its tensor table, and its allocation-lease binding.
    VerifyShard {
        /// Saved allocation lease used to generate the shard.
        #[arg(long)]
        lease: PathBuf,
        /// JSON sidecar manifest emitted by shard-gguf.
        #[arg(long)]
        manifest: PathBuf,
    },
    /// Transfer only each assigned, locally verified GGUF layer shard to its worker.
    StageShards {
        /// Saved allocation lease produced by reserve-plan.
        #[arg(long)]
        lease: PathBuf,
        /// Directory containing shard files and manifests produced by shard-gguf.
        #[arg(long, default_value = "aitp-shards")]
        shard_dir: PathBuf,
        /// Optional target worker UUID; omit to stage every assigned shard.
        #[arg(long)]
        node_id: Option<String>,
        /// Worker shard-stage TCP port.
        #[arg(long, default_value_t = shard_stage::DEFAULT_SHARD_STAGE_PORT)]
        stage_port: u16,
        /// Maximum simultaneous worker shard uploads (1–8, default 2).
        #[arg(long, default_value_t = shard_stage::DEFAULT_SHARD_STAGE_PARALLELISM)]
        parallelism: usize,
    },
    /// Run a cluster manager that authenticates node registrations and heartbeats.
    Manager {
        #[arg(long, default_value = "0.0.0.0:9002")]
        bind: SocketAddr,
        #[arg(long, default_value_t = 5000)]
        timeout_ms: u64,
        /// HTTP dashboard bind address. Defaults to localhost for safety.
        #[arg(long, default_value = "127.0.0.1:9003")]
        dashboard_bind: SocketAddr,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Receive { bind, output } => receive(bind, output).await,
        Command::Send {
            target,
            input,
            tensor_id,
        } => send(target, input, tensor_id).await,
        Command::Offer { target, descriptor } => offer_tensor(target, descriptor).await,
        Command::SendTensor {
            target,
            data_target,
            descriptor,
            input,
        } => send_tensor(target, data_target, descriptor, input).await,
        Command::SendGgufTensor {
            target,
            data_target,
            model,
            tensor_name,
            tensor_id,
        } => send_gguf_tensor(target, data_target, model, tensor_name, tensor_id).await,
        Command::SendActivation {
            target,
            input,
            descriptor,
            sender_node,
            sender_session,
            receiver_node,
            receiver_session,
            layer_index,
            sequence,
            allocation_lease,
            coordinator_node,
            model_sha256,
        } => {
            send_activation(
                target,
                input,
                descriptor,
                sender_node,
                sender_session,
                receiver_node,
                receiver_session,
                layer_index,
                sequence,
                allocation_lease,
                coordinator_node,
                model_sha256,
            )
            .await
        }
        Command::Node {
            bind,
            data_port,
            name,
            manager,
            heartbeat_ms,
            stage_bind,
            shard_stage_bind,
            activation_bind,
        } => {
            run_node(
                bind,
                data_port,
                name,
                manager,
                heartbeat_ms,
                stage_bind,
                shard_stage_bind,
                activation_bind,
            )
            .await
        }
        Command::Discover { target, wait_ms } => {
            discover(target, Duration::from_millis(wait_ms)).await
        }
        Command::Catalog {
            directory,
            verify_hashes,
        } => catalog_tensors(directory, verify_hashes).await,
        Command::PrepareTensor {
            manifest,
            directory,
        } => prepare_tensor(manifest, directory).await,
        Command::InspectGguf {
            input,
            tensor_limit,
        } => inspect_gguf(input, tensor_limit),
        Command::GgufCatalog { directory } => catalog_gguf(directory),
        Command::PlanGguf {
            model,
            nodes,
            reserve_percent,
            output,
        } => plan_gguf(model, nodes, reserve_percent, output),
        Command::ReservePlan {
            plan,
            model,
            output,
            ttl_secs,
        } => reserve_plan(plan, model, output, ttl_secs).await,
        Command::ReleaseLease { lease } => release_lease(lease).await,
        Command::LeaseStatus { lease } => lease_status(lease).await,
        Command::StageModel {
            lease,
            model,
            node_id,
            stage_port,
            parallelism,
        } => stage_model(lease, model, node_id, stage_port, parallelism).await,
        Command::ShardGguf {
            lease,
            model,
            output_dir,
            node_id,
        } => shard_gguf(lease, model, output_dir, node_id).await,
        Command::VerifyShard { lease, manifest } => verify_shard(lease, manifest).await,
        Command::StageShards {
            lease,
            shard_dir,
            node_id,
            stage_port,
            parallelism,
        } => stage_shards(lease, shard_dir, node_id, stage_port, parallelism).await,
        Command::Manager {
            bind,
            timeout_ms,
            dashboard_bind,
        } => {
            run_manager(
                bind,
                Duration::from_millis(timeout_ms.max(500)),
                dashboard_bind,
            )
            .await
        }
    }
}

fn make_header(kind: u8, message_id: u32, tensor_id: u32, sequence: u32, payload: &[u8]) -> Header {
    Header {
        kind,
        flags: 0,
        message_id,
        tensor_id,
        sequence,
        payload_len: payload.len() as u16,
        checksum: checksum(payload),
        worker_id: 0,
    }
}

async fn catalog_tensors(directory: Option<PathBuf>, verify_hashes: bool) -> Result<()> {
    let directory = directory.unwrap_or_else(storage::configured_store_dir);
    let snapshot = storage::scan_store(&directory).await?;
    println!(
        "AITP tensor store: {} valid tensor(s), {:.2} GiB in {}",
        snapshot.count,
        snapshot.total_bytes as f64 / 1024.0_f64.powi(3),
        directory.display()
    );
    let mut failed_hashes = 0usize;
    for manifest in &snapshot.recent {
        let integrity = if verify_hashes {
            if storage::verify_payload(&directory, manifest).await? {
                "SHA-256 OK"
            } else {
                failed_hashes += 1;
                "SHA-256 MISMATCH"
            }
        } else {
            "not rehashed"
        };
        println!(
            "- {} | {:?} | {:?} | shape {:?} | {} bytes | {} | sha256 {}… | {}",
            manifest.descriptor.name,
            manifest.descriptor.dtype,
            manifest.descriptor.encoding,
            manifest.descriptor.shape,
            manifest.byte_len,
            manifest.payload_file,
            &manifest.sha256[..16],
            integrity
        );
    }
    if snapshot.count > snapshot.recent.len() {
        println!(
            "Showing the {} most recent manifests of {} valid tensor(s).",
            snapshot.recent.len(),
            snapshot.count
        );
    }
    if failed_hashes > 0 {
        bail!("{failed_hashes} tensor payload(s) failed SHA-256 verification");
    }
    if verify_hashes {
        println!(
            "Verified SHA-256 for {} displayed tensor(s).",
            snapshot.recent.len()
        );
    }
    Ok(())
}

async fn prepare_tensor(manifest_path: PathBuf, directory: Option<PathBuf>) -> Result<()> {
    let metadata = fs::symlink_metadata(&manifest_path)
        .await
        .with_context(|| format!("inspecting manifest {}", manifest_path.display()))?;
    if !metadata.file_type().is_file()
        || metadata.len() == 0
        || metadata.len() > storage::MAX_MANIFEST_BYTES
    {
        bail!(
            "manifest must be a non-empty regular file no larger than {} bytes",
            storage::MAX_MANIFEST_BYTES
        );
    }

    let encoded = fs::read(&manifest_path)
        .await
        .with_context(|| format!("reading manifest {}", manifest_path.display()))?;
    let manifest: storage::TensorManifest =
        serde_json::from_slice(&encoded).context("parsing tensor manifest JSON")?;

    let directory = directory.unwrap_or_else(|| {
        manifest_path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."))
    });
    let prepared = runtime::open_verified_tensor(&directory, &manifest).await?;
    println!(
        "Verified tensor '{}' (ID {})",
        prepared.descriptor().name,
        prepared.descriptor().tensor_id
    );
    println!(
        "Shape: {:?} | dtype: {:?} | encoding: {:?}",
        prepared.descriptor().shape,
        prepared.descriptor().dtype,
        prepared.descriptor().encoding
    );
    println!(
        "Payload: {} ({} bytes)",
        prepared.manifest().payload_file,
        prepared.byte_len()
    );
    println!("SHA-256: {}", prepared.manifest().sha256);
    println!("A read-only streaming handle is open at byte 0. No bytes were copied into a second buffer or passed to a model runtime.");
    drop(prepared);
    Ok(())
}

fn plan_gguf(
    model_path: PathBuf,
    nodes_path: PathBuf,
    reserve_percent: u8,
    output: Option<PathBuf>,
) -> Result<()> {
    let model = gguf::inspect_file(&model_path)
        .with_context(|| format!("inspecting GGUF model {}", model_path.display()))?;
    let nodes = planner::load_nodes(&nodes_path)?;
    let plan = planner::create_plan(&model, &nodes, reserve_percent)?;
    let encoded = serde_json::to_string_pretty(&plan)?;

    if let Some(output_path) = output {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&output_path)
            .with_context(|| {
                format!(
                    "creating placement plan {} without overwriting an existing file",
                    output_path.display()
                )
            })?;
        file.write_all(encoded.as_bytes())
            .with_context(|| format!("writing placement plan {}", output_path.display()))?;
        file.write_all(b"\n")?;
        println!("Wrote advisory placement plan to {}", output_path.display());
        println!(
            "Assigned {} transformer layers across {} node(s); maximum planned weight utilization {:.2}%.",
            plan.layer_count, plan.used_nodes, plan.target_max_utilization_percent
        );
    } else {
        println!("{encoded}");
    }
    Ok(())
}

async fn exchange_allocation_message(
    target: SocketAddr,
    message: &ControlMessage,
) -> Result<ControlMessage> {
    let encoded = serde_json::to_vec(message)?;
    if encoded.is_empty() || encoded.len() > MAX_CONTROL_DATAGRAM {
        bail!("allocation control message exceeds the control-plane datagram limit");
    }

    let bind = if target.is_ipv4() {
        "0.0.0.0:0"
    } else {
        "[::]:0"
    };
    let socket = UdpSocket::bind(bind).await?;
    let mut buffer = [0u8; MAX_CONTROL_DATAGRAM];

    // These bounded retries are for small control messages only. They are not
    // a data-plane transport or a congestion-control mechanism.
    for _ in 0..3 {
        socket.send_to(&encoded, target).await?;
        let deadline = tokio::time::Instant::now() + Duration::from_secs(1);
        while tokio::time::Instant::now() < deadline {
            let remaining = deadline - tokio::time::Instant::now();
            match timeout(remaining, socket.recv_from(&mut buffer)).await {
                Ok(Ok((length, peer))) if peer == target && length > 0 => {
                    if let Ok(response) =
                        serde_json::from_slice::<ControlMessage>(&buffer[..length])
                    {
                        return Ok(response);
                    }
                }
                Ok(Ok(_)) => continue,
                Ok(Err(error)) => return Err(error.into()),
                Err(_) => break,
            }
        }
    }
    bail!("timed out waiting for an authenticated allocation response from {target}")
}

async fn send_allocation_prepare(
    target: SocketAddr,
    mut request: AllocationPrepare,
    key: &[u8],
) -> Result<AllocationReply> {
    auth::sign_allocation_prepare(&mut request, key)?;
    let response = exchange_allocation_message(
        target,
        &ControlMessage::AllocationPrepare {
            request: request.clone(),
        },
    )
    .await?;
    let ControlMessage::AllocationReply { reply } = response else {
        bail!("node {target} returned an unexpected allocation response");
    };
    if !auth::verify_allocation_reply(&reply, key)? {
        bail!("node {target} returned an invalid allocation response signature");
    }
    if reply.coordinator_node_id != request.coordinator_node_id
        || reply.node_id != request.target_node_id
        || reply.session_id != request.target_session_id
        || reply.lease_id != request.lease_id
        || reply.reserved_bytes != request.reserved_bytes
        || reply.expires_at_unix != request.expires_at_unix
    {
        bail!("node {target} returned an allocation response for a different request");
    }
    Ok(reply)
}

async fn send_allocation_release(
    target: SocketAddr,
    mut request: AllocationRelease,
    key: &[u8],
) -> Result<()> {
    auth::sign_allocation_release(&mut request, key)?;
    let response = exchange_allocation_message(
        target,
        &ControlMessage::AllocationRelease {
            request: request.clone(),
        },
    )
    .await?;
    let ControlMessage::AllocationReleaseReply { reply } = response else {
        bail!("node {target} returned an unexpected release response");
    };
    if !auth::verify_allocation_release_reply(&reply, key)? {
        bail!("node {target} returned an invalid release response signature");
    }
    if reply.coordinator_node_id != request.coordinator_node_id
        || reply.node_id != request.target_node_id
        || reply.session_id != request.target_session_id
        || reply.lease_id != request.lease_id
        || !reply.released
    {
        bail!(
            "node {target} did not confirm release of lease {}",
            request.lease_id
        );
    }
    Ok(())
}

async fn send_allocation_status(
    target: SocketAddr,
    mut request: AllocationStatusRequest,
    key: &[u8],
) -> Result<AllocationStatusReply> {
    auth::sign_allocation_status(&mut request, key)?;
    let response = exchange_allocation_message(
        target,
        &ControlMessage::AllocationStatus {
            request: request.clone(),
        },
    )
    .await?;
    let ControlMessage::AllocationStatusReply { reply } = response else {
        bail!("node {target} returned an unexpected allocation status response");
    };
    if !auth::verify_allocation_status_reply(&reply, key)? {
        bail!("node {target} returned an invalid allocation status signature");
    }
    if reply.coordinator_node_id != request.coordinator_node_id
        || reply.node_id != request.target_node_id
        || reply.lease_id != request.lease_id
        || reply.request_id != request.request_id
    {
        bail!("node {target} returned allocation status for a different request");
    }
    if reply.active && reply.session_id != request.target_session_id {
        bail!("node {target} reported a lease active for a different process session");
    }
    Ok(reply)
}

fn write_lease_record(
    path: &std::path::Path,
    record: &allocation::AllocationLeaseRecord,
) -> Result<()> {
    allocation::validate_lease_record(record)?;
    let encoded = serde_json::to_vec_pretty(record)?;
    if encoded.len() as u64 > allocation::MAX_LEASE_FILE_BYTES {
        bail!("allocation lease record exceeds the configured file-size limit");
    }

    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .with_context(|| {
            format!(
                "creating allocation lease {} without overwriting an existing file",
                path.display()
            )
        })?;
    if let Err(error) = file
        .write_all(&encoded)
        .and_then(|_| file.write_all(b"\n"))
        .and_then(|_| file.sync_all())
    {
        drop(file);
        let _ = std::fs::remove_file(path);
        return Err(error).with_context(|| format!("writing allocation lease {}", path.display()));
    }
    Ok(())
}

async fn release_targets(
    targets: &[allocation::AllocationLeaseTarget],
    coordinator_node_id: &str,
    lease_id: &str,
    key: &[u8],
) -> Vec<String> {
    let mut failures = Vec::new();
    for target in targets {
        let address = match target.address.parse::<SocketAddr>() {
            Ok(address) => address,
            Err(error) => {
                failures.push(format!("{}: invalid address: {error}", target.node_id));
                continue;
            }
        };
        let request = AllocationRelease {
            version: CONTROL_VERSION,
            coordinator_node_id: coordinator_node_id.to_owned(),
            target_node_id: target.node_id.clone(),
            target_session_id: target.node_session_id.clone(),
            lease_id: lease_id.to_owned(),
            auth_tag: Vec::new(),
        };
        if let Err(error) = send_allocation_release(address, request, key).await {
            failures.push(format!("{} at {}: {error:#}", target.node_id, address));
        }
    }
    failures
}

async fn reserve_plan(
    plan_path: PathBuf,
    model_path: PathBuf,
    output_path: PathBuf,
    ttl_secs: u64,
) -> Result<()> {
    if ttl_secs == 0 || ttl_secs > allocation::MAX_LEASE_TTL_SECS {
        bail!(
            "--ttl-secs must be between 1 and {} seconds",
            allocation::MAX_LEASE_TTL_SECS
        );
    }
    let key = auth::cluster_key_from_env()?
        .context("set AITP_CLUSTER_KEY to the same 32+ byte cluster secret used by the workers")?;
    let plan = allocation::load_placement_plan(&plan_path)?;
    let targets = allocation::targets_from_plan(&plan)?;

    // Reinspect the model before reserving anything so a stale or mismatched
    // placement file cannot reserve RAM for a different GGUF artifact.
    let inspected = gguf::inspect_file(&model_path)
        .with_context(|| format!("inspecting GGUF model {}", model_path.display()))?;
    if inspected.filename != plan.model_filename
        || inspected.file_bytes != plan.file_bytes
        || inspected.layer_count != Some(plan.layer_count)
        || inspected.tensor_count != plan.tensor_count
        || inspected.known_tensor_bytes != plan.model_tensor_bytes
        || inspected.unsupported_tensor_count != 0
        || inspected.architecture != plan.architecture
    {
        bail!("GGUF model metadata no longer matches the supplied placement plan");
    }
    let model_sha256 =
        allocation::sha256_model(&model_path, plan.file_bytes, &plan.model_filename)?;

    let created_at_unix = allocation::unix_now()?;
    let expires_at_unix = created_at_unix
        .checked_add(ttl_secs)
        .context("allocation lease expiry timestamp overflow")?;
    let coordinator_node_id = persistent_node_id()?;
    let lease_id = uuid::Uuid::new_v4().to_string();
    let record = allocation::AllocationLeaseRecord {
        schema_version: 1,
        lease_id: lease_id.clone(),
        coordinator_node_id: coordinator_node_id.clone(),
        model_filename: plan.model_filename.clone(),
        model_sha256: model_sha256.clone(),
        created_at_unix,
        expires_at_unix,
        targets: targets.clone(),
    };

    // Persist the recovery instructions before contacting workers. If a reply
    // is lost and rollback also fails, release-lease can still retry cleanup.
    write_lease_record(&output_path, &record)?;

    let mut failure = None;
    for target in &targets {
        let address: SocketAddr = target
            .address
            .parse()
            .with_context(|| format!("invalid address for node {}", target.node_id))?;
        let request = AllocationPrepare {
            version: CONTROL_VERSION,
            coordinator_node_id: coordinator_node_id.clone(),
            target_node_id: target.node_id.clone(),
            target_session_id: target.node_session_id.clone(),
            lease_id: lease_id.clone(),
            model_sha256: model_sha256.clone(),
            first_layer: target.first_layer,
            end_layer_exclusive: target.end_layer_exclusive,
            reserved_bytes: target.reserved_bytes,
            expires_at_unix,
            auth_tag: Vec::new(),
        };

        match send_allocation_prepare(address, request, &key).await {
            Ok(reply) if reply.accepted => {
                println!(
                    "Reserved {:.2} GiB on node {} for layers {:?}..{:?}.",
                    target.reserved_bytes as f64 / 1024.0_f64.powi(3),
                    target.node_id,
                    target.first_layer,
                    target.end_layer_exclusive
                );
            }
            Ok(reply) => {
                failure = Some(format!(
                    "node {} rejected the reservation: {}",
                    target.node_id,
                    reply.reason.as_deref().unwrap_or("no reason supplied")
                ));
                break;
            }
            Err(error) => {
                failure = Some(format!("node {} at {}: {error:#}", target.node_id, address));
                break;
            }
        }
    }

    if let Some(reason) = failure {
        let cleanup_failures =
            release_targets(&targets, &coordinator_node_id, &lease_id, &key).await;
        if cleanup_failures.is_empty() {
            std::fs::remove_file(&output_path).with_context(|| {
                format!(
                    "removing aborted allocation lease {} after successful rollback",
                    output_path.display()
                )
            })?;
            bail!("allocation aborted: {reason}; all worker reservations were rolled back");
        }
        bail!(
            "allocation aborted: {reason}; rollback was incomplete: {}. The recovery lease was kept at {}; retry with aitp release-lease --lease {}",
            cleanup_failures.join("; "),
            output_path.display(),
            output_path.display()
        );
    }

    println!(
        "Allocation lease {} active for {} worker(s), {} seconds.",
        lease_id,
        targets.len(),
        ttl_secs
    );
    println!("Lease record: {}", output_path.display());
    println!(
        "GGUF SHA-256: {}. This is a logical memory reservation only; no weights were transferred or loaded.",
        model_sha256
    );
    Ok(())
}

async fn release_lease(lease_path: PathBuf) -> Result<()> {
    let key = auth::cluster_key_from_env()?
        .context("set AITP_CLUSTER_KEY to the same 32+ byte cluster secret used by the workers")?;
    let record = allocation::load_lease_record(&lease_path)?;
    let failures = release_targets(
        &record.targets,
        &record.coordinator_node_id,
        &record.lease_id,
        &key,
    )
    .await;

    if !failures.is_empty() {
        bail!(
            "could not confirm release on every worker; the lease record was kept for retry: {}",
            failures.join("; ")
        );
    }
    std::fs::remove_file(&lease_path)
        .with_context(|| format!("removing released lease record {}", lease_path.display()))?;
    println!(
        "Released lease {} on all {} worker(s) and removed {}.",
        record.lease_id,
        record.targets.len(),
        lease_path.display()
    );
    Ok(())
}

async fn lease_status(lease_path: PathBuf) -> Result<()> {
    let key = auth::cluster_key_from_env()?
        .context("set AITP_CLUSTER_KEY to the same 32+ byte cluster secret used by the workers")?;
    let record = allocation::load_lease_record(&lease_path)?;
    let mut active = 0usize;
    let mut inactive = 0usize;
    let mut unreachable = 0usize;

    println!(
        "Lease {} | model {} | expires at Unix {}",
        record.lease_id, record.model_filename, record.expires_at_unix
    );
    for target in &record.targets {
        let address: SocketAddr = target
            .address
            .parse()
            .with_context(|| format!("invalid address for node {}", target.node_id))?;
        let request = AllocationStatusRequest {
            version: CONTROL_VERSION,
            coordinator_node_id: record.coordinator_node_id.clone(),
            target_node_id: target.node_id.clone(),
            target_session_id: target.node_session_id.clone(),
            lease_id: record.lease_id.clone(),
            request_id: uuid::Uuid::new_v4().to_string(),
            auth_tag: Vec::new(),
        };

        match send_allocation_status(address, request, &key).await {
            Ok(reply) => {
                let session_matches = reply.session_id == target.node_session_id;
                let reservation_matches = reply.reserved_bytes == target.reserved_bytes
                    && reply.expires_at_unix == record.expires_at_unix;
                let confirmed_active = reply.active && session_matches && reservation_matches;
                let state = if !session_matches {
                    "STALE SESSION"
                } else if confirmed_active {
                    "ACTIVE"
                } else if reply.active {
                    "MISMATCH"
                } else {
                    "INACTIVE"
                };
                if confirmed_active {
                    active += 1;
                } else {
                    inactive += 1;
                }
                println!(
                    "{state}: {} at {} | {:.2} GiB reserved | session {}",
                    target.node_id,
                    address,
                    reply.reserved_bytes as f64 / 1024.0_f64.powi(3),
                    reply.session_id
                );
            }
            Err(error) => {
                unreachable += 1;
                println!("UNREACHABLE: {} at {} | {error:#}", target.node_id, address);
            }
        }
    }

    println!(
        "Lease status summary: {active} active, {inactive} inactive or mismatched, {unreachable} unreachable."
    );
    Ok(())
}

async fn shard_gguf(
    lease_path: PathBuf,
    model_path: PathBuf,
    output_dir: PathBuf,
    node_filter: Option<String>,
) -> Result<()> {
    let record = allocation::load_lease_record(&lease_path)?;
    let artifacts = tokio::task::spawn_blocking(move || {
        shard::create_shards(&model_path, &record, &output_dir, node_filter.as_deref())
    })
    .await
    .context("joining GGUF shard-generation task")??;

    println!("Generated {} lease-bound GGUF shard(s):", artifacts.len());
    for artifact in artifacts {
        println!(
            "- node {} | layers {:?}..{:?} | {} tensor(s) | {:.2} MiB | {}",
            artifact.manifest.node_id,
            artifact.manifest.first_layer,
            artifact.manifest.end_layer_exclusive,
            artifact.manifest.tensor_count,
            artifact.manifest.shard_bytes as f64 / 1024.0_f64.powi(2),
            artifact.shard_path.display()
        );
        println!("  SHA-256: {}", artifact.manifest.shard_sha256);
        println!("  Manifest: {}", artifact.manifest_path.display());
    }
    println!("These are partial GGUF containers, not standalone llama.cpp models.");
    Ok(())
}

async fn verify_shard(lease_path: PathBuf, manifest_path: PathBuf) -> Result<()> {
    let record = allocation::load_lease_record(&lease_path)?;
    let artifact =
        tokio::task::spawn_blocking(move || shard::verify_shard_artifact(&manifest_path, &record))
            .await
            .context("joining GGUF shard-verification task")??;

    println!(
        "Verified GGUF shard for worker {} | layers {:?}..{:?} | {} tensor(s) | {:.2} MiB",
        artifact.manifest.node_id,
        artifact.manifest.first_layer,
        artifact.manifest.end_layer_exclusive,
        artifact.manifest.tensor_count,
        artifact.manifest.shard_bytes as f64 / 1024.0_f64.powi(2)
    );
    println!("SHA-256: {}", artifact.manifest.shard_sha256);
    println!("Artifact: {}", artifact.shard_path.display());
    println!("Lease: {}", artifact.manifest.lease_id);
    Ok(())
}

async fn stage_model(
    lease_path: PathBuf,
    model_path: PathBuf,
    node_filter: Option<String>,
    stage_port: u16,
    parallelism: usize,
) -> Result<()> {
    if stage_port == 0 {
        bail!("model-stage TCP port must be nonzero");
    }
    if !(1..=model_stage::MAX_STAGE_PARALLELISM).contains(&parallelism) {
        bail!(
            "--parallelism must be between 1 and {}",
            model_stage::MAX_STAGE_PARALLELISM
        );
    }
    let key = auth::cluster_key_from_env()?.context(
        "set AITP_CLUSTER_KEY to the same 32+ byte secret used by the manager and workers",
    )?;
    let record = allocation::load_lease_record(&lease_path)?;
    if record.expires_at_unix <= allocation::unix_now()? {
        bail!("allocation lease has expired; create a fresh plan and lease before staging");
    }
    let coordinator_node_id = persistent_node_id()?;
    if record.coordinator_node_id != coordinator_node_id {
        bail!("lease record belongs to a different coordinator node identity");
    }

    let expected_filename = record.model_filename.clone();
    let source_path = model_path.clone();
    let (model, source_sha256) = tokio::task::spawn_blocking(move || -> Result<_> {
        let summary = gguf::inspect_file(&source_path)
            .with_context(|| format!("inspecting GGUF model {}", source_path.display()))?;
        if summary.file_bytes > model_stage::MAX_MODEL_BYTES {
            bail!("GGUF model exceeds the model-stage size ceiling");
        }
        let digest =
            allocation::sha256_model(&source_path, summary.file_bytes, &expected_filename)?;
        Ok((summary, digest))
    })
    .await
    .context("joining GGUF inspection and hashing task")??;

    if source_sha256 != record.model_sha256 {
        bail!("source GGUF SHA-256 does not match the saved allocation lease");
    }

    let targets: Vec<_> = record
        .targets
        .iter()
        .filter(|target| {
            node_filter
                .as_deref()
                .map(|id| id == target.node_id.as_str())
                .unwrap_or(true)
        })
        .collect();
    if targets.is_empty() {
        match node_filter {
            Some(node_id) => bail!("node {node_id} is not assigned by this lease"),
            None => bail!("allocation lease contains no staging targets"),
        }
    }

    println!(
        "Staging complete GGUF artifact '{}' ({:.2} GiB, SHA-256 {}…) to {} worker(s).",
        record.model_filename,
        model.file_bytes as f64 / 1024.0_f64.powi(3),
        &record.model_sha256[..16],
        targets.len()
    );
    println!("Each receipt is bound to the active lease, target process session, and assigned layer range.");
    println!("Using at most {parallelism} simultaneous TCP upload(s).");

    let mut jobs = Vec::with_capacity(targets.len());
    for target in targets {
        let control_address: SocketAddr = target
            .address
            .parse()
            .with_context(|| format!("parsing address for node {}", target.node_id))?;
        let stage_address = SocketAddr::new(control_address.ip(), stage_port);
        let request = model_stage::StageRequest {
            version: model_stage::STAGE_PROTOCOL_VERSION,
            coordinator_node_id: record.coordinator_node_id.clone(),
            target_node_id: target.node_id.clone(),
            target_session_id: target.node_session_id.clone(),
            lease_id: record.lease_id.clone(),
            request_id: uuid::Uuid::new_v4().to_string(),
            model_filename: record.model_filename.clone(),
            model_sha256: record.model_sha256.clone(),
            model_bytes: model.file_bytes,
            first_layer: target.first_layer,
            end_layer_exclusive: target.end_layer_exclusive,
            auth_tag: Vec::new(),
        };
        jobs.push((stage_address, model_path.clone(), request));
    }

    let results = model_stage::send_to_workers(jobs, &key, parallelism).await?;
    let mut failures = Vec::new();
    for outcome in results {
        match outcome.result {
            Ok(reply) => println!(
                "{:?}: node {} at {} | {} | lease {}",
                reply.status,
                reply.node_id,
                outcome.address,
                reply.payload_file.as_deref().unwrap_or("no artifact"),
                reply.lease_id
            ),
            Err(error) => {
                eprintln!(
                    "FAILED: node {} at {} | {error:#}",
                    outcome.node_id, outcome.address
                );
                failures.push(format!(
                    "{} at {}: {error:#}",
                    outcome.node_id, outcome.address
                ));
            }
        }
    }
    if !failures.is_empty() {
        bail!(
            "model staging failed on {} worker(s): {}",
            failures.len(),
            failures.join("; ")
        );
    }
    Ok(())
}

async fn stage_shards(
    lease_path: PathBuf,
    shard_dir: PathBuf,
    node_filter: Option<String>,
    stage_port: u16,
    parallelism: usize,
) -> Result<()> {
    if stage_port == 0 {
        bail!("shard-stage TCP port must be nonzero");
    }
    if !(1..=shard_stage::MAX_SHARD_STAGE_PARALLELISM).contains(&parallelism) {
        bail!(
            "--parallelism must be between 1 and {}",
            shard_stage::MAX_SHARD_STAGE_PARALLELISM
        );
    }
    let key = auth::cluster_key_from_env()?.context(
        "set AITP_CLUSTER_KEY to the same 32+ byte secret used by the manager and workers",
    )?;
    let record = allocation::load_lease_record(&lease_path)?;
    if record.expires_at_unix <= allocation::unix_now()? {
        bail!("allocation lease has expired; create a fresh placement and reservation");
    }
    if record.coordinator_node_id != persistent_node_id()? {
        bail!("allocation lease belongs to a different coordinator node identity");
    }
    if let Some(node_id) = node_filter.as_deref() {
        if uuid::Uuid::parse_str(node_id).is_err() {
            bail!("--node-id must be a worker UUID");
        }
    }

    let targets: Vec<_> = record
        .targets
        .iter()
        .filter(|target| {
            node_filter
                .as_deref()
                .map(|id| id == target.node_id.as_str())
                .unwrap_or(true)
        })
        .collect();
    if targets.is_empty() {
        match node_filter {
            Some(node_id) => bail!("node {node_id} is not assigned by this lease"),
            None => bail!("allocation lease contains no shard targets"),
        }
    }

    println!(
        "Preflighting {} local GGUF shard(s) before network transfer.",
        targets.len()
    );
    let mut jobs = Vec::with_capacity(targets.len());
    let mut failures = Vec::new();
    let mut manifest_batch_bytes = 0usize;

    // Verify every local shard before contacting any worker. This avoids starting a
    // partial rollout when one assigned artifact is missing, stale, or corrupted.
    for target in targets {
        let manifest_path = shard_dir.join(shard_stage::manifest_filename(
            &record.lease_id,
            &target.node_id,
        ));
        let lease_for_verify = record.clone();
        let manifest_for_verify = manifest_path.clone();
        let artifact = match tokio::task::spawn_blocking(move || {
            shard::verify_shard_artifact(&manifest_for_verify, &lease_for_verify)
        })
        .await
        .context("joining local shard verification task")?
        {
            Ok(artifact) => artifact,
            Err(error) => {
                failures.push(format!(
                    "{}: local shard verification failed: {error:#}",
                    target.node_id
                ));
                continue;
            }
        };

        if artifact.manifest.node_id != target.node_id
            || artifact.manifest.node_session_id != target.node_session_id
        {
            failures.push(format!(
                "{}: local shard targets a different worker session",
                target.node_id
            ));
            continue;
        }
        let control_address: SocketAddr = match target.address.parse() {
            Ok(address) => address,
            Err(error) => {
                failures.push(format!(
                    "{}: invalid worker address: {error}",
                    target.node_id
                ));
                continue;
            }
        };
        manifest_batch_bytes =
            shard_stage::add_manifest_batch_bytes(manifest_batch_bytes, &artifact.manifest)
                .with_context(|| {
                    format!(
                        "checking aggregate shard metadata size for worker {}",
                        target.node_id
                    )
                })?;
        let stage_address = SocketAddr::new(control_address.ip(), stage_port);
        jobs.push((stage_address, artifact.shard_path, artifact.manifest));
    }

    if !failures.is_empty() {
        bail!(
            "GGUF shard staging preflight failed for {} worker(s); no network transfers were started: {}",
            failures.len(),
            failures.join("; ")
        );
    }
    if record.expires_at_unix <= allocation::unix_now()? {
        bail!("allocation lease expired during local shard preflight");
    }

    println!(
        "Staging {} verified GGUF shard(s) over TCP port {} with at most {} concurrent worker uploads.",
        jobs.len(),
        stage_port,
        parallelism
    );
    let outcomes = shard_stage::send_to_workers(jobs, &record, &key, parallelism).await?;
    for outcome in outcomes {
        match outcome.result {
            Ok(reply) => println!(
                "{:?}: node {} at {} | {} | {:.2} MiB | lease {}",
                reply.status,
                reply.node_id,
                outcome.address,
                reply.artifact_file.as_deref().unwrap_or("no artifact"),
                reply.shard_bytes as f64 / 1024.0_f64.powi(2),
                reply.lease_id
            ),
            Err(error) => {
                eprintln!(
                    "FAILED: node {} at {} | {error:#}",
                    outcome.node_id, outcome.address
                );
                failures.push(format!(
                    "{} at {}: {error:#}",
                    outcome.node_id, outcome.address
                ));
            }
        }
    }
    if record.expires_at_unix <= allocation::unix_now()? {
        failures.push("allocation lease expired during shard staging".into());
    }

    if !failures.is_empty() {
        bail!(
            "GGUF shard staging failed on {} target(s): {}",
            failures.len(),
            failures.join("; ")
        );
    }
    println!("All selected GGUF shards were verified and published on their assigned workers.");
    Ok(())
}

fn inspect_gguf(input: PathBuf, tensor_limit: usize) -> Result<()> {
    if tensor_limit > 128 {
        bail!("--tensor-limit may not exceed 128");
    }
    let model = gguf::inspect_file(&input)?;
    println!(
        "GGUF model: {}",
        model.model_name.as_deref().unwrap_or(&model.filename)
    );
    println!(
        "File: {} ({:.2} GiB)",
        model.filename,
        model.file_bytes as f64 / 1024.0_f64.powi(3)
    );
    println!(
        "Format: v{} little-endian | alignment {} | data offset {}",
        model.version, model.alignment, model.data_offset
    );
    println!(
        "Architecture: {}",
        model.architecture.as_deref().unwrap_or("unknown")
    );
    println!(
        "Model version: {} | size label: {}",
        model.model_version.as_deref().unwrap_or("unknown"),
        model.model_size_label.as_deref().unwrap_or("unknown")
    );
    println!(
        "Layers: {} | context: {} | embedding: {} | feed-forward: {}",
        display_optional(model.layer_count),
        display_optional(model.context_length),
        display_optional(model.embedding_length),
        display_optional(model.feed_forward_length)
    );
    println!(
        "Tensors: {} | estimated elements: {} | metadata keys: {}",
        model.tensor_count, model.estimated_tensor_elements, model.metadata_count
    );
    println!(
        "Known tensor bytes: {:.2} GiB | unsupported type layouts: {}",
        model.known_tensor_bytes as f64 / 1024.0_f64.powi(3),
        model.unsupported_tensor_count
    );
    if let Some(value) = model.parameter_count_metadata {
        println!("Metadata parameter count: {value}");
    }
    if let Some(value) = model.file_type {
        println!("GGUF file type code: {value}");
    }
    if let Some(value) = model.quantization_version {
        println!("Quantization version: {value}");
    }

    println!("Tensor type counts:");
    for (type_name, count) in &model.tensor_type_counts {
        println!("  {type_name}: {count}");
    }

    if tensor_limit > 0 {
        println!(
            "Tensor descriptors (first {}):",
            tensor_limit.min(model.tensors.len())
        );
        for tensor in model.tensors.iter().take(tensor_limit) {
            let bytes = tensor
                .byte_len
                .map(|value| format!("{value} bytes"))
                .unwrap_or_else(|| "size unsupported by this inspector".into());
            println!(
                "  {} | {:?} | {} | offset {} | {}",
                tensor.name, tensor.dimensions, tensor.type_name, tensor.file_offset, bytes
            );
        }
    }
    if tensor_limit < model.tensors.len() {
        println!(
            "Showing {tensor_limit} of {} tensor descriptors.",
            model.tensors.len()
        );
    }
    println!("No tensor payloads were read, allocated, or loaded into an inference runtime.");
    Ok(())
}

fn catalog_gguf(directory: Option<PathBuf>) -> Result<()> {
    let directory = directory.unwrap_or_else(gguf::configured_model_dir);
    let catalog = gguf::scan_model_dir(&directory)?;
    println!(
        "AITP GGUF model catalog: {} valid model(s) in {}",
        catalog.models.len(),
        directory.display()
    );
    println!(
        "Scanned {} file(s), skipped {} invalid file(s), omitted {} file(s) above the scan limit.",
        catalog.scanned_files, catalog.invalid_files, catalog.omitted_files
    );
    for model in &catalog.models {
        let identity = model.model_name.as_deref().unwrap_or(&model.filename);
        println!(
            "- {} | {} | {} | {:.2} GiB | {} tensors | layers {} | context {}",
            identity,
            model.architecture.as_deref().unwrap_or("unknown"),
            model.model_size_label.as_deref().unwrap_or("size unknown"),
            model.file_bytes as f64 / 1024.0_f64.powi(3),
            model.tensor_count,
            display_optional(model.layer_count),
            display_optional(model.context_length)
        );
    }
    Ok(())
}

fn display_optional(value: Option<u64>) -> String {
    value
        .map(|number| number.to_string())
        .unwrap_or_else(|| "unknown".into())
}

async fn send(target: SocketAddr, input: PathBuf, tensor_id: u32) -> Result<()> {
    let data = fs::read(&input)
        .await
        .with_context(|| format!("reading {}", input.display()))?;
    if data.is_empty() {
        bail!("input file is empty");
    }
    let socket = UdpSocket::bind("0.0.0.0:0").await?;
    socket.connect(target).await?;
    let message_id = (std::process::id() ^ (data.len() as u32)) | 1;
    let chunks: Vec<&[u8]> = data.chunks(CHUNK_SIZE).collect();
    println!(
        "AITP: sending {} bytes in {} chunks to {}",
        data.len(),
        chunks.len(),
        target
    );

    let mut acked_total = 0usize;
    for (base, batch) in chunks.chunks(WINDOW_PACKETS).enumerate() {
        let first_seq = base * WINDOW_PACKETS;
        let mut acked = vec![false; batch.len()];
        let mut attempts = 0usize;
        while acked.iter().any(|v| !v) {
            for (i, payload) in batch.iter().enumerate() {
                if !acked[i] {
                    let seq = (first_seq + i) as u32;
                    let h = make_header(KIND_DATA, message_id, tensor_id, seq, payload);
                    socket.send(&packet(h, payload)).await?;
                }
            }
            let deadline = tokio::time::Instant::now() + ACK_WAIT;
            let mut buf = [0u8; 2048];
            while tokio::time::Instant::now() < deadline && acked.iter().any(|v| !v) {
                match timeout(
                    deadline - tokio::time::Instant::now(),
                    socket.recv(&mut buf),
                )
                .await
                {
                    Ok(Ok(n)) => {
                        if let Ok(h) = Header::decode(&buf[..n]) {
                            if h.kind == KIND_ACK
                                && h.message_id == message_id
                                && h.tensor_id == tensor_id
                            {
                                let seq = h.sequence as usize;
                                if seq >= first_seq && seq < first_seq + batch.len() {
                                    let idx = seq - first_seq;
                                    if !acked[idx] {
                                        acked[idx] = true;
                                        acked_total += 1;
                                    }
                                }
                            }
                        }
                    }
                    Ok(Err(e)) => return Err(e.into()),
                    Err(_) => break,
                }
            }
            attempts += 1;
            if attempts > RETRY_LIMIT {
                bail!(
                    "retry limit exceeded; {acked_total}/{} chunks acknowledged",
                    chunks.len()
                );
            }
        }
        println!("progress: {}/{} chunks", acked_total, chunks.len());
    }

    let fin_payload = [
        (chunks.len() as u32).to_be_bytes().as_slice(),
        (data.len() as u64).to_be_bytes().as_slice(),
    ]
    .concat();
    let fin = packet(
        make_header(
            KIND_FIN,
            message_id,
            tensor_id,
            chunks.len() as u32,
            &fin_payload,
        ),
        &fin_payload,
    );
    let mut buf = [0u8; 2048];
    for _ in 0..RETRY_LIMIT {
        socket.send(&fin).await?;
        if let Ok(Ok(n)) = timeout(Duration::from_secs(1), socket.recv(&mut buf)).await {
            if let Ok(h) = Header::decode(&buf[..n]) {
                if h.kind == KIND_FIN_ACK && h.message_id == message_id {
                    println!("transfer complete");
                    return Ok(());
                }
            }
        }
    }
    bail!("receiver did not confirm transfer completion")
}

async fn prepare_tensor_offer(
    target: SocketAddr,
    descriptor_path: PathBuf,
) -> Result<(UdpSocket, TensorOfferMessage, Vec<u8>)> {
    let key = auth::cluster_key_from_env()?
        .context("set AITP_CLUSTER_KEY to the same 32+ byte secret used by the worker")?;
    let descriptor_bytes = fs::read(&descriptor_path)
        .await
        .with_context(|| format!("reading {}", descriptor_path.display()))?;
    let descriptor: TensorDescriptor =
        serde_json::from_slice(&descriptor_bytes).context("parsing tensor descriptor JSON")?;
    prepare_tensor_offer_with_descriptor(target, descriptor, key).await
}

async fn prepare_tensor_offer_with_descriptor(
    target: SocketAddr,
    descriptor: TensorDescriptor,
    key: Vec<u8>,
) -> Result<(UdpSocket, TensorOfferMessage, Vec<u8>)> {
    descriptor.validate()?;
    let sender_node_id = persistent_node_id()?;
    let sequence = next_offer_sequence()?;
    let random_id = uuid::Uuid::new_v4();
    let message_id = u32::from_be_bytes(random_id.as_bytes()[0..4].try_into()?) | 1;
    let mut offer = TensorOfferMessage {
        version: CONTROL_VERSION,
        sender_node_id,
        sequence,
        message_id,
        descriptor,
        auth_tag: Vec::new(),
    };
    auth::sign_tensor_offer(&mut offer, &key)?;

    let encoded = serde_json::to_vec(&ControlMessage::TensorOffer {
        offer: offer.clone(),
    })?;
    if encoded.len() > MAX_CONTROL_DATAGRAM {
        bail!(
            "tensor offer is {} bytes; control-plane limit is {}",
            encoded.len(),
            MAX_CONTROL_DATAGRAM
        );
    }

    let bind = if target.is_ipv4() {
        "0.0.0.0:0"
    } else {
        "[::]:0"
    };
    let socket = UdpSocket::bind(bind).await?;
    socket.send_to(&encoded, target).await?;
    Ok((socket, offer, key))
}

async fn await_tensor_admission(
    socket: &UdpSocket,
    target: SocketAddr,
    offer: &TensorOfferMessage,
    key: &[u8],
) -> Result<TensorOfferReply> {
    let mut buf = [0u8; MAX_CONTROL_DATAGRAM];
    let (n, peer) = timeout(Duration::from_secs(3), socket.recv_from(&mut buf))
        .await
        .context("timed out waiting for tensor-offer admission reply")??;
    if peer != target {
        bail!("tensor-offer reply came from unexpected peer {peer}");
    }
    let response: ControlMessage = serde_json::from_slice(&buf[..n])?;
    let ControlMessage::TensorOfferReply { reply } = response else {
        bail!("worker returned an unexpected control message");
    };
    if !auth::verify_tensor_offer_reply(&reply, key)? {
        bail!("worker reply authentication failed; verify that both nodes share the same AITP_CLUSTER_KEY");
    }
    if reply.sender_node_id != offer.sender_node_id
        || reply.sequence != offer.sequence
        || reply.message_id != offer.message_id
        || reply.tensor_id != offer.descriptor.tensor_id
    {
        bail!("worker reply does not match this tensor offer");
    }
    if !reply.accepted {
        bail!(
            "worker rejected tensor offer: {}",
            reply.reason.as_deref().unwrap_or("no reason supplied")
        );
    }
    Ok(reply)
}

async fn offer_tensor(target: SocketAddr, descriptor_path: PathBuf) -> Result<()> {
    let (socket, offer, key) = prepare_tensor_offer(target, descriptor_path).await?;
    let reply = await_tensor_admission(&socket, target, &offer, &key).await?;
    println!(
        "Worker {} admitted metadata for tensor '{}' ({} bytes).",
        reply.receiver_node_id, offer.descriptor.name, offer.descriptor.byte_len
    );
    println!("No tensor bytes were sent; use send-tensor to complete the authenticated transfer.");
    Ok(())
}

async fn send_tensor(
    target: SocketAddr,
    data_target: Option<SocketAddr>,
    descriptor_path: PathBuf,
    input: PathBuf,
) -> Result<()> {
    let (socket, offer, key) = prepare_tensor_offer(target, descriptor_path).await?;
    let reply = await_tensor_admission(&socket, target, &offer, &key).await?;
    let data_target = data_target.unwrap_or_else(|| SocketAddr::new(target.ip(), 9000));
    if data_target.ip() != target.ip() {
        bail!("control and data targets must use the same worker IP so the admitted UDP peer stays bound to this transfer");
    }
    println!(
        "Worker {} admitted tensor '{}'; starting payload transfer.",
        reply.receiver_node_id, offer.descriptor.name
    );
    tensor_transfer::send_tensor_data(&socket, data_target, &input, &offer, &key).await
}

async fn send_gguf_tensor(
    target: SocketAddr,
    data_target: Option<SocketAddr>,
    model_path: PathBuf,
    tensor_name: String,
    tensor_id: u32,
) -> Result<()> {
    let data_target = data_target.unwrap_or_else(|| SocketAddr::new(target.ip(), 9000));
    if data_target.ip() != target.ip() {
        bail!("control and data targets must use the same worker IP so the admitted UDP peer stays bound to this transfer");
    }

    let source_path = model_path.clone();
    let source_name = tensor_name.clone();
    let source = tokio::task::spawn_blocking(move || {
        gguf::open_tensor_source(&source_path, &source_name, tensor_id)
    })
    .await
    .context("joining GGUF tensor source inspection task")??;
    let (source_file, descriptor, source_offset) = source.into_parts();

    if descriptor.byte_len > worker::DEFAULT_MAX_OFFER_BYTES {
        bail!(
            "GGUF tensor '{}' is {} bytes; the current worker limit is {} bytes",
            descriptor.name,
            descriptor.byte_len,
            worker::DEFAULT_MAX_OFFER_BYTES
        );
    }

    let key = auth::cluster_key_from_env()?
        .context("set AITP_CLUSTER_KEY to the same 32+ byte secret used by the worker")?;
    let (socket, offer, key) =
        prepare_tensor_offer_with_descriptor(target, descriptor, key).await?;
    let reply = await_tensor_admission(&socket, target, &offer, &key).await?;

    println!(
        "Worker {} admitted GGUF tensor '{}'; streaming {} bytes from {} at offset {} without extracting a copy.",
        reply.receiver_node_id,
        offer.descriptor.name,
        offer.descriptor.byte_len,
        model_path.display(),
        source_offset
    );
    let mut source_file = fs::File::from_std(source_file);
    tensor_transfer::send_tensor_range(
        &socket,
        data_target,
        &mut source_file,
        source_offset,
        offer.descriptor.byte_len,
        &offer,
        &key,
    )
    .await
}

async fn receive(bind: SocketAddr, output: PathBuf) -> Result<()> {
    let socket = UdpSocket::bind(bind).await?;
    println!("AITP receiver listening on {}", socket.local_addr()?);
    let mut buf = [0u8; 2048];
    let mut active: Option<(u32, u32, SocketAddr, tokio::fs::File, HashSet<u32>)> = None;

    loop {
        let (n, peer) = socket.recv_from(&mut buf).await?;
        let h = match Header::decode(&buf[..n]) {
            Ok(h) => h,
            Err(_) => continue,
        };
        if HEADER_LEN + h.payload_len as usize != n {
            continue;
        }
        let payload = &buf[HEADER_LEN..n];
        if checksum(payload) != h.checksum {
            continue;
        }

        if h.kind == KIND_DATA {
            let needs_new = active
                .as_ref()
                .map(|a| a.0 != h.message_id || a.1 != h.tensor_id || a.2 != peer)
                .unwrap_or(true);
            if needs_new {
                let file = fs::File::create(&output).await?;
                active = Some((h.message_id, h.tensor_id, peer, file, HashSet::new()));
                println!(
                    "receiving message {} tensor {} from {}",
                    h.message_id, h.tensor_id, peer
                );
            }
            if let Some((msg, tensor, addr, file, received)) = active.as_mut() {
                if *msg == h.message_id && *tensor == h.tensor_id && *addr == peer {
                    use tokio::io::{AsyncSeekExt, AsyncWriteExt};
                    if !received.contains(&h.sequence) {
                        file.seek(std::io::SeekFrom::Start(
                            h.sequence as u64 * CHUNK_SIZE as u64,
                        ))
                        .await?;
                        file.write_all(payload).await?;
                        received.insert(h.sequence);
                    }
                    let ack = packet(
                        make_header(KIND_ACK, h.message_id, h.tensor_id, h.sequence, &[]),
                        &[],
                    );
                    socket.send_to(&ack, peer).await?;
                }
            }
        } else if h.kind == KIND_FIN {
            if payload.len() != 12 {
                continue;
            }
            let total_chunks = u32::from_be_bytes(payload[0..4].try_into()?);
            let total_bytes = u64::from_be_bytes(payload[4..12].try_into()?);
            if let Some((msg, tensor, addr, file, received)) = active.as_mut() {
                if *msg == h.message_id
                    && *tensor == h.tensor_id
                    && *addr == peer
                    && received.len() == total_chunks as usize
                {
                    file.set_len(total_bytes).await?;
                    file.sync_all().await?;
                    let ack = packet(
                        make_header(KIND_FIN_ACK, h.message_id, h.tensor_id, total_chunks, &[]),
                        &[],
                    );
                    socket.send_to(&ack, peer).await?;
                    println!("saved {} bytes to {}", total_bytes, output.display());
                    active = None;
                }
            }
        }
    }
}

fn aitp_state_dir() -> Result<PathBuf> {
    let base = if cfg!(windows) {
        std::env::var_os("APPDATA").map(PathBuf::from)
    } else {
        std::env::var_os("HOME").map(PathBuf::from)
    }
    .unwrap_or(std::env::current_dir()?);
    let dir = if cfg!(windows) {
        base.join("aitp")
    } else {
        base.join(".aitp")
    };
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

fn persistent_node_id() -> Result<String> {
    let path = aitp_state_dir()?.join("node-id");
    if let Ok(existing) = std::fs::read_to_string(&path) {
        let id = existing.trim();
        if uuid::Uuid::parse_str(id).is_ok() {
            return Ok(id.to_owned());
        }
    }
    let id = uuid::Uuid::new_v4().to_string();
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .open(path)?;
    file.write_all(id.as_bytes())?;
    file.sync_all()?;
    Ok(id)
}

fn next_offer_sequence() -> Result<u64> {
    let path = aitp_state_dir()?.join("offer-sequence");
    let previous = match std::fs::read_to_string(&path) {
        Ok(value) => value
            .trim()
            .parse::<u64>()
            .context("parsing persisted tensor-offer sequence")?,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => 0,
        Err(error) => return Err(error.into()),
    };
    let next = previous
        .checked_add(1)
        .context("tensor-offer sequence exhausted")?;
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .open(path)?;
    file.write_all(next.to_string().as_bytes())?;
    file.sync_all()?;
    Ok(next)
}

async fn run_node(
    bind: SocketAddr,
    data_port: u16,
    name: Option<String>,
    manager: Option<SocketAddr>,
    heartbeat_ms: u64,
    stage_bind: SocketAddr,
    shard_stage_bind: SocketAddr,
    activation_bind: SocketAddr,
) -> Result<()> {
    let cluster_key = auth::cluster_key_from_env()?;
    if manager.is_some() && cluster_key.is_none() {
        bail!("joining a managed cluster requires AITP_CLUSTER_KEY (at least 32 bytes), matching the manager");
    }
    let session_id = uuid::Uuid::new_v4().to_string();
    if data_port == 0 {
        bail!("data port must be nonzero");
    }
    if stage_bind.port() == 0 || shard_stage_bind.port() == 0 {
        bail!("model-stage and shard-stage TCP ports must be nonzero");
    }
    validate_activation_listener_ports(stage_bind, shard_stage_bind, activation_bind)?;
    let socket = UdpSocket::bind(bind).await?;
    let node_id = persistent_node_id()?;
    let allocation_book = Arc::new(Mutex::new(allocation::NodeAllocationBook::default()));
    if let Some(key) = cluster_key.clone() {
        let listener = TcpListener::bind(activation_bind).await.with_context(|| {
            format!("binding authenticated activation listener {activation_bind}")
        })?;
        let activation_node_id = node_id.clone();
        let activation_session_id = session_id.clone();
        let activation_directory = std::env::var_os("AITP_ACTIVATION_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("aitp-activations"));
        let activation_book = allocation_book.clone();
        tokio::spawn(async move {
            if let Err(error) = activation_service::serve_activation_listener(
                listener,
                key,
                activation_node_id,
                activation_session_id,
                activation_directory,
                Duration::from_secs(600),
                activation::ActivationReplayGuard::default(),
                activation_book,
            )
            .await
            {
                eprintln!("AITP activation listener stopped: {error:#}");
            }
        });
        println!("Authenticated inter-worker activation TCP listener active on {activation_bind}");
    }
    let offer_admission = Arc::new(Mutex::new(OfferAdmission::default()));
    if manager.is_some() {
        let key = cluster_key
            .clone()
            .context("managed model staging requires AITP_CLUSTER_KEY")?;
        let shard_key = key.clone();
        let listener = TcpListener::bind(stage_bind)
            .await
            .with_context(|| format!("binding lease-bound GGUF staging listener {stage_bind}"))?;
        let stage_book = allocation_book.clone();
        let stage_node_id = node_id.clone();
        let stage_session_id = session_id.clone();
        let stage_directory = model_stage::configured_model_dir();
        tokio::spawn(async move {
            if let Err(error) = model_stage::run_listener(
                listener,
                stage_node_id,
                stage_session_id,
                key,
                stage_book,
                stage_directory,
            )
            .await
            {
                eprintln!("AITP GGUF staging listener stopped: {error:#}");
            }
        });
        println!("Lease-bound GGUF staging TCP listener active on {stage_bind}");

        let shard_listener = TcpListener::bind(shard_stage_bind).await.with_context(|| {
            format!("binding authenticated GGUF shard staging listener {shard_stage_bind}")
        })?;
        let shard_book = allocation_book.clone();
        let shard_node_id = node_id.clone();
        let shard_session_id = session_id.clone();
        let shard_directory = shard_stage::configured_shard_dir();
        tokio::spawn(async move {
            if let Err(error) = shard_stage::run_listener(
                shard_listener,
                shard_node_id,
                shard_session_id,
                shard_key,
                shard_book,
                shard_directory,
            )
            .await
            {
                eprintln!("AITP GGUF shard staging listener stopped: {error:#}");
            }
        });
        println!(
            "Authenticated partial-GGUF shard staging TCP listener active on {shard_stage_bind}"
        );
    }
    if let Some(key) = cluster_key.clone() {
        let data_bind = SocketAddr::new(bind.ip(), data_port);
        let data_socket = UdpSocket::bind(data_bind)
            .await
            .with_context(|| format!("binding authenticated tensor data port {data_bind}"))?;
        let admission_state = offer_admission.clone();
        tokio::spawn(async move {
            if let Err(error) =
                tensor_transfer::run_receiver(data_socket, key, admission_state).await
            {
                eprintln!("AITP authenticated tensor receiver stopped: {error:#}");
            }
        });
    }
    let hostname = name.unwrap_or_else(local_hostname);
    let logical_cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let mut system = System::new_all();
    system.refresh_memory();
    let total_memory_bytes = system.total_memory();
    let available_memory_bytes = system.available_memory();
    let cpu_model = system
        .cpus()
        .first()
        .map(|cpu| cpu.brand().trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "Unknown CPU".into());
    let accelerators = hardware::detect_accelerators();
    let announcement = NodeAnnouncement {
        version: CONTROL_VERSION,
        nonce: String::new(),
        node_id: node_id.clone(),
        hostname: hostname.clone(),
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        logical_cpus,
        cpu_model: cpu_model.clone(),
        accelerators: accelerators.clone(),
        total_memory_bytes,
        available_memory_bytes,
        inference_port: data_port,
    };

    println!(
        "AITP node '{}' [{}] listening on {}",
        hostname,
        node_id,
        socket.local_addr()?
    );
    println!(
        "Persistent identity stored locally; {} logical CPUs, {:.1} GiB total RAM, {:.1} GiB available RAM.",
        logical_cpus,
        total_memory_bytes as f64 / 1024.0_f64.powi(3),
        available_memory_bytes as f64 / 1024.0_f64.powi(3)
    );
    println!("CPU: {}", cpu_model);
    for gpu in &accelerators {
        println!(
            "Accelerator: {} ({}, {})",
            gpu.name,
            gpu.vendor,
            hardware::memory_label(gpu)
        );
    }
    if accelerators.is_empty() {
        println!("No GPU probe found. Apple Silicon GPU shares unified system memory.");
    }
    if cluster_key.is_some() {
        println!("Authenticated tensor offers and bounded tensor reception are enabled.");
    } else {
        println!("Tensor offers and tensor reception are disabled; set AITP_CLUSTER_KEY on trusted cluster nodes to enable them.");
    }
    println!("No remote command execution is supported.");

    if let Some(manager_addr) = manager {
        let key = cluster_key
            .as_deref()
            .context("joining a managed cluster requires AITP_CLUSTER_KEY")?;
        let auth_tag = auth::sign_node_registration(&announcement, &session_id, key)?;
        let registration = serde_json::to_vec(&ControlMessage::Register {
            node: announcement.clone(),
            session_id: session_id.clone(),
            auth_tag,
        })?;
        if registration.len() > MAX_CONTROL_DATAGRAM {
            bail!(
                "authenticated node registration is {} bytes; control-plane limit is {}",
                registration.len(),
                MAX_CONTROL_DATAGRAM
            );
        }
        socket.send_to(&registration, manager_addr).await?;
        println!(
            "Sent authenticated registration to cluster manager at {}",
            manager_addr
        );
    }

    let mut heartbeat = tokio::time::interval(Duration::from_millis(heartbeat_ms.max(100)));
    let mut sequence = 0u64;
    let mut offer_reap = tokio::time::interval(Duration::from_secs(1));
    let mut buf = [0u8; MAX_CONTROL_DATAGRAM];

    loop {
        tokio::select! {
            _ = heartbeat.tick(), if manager.is_some() => {
                sequence = sequence.saturating_add(1);
                let available_memory_bytes = {
                    system.refresh_memory();
                    system.available_memory().min(total_memory_bytes)
                };
                let key = cluster_key
                    .as_deref()
                    .context("managed-cluster heartbeat requires AITP_CLUSTER_KEY")?;
                let reserved_memory_bytes = allocation_book.lock().await.reserved_bytes();
                let auth_tag = auth::sign_node_heartbeat(
                    CONTROL_VERSION,
                    &node_id,
                    &session_id,
                    sequence,
                    available_memory_bytes,
                    reserved_memory_bytes,
                    key,
                )?;
                let message = ControlMessage::Heartbeat {
                    version: CONTROL_VERSION,
                    node_id: node_id.clone(),
                    session_id: session_id.clone(),
                    sequence,
                    available_memory_bytes,
                    reserved_memory_bytes,
                    auth_tag,
                };
                let encoded = serde_json::to_vec(&message)?;
                if encoded.len() > MAX_CONTROL_DATAGRAM {
                    bail!("authenticated heartbeat exceeds the control-plane datagram limit");
                }
                if let Some(manager_addr) = manager {
                    socket.send_to(&encoded, manager_addr).await?;
                }
            }
            _ = offer_reap.tick() => {
                offer_admission.lock().await.expire(Instant::now());
                allocation_book.lock().await.expire(Instant::now());
            }
            received = socket.recv_from(&mut buf) => {
                let (n, peer) = received?;
                if n == 0 || n > MAX_CONTROL_DATAGRAM { continue; }
                let Ok(message) = serde_json::from_slice::<ControlMessage>(&buf[..n]) else { continue };
                match message {
                    ControlMessage::Discover { version, nonce } if version == CONTROL_VERSION => {
                        let mut response_node = announcement.clone();
                        response_node.nonce = nonce;
                        let response = serde_json::to_vec(&ControlMessage::Announce(response_node))?;
                        if response.len() <= MAX_CONTROL_DATAGRAM {
                            socket.send_to(&response, peer).await?;
                        }
                    }
                    ControlMessage::TensorOffer { offer } => {
                        let Some(key) = cluster_key.as_deref() else {
                            println!("Ignoring tensor offer from {}: AITP_CLUSTER_KEY is not configured.", peer);
                            continue;
                        };
                        let admission = offer_admission.lock().await.admit(&offer, peer, key, Instant::now());
                        let (accepted, reason) = match admission {
                            Ok(()) => (true, None),
                            Err(reason) => (false, Some(reason.to_string())),
                        };
                        let mut reply = TensorOfferReply {
                            version: CONTROL_VERSION,
                            receiver_node_id: node_id.clone(),
                            sender_node_id: offer.sender_node_id.clone(),
                            sequence: offer.sequence,
                            message_id: offer.message_id,
                            tensor_id: offer.descriptor.tensor_id,
                            accepted,
                            reason,
                            auth_tag: Vec::new(),
                        };
                        auth::sign_tensor_offer_reply(&mut reply, key)?;
                        let response = serde_json::to_vec(&ControlMessage::TensorOfferReply { reply })?;
                        if response.len() <= MAX_CONTROL_DATAGRAM {
                            socket.send_to(&response, peer).await?;
                        }
                        if accepted {
                            println!(
                                "Admitted tensor metadata '{}' from {} ({} bytes); awaiting authenticated payload transfer.",
                                offer.descriptor.name, peer, offer.descriptor.byte_len
                            );
                        }
                    }
                    ControlMessage::AllocationPrepare { request } => {
                        if manager.is_none() {
                            continue;
                        }
                        let Some(key) = cluster_key.as_deref() else {
                            continue;
                        };
                        if !auth::verify_allocation_prepare(&request, key).unwrap_or(false) {
                            continue;
                        }
                        system.refresh_memory();
                        let available_memory_bytes = system.available_memory().min(total_memory_bytes);
                        let result = allocation_book.lock().await.prepare(
                            &request,
                            &node_id,
                            &session_id,
                            key,
                            available_memory_bytes,
                            Instant::now(),
                            allocation::unix_now()?,
                        );
                        let accepted = result.is_ok();
                        let reason = result.err().map(str::to_string);
                        let mut reply = AllocationReply {
                            version: CONTROL_VERSION,
                            coordinator_node_id: request.coordinator_node_id.clone(),
                            node_id: node_id.clone(),
                            session_id: session_id.clone(),
                            lease_id: request.lease_id.clone(),
                            accepted,
                            reason,
                            reserved_bytes: request.reserved_bytes,
                            expires_at_unix: request.expires_at_unix,
                            auth_tag: Vec::new(),
                        };
                        if auth::sign_allocation_reply(&mut reply, key).is_ok() {
                            let response = serde_json::to_vec(&ControlMessage::AllocationReply { reply })?;
                            if response.len() <= MAX_CONTROL_DATAGRAM {
                                socket.send_to(&response, peer).await?;
                            }
                        }
                    }
                    ControlMessage::AllocationRelease { request } => {
                        if manager.is_none() {
                            continue;
                        }
                        let Some(key) = cluster_key.as_deref() else {
                            continue;
                        };
                        if !auth::verify_allocation_release(&request, key).unwrap_or(false) {
                            continue;
                        }
                        let released = allocation_book.lock().await.release(
                            &request,
                            &node_id,
                            &session_id,
                            key,
                            Instant::now(),
                        ).unwrap_or(false);
                        let mut reply = AllocationReleaseReply {
                            version: CONTROL_VERSION,
                            coordinator_node_id: request.coordinator_node_id.clone(),
                            node_id: node_id.clone(),
                            session_id: session_id.clone(),
                            lease_id: request.lease_id.clone(),
                            released,
                            auth_tag: Vec::new(),
                        };
                        if auth::sign_allocation_release_reply(&mut reply, key).is_ok() {
                            let response = serde_json::to_vec(&ControlMessage::AllocationReleaseReply { reply })?;
                            if response.len() <= MAX_CONTROL_DATAGRAM {
                                socket.send_to(&response, peer).await?;
                            }
                        }
                    }
                    ControlMessage::AllocationStatus { request } => {
                        if manager.is_none() {
                            continue;
                        }
                        let Some(key) = cluster_key.as_deref() else {
                            continue;
                        };
                        if !auth::verify_allocation_status(&request, key).unwrap_or(false)
                            || request.target_node_id != node_id
                        {
                            continue;
                        }
                        let (active, reserved_bytes, expires_at_unix) = allocation_book
                            .lock()
                            .await
                            .status(
                                &request,
                                &node_id,
                                &session_id,
                                key,
                                Instant::now(),
                            )
                            .unwrap_or((false, 0, 0));
                        let mut reply = AllocationStatusReply {
                            version: CONTROL_VERSION,
                            coordinator_node_id: request.coordinator_node_id.clone(),
                            node_id: node_id.clone(),
                            session_id: session_id.clone(),
                            lease_id: request.lease_id.clone(),
                            request_id: request.request_id.clone(),
                            active,
                            reserved_bytes,
                            expires_at_unix,
                            auth_tag: Vec::new(),
                        };
                        if auth::sign_allocation_status_reply(&mut reply, key).is_ok() {
                            let response =
                                serde_json::to_vec(&ControlMessage::AllocationStatusReply { reply })?;
                            if response.len() <= MAX_CONTROL_DATAGRAM {
                                socket.send_to(&response, peer).await?;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
}

#[derive(Debug)]
struct ManagedNode {
    announcement: NodeAnnouncement,
    address: SocketAddr,
    last_seen: Instant,
    last_sequence: u64,
    session_id: String,
    reserved_memory_bytes: u64,
}

async fn run_manager(
    bind: SocketAddr,
    offline_after: Duration,
    dashboard_bind: SocketAddr,
) -> Result<()> {
    let cluster_key = auth::cluster_key_from_env()?
        .context("cluster manager requires AITP_CLUSTER_KEY (at least 32 bytes)")?;
    let socket = UdpSocket::bind(bind).await?;
    let dashboard_snapshot = dashboard::shared_snapshot();
    let dashboard_state = dashboard_snapshot.clone();
    tokio::spawn(async move {
        if let Err(error) = dashboard::serve(dashboard_bind, dashboard_state).await {
            eprintln!("AITP dashboard stopped: {error:#}");
        }
    });
    println!("AITP cluster manager listening on {}", socket.local_addr()?);
    println!(
        "Nodes are marked OFFLINE after {} ms without a heartbeat.",
        offline_after.as_millis()
    );
    println!("Dashboard is read-only and defaults to localhost; use --dashboard-bind to expose it on a trusted LAN.");
    println!("Manager membership requires HMAC authentication with AITP_CLUSTER_KEY.");

    let mut nodes: HashMap<String, ManagedNode> = HashMap::new();
    let tensor_store_dir = storage::configured_store_dir();
    let mut buf = [0u8; MAX_CONTROL_DATAGRAM];
    let mut refresh = tokio::time::interval(Duration::from_secs(1));

    loop {
        tokio::select! {
            _ = refresh.tick() => {
                let retention = offline_after.saturating_mul(10);
                nodes.retain(|_, node| node.last_seen.elapsed() <= retention);
                if !nodes.is_empty() {
                    println!("\nCLUSTER INVENTORY ({} known nodes)", nodes.len());
                    let mut ordered: BTreeMap<String, &ManagedNode> = BTreeMap::new();
                    for (id, node) in &nodes { ordered.insert(id.clone(), node); }
                    for (id, node) in ordered {
                        let age = node.last_seen.elapsed();
                        let status = if age <= offline_after { "ONLINE" } else { "OFFLINE" };
                        println!("- {} [{}] {} {} | {} | {} CPUs | RAM {:.1} GiB schedulable + {:.1} GiB reserved / {:.1} GiB total | {} | last heartbeat {:.1}s ago",
                            node.announcement.hostname, id, node.announcement.os,
                            node.announcement.arch, node.announcement.cpu_model, node.announcement.logical_cpus,
                            node.announcement.available_memory_bytes.saturating_sub(node.reserved_memory_bytes) as f64 / 1024.0_f64.powi(3),
                            node.reserved_memory_bytes as f64 / 1024.0_f64.powi(3),
                            node.announcement.total_memory_bytes as f64 / 1024.0_f64.powi(3),
                            status, age.as_secs_f32());
                        for gpu in &node.announcement.accelerators { println!("    GPU: {} ({}, {})", gpu.name, gpu.vendor, hardware::memory_label(gpu)); }
                    }
                }
                let mut snapshot_nodes = Vec::with_capacity(nodes.len());
                let mut online_nodes = 0usize;
                for (id, node) in &nodes {
                    let age = node.last_seen.elapsed();
                    let online = age <= offline_after;
                    if online { online_nodes += 1; }
                    snapshot_nodes.push(dashboard::DashboardNode {
                        node_id: id.clone(),
                        hostname: node.announcement.hostname.clone(),
                        address: node.address.to_string(),
                        session_id: node.session_id.clone(),
                        os: node.announcement.os.clone(),
                        arch: node.announcement.arch.clone(),
                        cpu_model: node.announcement.cpu_model.clone(),
                        logical_cpus: node.announcement.logical_cpus,
                        total_memory_bytes: node.announcement.total_memory_bytes,
                        available_memory_bytes: node.announcement.available_memory_bytes
                            .saturating_sub(node.reserved_memory_bytes),
                        reserved_memory_bytes: node.reserved_memory_bytes,
                        accelerators: node.announcement.accelerators.clone(),
                        online,
                        last_seen_secs: age.as_secs(),
                    });
                }
                snapshot_nodes.sort_by(|a, b| a.hostname.cmp(&b.hostname));
                let tensor_store = match storage::scan_store(&tensor_store_dir).await {
                    Ok(snapshot) => snapshot,
                    Err(error) => {
                        eprintln!("Could not scan local tensor store {}: {error:#}", tensor_store_dir.display());
                        storage::TensorStoreSnapshot::default()
                    }
                };
                {
                    let mut snapshot = dashboard_snapshot.write().await;
                    snapshot.nodes = snapshot_nodes;
                    snapshot.online_nodes = online_nodes;
                    snapshot.offline_nodes = nodes.len().saturating_sub(online_nodes);
                    snapshot.tensor_store = tensor_store;
                    snapshot.updated_at_unix = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_secs();
                }
            }
            received = socket.recv_from(&mut buf) => {
                let (n, peer) = received?;
                if n == 0 || n > MAX_CONTROL_DATAGRAM { continue; }
                let Ok(message) = serde_json::from_slice::<ControlMessage>(&buf[..n]) else { continue };
                match message {
                    ControlMessage::Register { node, session_id, auth_tag } => {
                        if auth::verify_node_registration(&node, &session_id, &auth_tag, &cluster_key)?
                            && (nodes.contains_key(&node.node_id) || nodes.len() < MAX_CLUSTER_NODES)
                        {
                            let id = node.node_id.clone();
                            let is_new = !nodes.contains_key(&id);
                            nodes.insert(id.clone(), ManagedNode {
                                announcement: node,
                                address: peer,
                                last_seen: Instant::now(),
                                last_sequence: 0,
                                session_id,
                                reserved_memory_bytes: 0,
                            });
                            println!(
                                "{} authenticated node registration: {} from {}",
                                if is_new { "New" } else { "Refreshed" },
                                id,
                                peer
                            );
                        }
                    }
                    ControlMessage::Heartbeat {
                        version,
                        node_id,
                        session_id,
                        sequence,
                        available_memory_bytes,
                        reserved_memory_bytes,
                        auth_tag,
                    } => {
                        if auth::verify_node_heartbeat(
                            version,
                            &node_id,
                            &session_id,
                            sequence,
                            available_memory_bytes,
                            reserved_memory_bytes,
                            &auth_tag,
                            &cluster_key,
                        )? {
                            if let Some(node) = nodes.get_mut(&node_id) {
                                if node.session_id == session_id && sequence > node.last_sequence {
                                    node.last_sequence = sequence;
                                    node.last_seen = Instant::now();
                                    node.address = peer;
                                    node.announcement.available_memory_bytes = available_memory_bytes
                                        .min(node.announcement.total_memory_bytes);
                                    node.reserved_memory_bytes = reserved_memory_bytes;
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
}

async fn discover(target: SocketAddr, wait: Duration) -> Result<()> {
    if !target.is_ipv4() {
        bail!("this discovery implementation currently requires an IPv4 broadcast target");
    }
    let socket = UdpSocket::bind("0.0.0.0:0").await?;
    socket.set_broadcast(true)?;
    let nonce = uuid::Uuid::new_v4().to_string();
    let query = serde_json::to_vec(&ControlMessage::Discover {
        version: CONTROL_VERSION,
        nonce: nonce.clone(),
    })?;
    socket.send_to(&query, target).await?;
    println!(
        "Searching for AITP nodes via {} for {} ms...",
        target,
        wait.as_millis()
    );

    let deadline = tokio::time::Instant::now() + wait;
    let mut nodes = BTreeMap::<String, NodeAnnouncement>::new();
    let mut buf = [0u8; MAX_CONTROL_DATAGRAM];
    while tokio::time::Instant::now() < deadline {
        let remaining = deadline - tokio::time::Instant::now();
        match timeout(remaining, socket.recv_from(&mut buf)).await {
            Ok(Ok((n, _peer))) => {
                if n == 0 || n > MAX_CONTROL_DATAGRAM {
                    continue;
                }
                let Ok(ControlMessage::Announce(node)) = serde_json::from_slice(&buf[..n]) else {
                    continue;
                };
                if node.version != CONTROL_VERSION || node.nonce != nonce {
                    continue;
                }
                nodes.entry(node.node_id.clone()).or_insert(node);
            }
            Ok(Err(e)) => return Err(e.into()),
            Err(_) => break,
        }
    }

    if nodes.is_empty() {
        println!(
            "No AITP nodes found. Check that node agents are running and UDP broadcast is allowed."
        );
    } else {
        println!("Found {} node(s):", nodes.len());
        for node in nodes.values() {
            println!("- {} [{}] {} / {} | {} | {} CPUs | {:.1}/{:.1} GiB available/total RAM | inference port {}",
                node.hostname, node.node_id, node.os, node.arch, node.cpu_model, node.logical_cpus,
                node.available_memory_bytes as f64 / 1024.0_f64.powi(3),
                node.total_memory_bytes as f64 / 1024.0_f64.powi(3), node.inference_port);
            for gpu in &node.accelerators {
                println!(
                    "    GPU: {} ({}, {})",
                    gpu.name,
                    gpu.vendor,
                    hardware::memory_label(gpu)
                );
            }
        }
    }
    Ok(())
}

fn local_hostname() -> String {
    std::env::var("HOSTNAME")
        .or_else(|_| std::env::var("COMPUTERNAME"))
        .unwrap_or_else(|_| "aitp-node".to_string())
}

async fn send_activation(
    target: SocketAddr,
    input: PathBuf,
    descriptor_path: PathBuf,
    sender_node: String,
    sender_session: String,
    receiver_node: String,
    receiver_session: String,
    layer_index: u32,
    sequence: u64,
    allocation_lease: String,
    coordinator_node: String,
    model_sha256: String,
) -> Result<()> {
    use crate::activation::{
        ActivationEnvelope, ACTIVATION_ENVELOPE_VERSION, MAX_ACTIVATION_PAYLOAD_BYTES,
    };
    use crate::activation_stream::write_envelope;
    use sha2::{Digest, Sha256};

    let key = auth::cluster_key_from_env()?.context("send-activation requires AITP_CLUSTER_KEY")?;
    uuid::Uuid::parse_str(&coordinator_node).context("coordinator node must be a UUID")?;
    uuid::Uuid::parse_str(&allocation_lease).context("allocation lease must be a UUID")?;
    for (label, value) in [
        ("sender node", sender_node.as_str()),
        ("sender process session", sender_session.as_str()),
        ("receiver node", receiver_node.as_str()),
        ("receiver process session", receiver_session.as_str()),
    ] {
        uuid::Uuid::parse_str(value).with_context(|| format!("{label} must be a UUID"))?;
    }
    let descriptor_meta = fs::symlink_metadata(&descriptor_path).await?;
    if !descriptor_meta.file_type().is_file()
        || descriptor_meta.len() == 0
        || descriptor_meta.len() > 64 * 1024
    {
        bail!("activation descriptor must be a regular JSON file no larger than 64 KiB");
    }
    let descriptor_bytes = fs::read(&descriptor_path).await?;
    let descriptor: TensorDescriptor =
        serde_json::from_slice(&descriptor_bytes).context("decoding tensor descriptor")?;
    descriptor.validate()?;

    let input_meta = fs::symlink_metadata(&input).await?;
    if !input_meta.file_type().is_file()
        || input_meta.len() == 0
        || input_meta.len() > MAX_ACTIVATION_PAYLOAD_BYTES
    {
        bail!("activation input must be a non-empty regular file within the 1 GiB protocol limit");
    }
    if descriptor.byte_len != input_meta.len() {
        bail!("tensor descriptor byte_len does not match activation input file length");
    }

    // Hash the opened file handle, then rewind it. The streaming pass hashes again
    // so a file modified during transfer is detected locally as well as remotely.
    let mut file = fs::File::open(&input).await?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0_u8; 64 * 1024];
    loop {
        let count = file.read(&mut buffer).await?;
        if count == 0 {
            break;
        }
        hasher.update(&buffer[..count]);
    }
    let expected_digest = format!("{:x}", hasher.finalize());
    file.seek(std::io::SeekFrom::Start(0)).await?;

    let mut envelope = ActivationEnvelope {
        version: ACTIVATION_ENVELOPE_VERSION,
        request_id: uuid::Uuid::new_v4(),
        sender_node_id: sender_node,
        sender_session_id: sender_session,
        receiver_node_id: receiver_node,
        receiver_session_id: receiver_session,
        sequence,
        layer_index,
        allocation_lease_id: allocation_lease,
        coordinator_node_id: coordinator_node,
        model_sha256,
        descriptor,
        payload_len: input_meta.len(),
        payload_sha256: expected_digest.clone(),
        auth_tag: Vec::new(),
    };
    envelope.sign(&key)?;

    let transfer = async {
        let mut stream = TcpStream::connect(target)
            .await
            .context("connecting to activation worker")?;
        write_envelope(&mut stream, &envelope).await?;
        let mut remaining = envelope.payload_len;
        let mut stream_hasher = Sha256::new();
        while remaining > 0 {
            let wanted = usize::try_from(remaining.min(buffer.len() as u64))?;
            let count = file
                .read(&mut buffer[..wanted])
                .await
                .context("reading activation input during transfer")?;
            if count == 0 {
                bail!("activation input was truncated during transfer");
            }
            stream
                .write_all(&buffer[..count])
                .await
                .context("sending activation payload")?;
            stream_hasher.update(&buffer[..count]);
            remaining -= count as u64;
        }
        if format!("{:x}", stream_hasher.finalize()) != expected_digest {
            bail!("activation input changed while being transferred; receiver must discard the rejected payload");
        }
        stream.shutdown().await?;
        Ok::<(), anyhow::Error>(())
    };
    timeout(Duration::from_secs(600), transfer)
        .await
        .context("activation send deadline exceeded")??;
    println!(
        "Sent authenticated activation request {} (layer {}, {} bytes) to {}",
        envelope.request_id, layer_index, envelope.payload_len, target
    );
    Ok(())
}

fn validate_activation_listener_ports(
    stage_bind: SocketAddr,
    shard_stage_bind: SocketAddr,
    activation_bind: SocketAddr,
) -> Result<()> {
    if activation_bind.port() == 0 {
        bail!("activation TCP port must be nonzero");
    }
    if stage_bind.port() == shard_stage_bind.port()
        || activation_bind.port() == stage_bind.port()
        || activation_bind.port() == shard_stage_bind.port()
    {
        bail!("model-stage, shard-stage, and activation TCP listeners must use different ports");
    }
    Ok(())
}

#[cfg(test)]
mod activation_listener_config_tests {
    use super::*;

    #[test]
    fn activation_listener_uses_a_distinct_nonzero_port() {
        assert!(validate_activation_listener_ports(
            "0.0.0.0:9004".parse().unwrap(),
            "0.0.0.0:9005".parse().unwrap(),
            "0.0.0.0:9006".parse().unwrap(),
        )
        .is_ok());
        assert!(validate_activation_listener_ports(
            "0.0.0.0:9004".parse().unwrap(),
            "0.0.0.0:9005".parse().unwrap(),
            "0.0.0.0:9005".parse().unwrap(),
        )
        .is_err());
        assert!(validate_activation_listener_ports(
            "0.0.0.0:9004".parse().unwrap(),
            "0.0.0.0:9005".parse().unwrap(),
            "0.0.0.0:0".parse().unwrap(),
        )
        .is_err());
    }
}
