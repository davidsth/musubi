//! Authenticated, lease-bound transfer of partial GGUF layer shards.
//!
//! This listener is separate from the JSON UDP control plane, the fixed-header
//! UDP tensor data plane, and the full-GGUF TCP staging service. It accepts only
//! a shard whose signed manifest and lease match the worker's active reservation.
use crate::{
    allocation::{self, AllocationLeaseRecord, NodeAllocationBook},
    shard::{self, GgufShardManifest},
};
use anyhow::{bail, Context, Result};
use hmac::{Hmac, Mac};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    io::Read,
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::{
    fs::{self, OpenOptions},
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    sync::Mutex,
    task::JoinSet,
    time::timeout,
};
use uuid::Uuid;

type HmacSha256 = Hmac<Sha256>;

pub const DEFAULT_SHARD_STAGE_PORT: u16 = 9005;
/// Default number of different worker shard uploads performed concurrently.
pub const DEFAULT_SHARD_STAGE_PARALLELISM: usize = 2;
/// Bounds simultaneous shard sender buffers and TCP streams.
pub const MAX_SHARD_STAGE_PARALLELISM: usize = 8;
/// Bounds metadata and task creation for one lease.
pub const MAX_SHARD_STAGE_TARGETS: usize = 256;
/// Caps aggregate serialized shard metadata retained for one staging batch.
pub const MAX_SHARD_STAGE_BATCH_MANIFEST_BYTES: usize = 64 * 1024 * 1024;
const SHARD_STAGE_PROTOCOL_VERSION: u16 = 1;
const COPY_BUFFER_BYTES: usize = 1024 * 1024;
const MAX_SHARD_BYTES: u64 = 256 * 1024 * 1024 * 1024;
const MAX_REQUEST_FRAME_BYTES: usize =
    shard::MAX_SHARD_MANIFEST_BYTES + allocation::MAX_LEASE_FILE_BYTES as usize + 64 * 1024;
const MAX_REPLY_FRAME_BYTES: usize = 16 * 1024;
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const IO_IDLE_TIMEOUT: Duration = Duration::from_secs(30);
const REQUEST_HEADER_TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ShardStageStatus {
    Ready,
    AlreadyPresent,
    Rejected,
    Complete,
}

/// Outcome for one assigned worker in a bounded shard-staging fan-out.
/// Results are returned in lease order even when transfers complete out of order.
#[derive(Debug)]
pub struct ShardStageWorkerResult {
    pub node_id: String,
    pub address: SocketAddr,
    pub result: Result<ShardStageReply>,
}

/// The coordinator sends the complete authenticated lease and shard sidecar.
/// The worker checks both against its in-memory reservation before accepting bytes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShardStageRequest {
    pub version: u16,
    pub request_id: String,
    pub target_node_id: String,
    pub target_session_id: String,
    pub shard_bytes: u64,
    pub shard_sha256: String,
    pub lease: AllocationLeaseRecord,
    pub manifest: GgufShardManifest,
    pub auth_tag: Vec<u8>,
}

impl ShardStageRequest {
    pub fn validate(&self) -> Result<()> {
        if self.version != SHARD_STAGE_PROTOCOL_VERSION
            || !valid_uuid(&self.request_id)
            || !valid_uuid(&self.target_node_id)
            || !valid_uuid(&self.target_session_id)
            || !is_lower_hex_digest(&self.shard_sha256)
            || self.shard_bytes == 0
            || self.shard_bytes > MAX_SHARD_BYTES
        {
            bail!("shard-stage request contains invalid or out-of-range metadata");
        }

        allocation::validate_lease_record(&self.lease)
            .context("validating allocation lease in shard-stage request")?;
        self.manifest.validate()?;
        let now = allocation::unix_now()?;
        if self.lease.expires_at_unix <= now {
            bail!("allocation lease has expired");
        }
        if self.manifest.generated_at_unix < self.lease.created_at_unix
            || self.manifest.generated_at_unix > now
            || self.manifest.lease_id != self.lease.lease_id
            || self.manifest.coordinator_node_id != self.lease.coordinator_node_id
            || self.manifest.lease_expires_at_unix != self.lease.expires_at_unix
            || self.manifest.source_model_filename != self.lease.model_filename
            || self.manifest.source_model_sha256 != self.lease.model_sha256
            || self.manifest.node_id != self.target_node_id
            || self.manifest.node_session_id != self.target_session_id
            || self.manifest.shard_bytes != self.shard_bytes
            || self.manifest.shard_sha256 != self.shard_sha256
        {
            bail!("shard manifest does not match the allocation lease or request");
        }

        let expected_name = format!(
            "aitp-shard-{}-{}.gguf",
            self.lease.lease_id, self.target_node_id
        );
        if self.manifest.shard_file != expected_name {
            bail!("shard manifest contains an unexpected artifact filename");
        }

        // Validate the complete layer partition, not only this worker's range.
        let mut node_ids = HashSet::with_capacity(self.lease.targets.len());
        let mut ranges = Vec::with_capacity(self.lease.targets.len());
        for (index, target) in self.lease.targets.iter().enumerate() {
            if !valid_uuid(&target.node_id)
                || !valid_uuid(&target.node_session_id)
                || !node_ids.insert(target.node_id.as_str())
            {
                bail!("allocation lease contains an invalid or duplicate target");
            }
            match (target.first_layer, target.end_layer_exclusive) {
                (Some(start), Some(end))
                    if start < end && end <= self.manifest.model_layer_count =>
                {
                    ranges.push((start, end, index));
                }
                (None, None) => {}
                _ => bail!("allocation lease contains an invalid layer range"),
            }
        }
        ranges.sort_unstable_by_key(|range| range.0);
        let mut next_layer = 0u64;
        for (start, end, _) in ranges {
            if start != next_layer {
                bail!("allocation lease has overlapping or missing layer ranges");
            }
            next_layer = end;
        }
        if next_layer != self.manifest.model_layer_count {
            bail!("allocation lease does not assign every transformer layer");
        }

        let target = self
            .lease
            .targets
            .iter()
            .find(|target| target.node_id == self.target_node_id)
            .context("target worker is not assigned by this allocation lease")?;
        if target.node_session_id != self.target_session_id
            || target.first_layer != self.manifest.first_layer
            || target.end_layer_exclusive != self.manifest.end_layer_exclusive
        {
            bail!("shard target session or layer range does not match the allocation lease");
        }

        let (layer_start, layer_end) = match (target.first_layer, target.end_layer_exclusive) {
            (Some(start), Some(end)) => (Some(start), Some(end)),
            (None, None) => (None, None),
            _ => bail!("allocation lease contains an invalid target layer range"),
        };
        let mut tensor_bytes = 0u64;
        let mut has_layer_tensor = false;
        let mut has_non_layer_tensor = false;
        for tensor in &self.manifest.tensor_records {
            tensor_bytes = tensor_bytes
                .checked_add(tensor.byte_len)
                .context("shard tensor byte total overflow")?;
            match parse_layer_index(&tensor.name)? {
                Some(index) => {
                    let (Some(start), Some(end)) = (layer_start, layer_end) else {
                        bail!("worker without a layer range received a transformer tensor");
                    };
                    if index < start || index >= end {
                        bail!("shard contains a tensor outside the worker's assigned layer range");
                    }
                    has_layer_tensor = true;
                }
                None => has_non_layer_tensor = true,
            }
        }
        if tensor_bytes != target.reserved_bytes
            || has_non_layer_tensor != self.manifest.includes_non_layer_tensors
            || (layer_start.is_some() && !has_layer_tensor)
            || (layer_start.is_none() && !has_non_layer_tensor)
        {
            bail!(
                "shard tensor inventory does not match the worker's reserved bytes and layer range"
            );
        }

        let pretty_manifest = serde_json::to_vec_pretty(&self.manifest)?;
        if pretty_manifest.len() > shard::MAX_SHARD_MANIFEST_BYTES {
            bail!("pretty-printed shard manifest exceeds the worker's manifest size limit");
        }
        let encoded_lease = serde_json::to_vec(&self.lease)?;
        if encoded_lease.len() as u64 > allocation::MAX_LEASE_FILE_BYTES {
            bail!("allocation lease in shard-stage request exceeds its size limit");
        }
        let encoded = serde_json::to_vec(self)?;
        if encoded.len() > MAX_REQUEST_FRAME_BYTES {
            bail!("shard-stage request exceeds the bounded metadata frame size");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShardStageReply {
    pub version: u16,
    pub coordinator_node_id: String,
    pub node_id: String,
    pub session_id: String,
    pub lease_id: String,
    pub request_id: String,
    pub shard_sha256: String,
    pub shard_bytes: u64,
    pub status: ShardStageStatus,
    pub artifact_file: Option<String>,
    pub manifest_file: Option<String>,
    pub reason: Option<String>,
    pub auth_tag: Vec<u8>,
}

pub fn configured_shard_dir() -> PathBuf {
    std::env::var_os("AITP_SHARD_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("aitp-models").join("shards"))
}

pub fn manifest_filename(lease_id: &str, node_id: &str) -> String {
    format!("aitp-shard-{lease_id}-{node_id}.json")
}

pub async fn run_listener(
    listener: TcpListener,
    node_id: String,
    session_id: String,
    key: Vec<u8>,
    allocation_book: Arc<Mutex<NodeAllocationBook>>,
    shard_dir: PathBuf,
) -> Result<()> {
    loop {
        let (stream, peer) = listener.accept().await?;
        // One bounded transfer at a time keeps disk writers and verification work finite.
        if let Err(error) = serve_connection(
            stream,
            peer,
            &node_id,
            &session_id,
            &key,
            allocation_book.clone(),
            &shard_dir,
        )
        .await
        {
            eprintln!("AITP shard-stage connection from {peer} ended: {error:#}");
        }
    }
}

async fn serve_connection(
    mut stream: TcpStream,
    _peer: SocketAddr,
    node_id: &str,
    session_id: &str,
    key: &[u8],
    allocation_book: Arc<Mutex<NodeAllocationBook>>,
    shard_dir: &Path,
) -> Result<()> {
    stream.set_nodelay(true)?;
    let request: ShardStageRequest = timeout(
        REQUEST_HEADER_TIMEOUT,
        read_frame(&mut stream, MAX_REQUEST_FRAME_BYTES),
    )
    .await
    .context("timed out waiting for a shard-stage request")??;

    if !verify_request(&request, key)? {
        bail!("shard-stage request authentication failed");
    }
    if request.target_node_id != node_id || request.target_session_id != session_id {
        return send_status(
            &mut stream,
            &request,
            node_id,
            session_id,
            key,
            ShardStageStatus::Rejected,
            Some("request target does not match this worker process identity".into()),
            None,
            None,
        )
        .await;
    }
    if let Err(error) = authorize_request(&request, node_id, session_id, &allocation_book).await {
        return send_status(
            &mut stream,
            &request,
            node_id,
            session_id,
            key,
            ShardStageStatus::Rejected,
            Some(format!(
                "allocation lease is not active on this worker: {error:#}"
            )),
            None,
            None,
        )
        .await;
    }

    fs::create_dir_all(shard_dir)
        .await
        .with_context(|| format!("creating shard store {}", shard_dir.display()))?;
    let dir_metadata = fs::symlink_metadata(shard_dir).await?;
    if dir_metadata.file_type().is_symlink() || !dir_metadata.is_dir() {
        bail!("shard store must be a real directory, not a symbolic link");
    }

    let artifact_path = shard_dir.join(&request.manifest.shard_file);
    let manifest_file = manifest_filename(&request.lease.lease_id, &request.target_node_id);
    let manifest_path = shard_dir.join(&manifest_file);
    let artifact_exists = path_exists(&artifact_path).await?;
    let manifest_exists = path_exists(&manifest_path).await?;
    if artifact_exists || manifest_exists {
        if artifact_exists && manifest_exists {
            let manifest_path_copy = manifest_path.clone();
            let lease = request.lease.clone();
            let expected = request.manifest.clone();
            let existing = tokio::task::spawn_blocking(move || {
                shard::verify_shard_artifact(&manifest_path_copy, &lease)
                    .map(|artifact| artifact.manifest == expected)
            })
            .await
            .context("joining existing shard verification task")?;
            if matches!(existing, Ok(true)) {
                if let Err(error) =
                    authorize_request(&request, node_id, session_id, &allocation_book).await
                {
                    return send_status(
                        &mut stream,
                        &request,
                        node_id,
                        session_id,
                        key,
                        ShardStageStatus::Rejected,
                        Some(format!("allocation lease is no longer active: {error:#}")),
                        None,
                        None,
                    )
                    .await;
                }
                return send_status(
                    &mut stream,
                    &request,
                    node_id,
                    session_id,
                    key,
                    ShardStageStatus::AlreadyPresent,
                    None,
                    Some(request.manifest.shard_file.clone()),
                    Some(manifest_file),
                )
                .await;
            }
        } else if manifest_exists && !artifact_exists {
            let recovery_manifest = manifest_path.clone();
            let recovery_artifact = artifact_path.clone();
            let expected = request.manifest.clone();
            let recovered = tokio::task::spawn_blocking(move || {
                recover_orphan_manifest(&recovery_manifest, &recovery_artifact, &expected)
            })
            .await
            .context("joining orphan shard-manifest recovery task")?;
            if matches!(recovered, Ok(true)) {
                // The exact crash-left sidecar has been removed. Continue with
                // a fresh transfer and the normal digest/lease verification.
            } else {
                return send_status(
                    &mut stream,
                    &request,
                    node_id,
                    session_id,
                    key,
                    ShardStageStatus::Rejected,
                    Some("orphan shard manifest could not be safely recovered".into()),
                    None,
                    None,
                )
                .await;
            }
        } else {
            // An artifact without its sidecar may come from an older payload-first
            // publication attempt. Never overwrite or trust it automatically.
            return send_status(
                &mut stream,
                &request,
                node_id,
                session_id,
                key,
                ShardStageStatus::Rejected,
                Some(
                    "worker shard destination exists but does not match this lease and manifest"
                        .into(),
                ),
                None,
                None,
            )
            .await;
        }
    }

    let temporary_dir = shard_dir.join(format!(".aitp-shard-stage-{}.tmp", Uuid::new_v4()));
    fs::create_dir(&temporary_dir).await.with_context(|| {
        format!(
            "creating temporary shard directory {}",
            temporary_dir.display()
        )
    })?;
    let temporary_artifact = temporary_dir.join(&request.manifest.shard_file);
    let mut output = match OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary_artifact)
        .await
    {
        Ok(file) => file,
        Err(error) => {
            let _ = fs::remove_dir_all(&temporary_dir).await;
            return Err(error.into());
        }
    };

    if let Err(error) = send_status(
        &mut stream,
        &request,
        node_id,
        session_id,
        key,
        ShardStageStatus::Ready,
        None,
        None,
        None,
    )
    .await
    {
        drop(output);
        let _ = fs::remove_dir_all(&temporary_dir).await;
        return Err(error);
    }

    if let Err(error) = receive_payload(&mut stream, &mut output, &request).await {
        drop(output);
        let _ = fs::remove_dir_all(&temporary_dir).await;
        let _ = send_status(
            &mut stream,
            &request,
            node_id,
            session_id,
            key,
            ShardStageStatus::Rejected,
            Some("shard transfer was incomplete or failed SHA-256 verification".into()),
            None,
            None,
        )
        .await;
        return Err(error).context("receiving GGUF layer shard");
    }
    drop(output);

    let temporary_manifest = temporary_dir.join(&manifest_file);
    let encoded_manifest = serde_json::to_vec_pretty(&request.manifest)?;
    if encoded_manifest.len() > shard::MAX_SHARD_MANIFEST_BYTES {
        let _ = fs::remove_dir_all(&temporary_dir).await;
        bail!("shard manifest exceeds the worker's configured size limit");
    }
    let mut manifest_output = match OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary_manifest)
        .await
    {
        Ok(file) => file,
        Err(error) => {
            let _ = fs::remove_dir_all(&temporary_dir).await;
            return Err(error.into());
        }
    };
    if let Err(error) = manifest_output.write_all(&encoded_manifest).await {
        drop(manifest_output);
        let _ = fs::remove_dir_all(&temporary_dir).await;
        return Err(error).context("writing received shard manifest");
    }
    if let Err(error) = manifest_output.sync_all().await {
        drop(manifest_output);
        let _ = fs::remove_dir_all(&temporary_dir).await;
        return Err(error).context("syncing received shard manifest");
    }
    drop(manifest_output);

    let verify_path = temporary_manifest.clone();
    let lease = request.lease.clone();
    let expected_manifest = request.manifest.clone();
    let verification = tokio::task::spawn_blocking(move || {
        shard::verify_shard_artifact(&verify_path, &lease)
            .map(|artifact| artifact.manifest == expected_manifest)
    })
    .await;
    if !matches!(verification, Ok(Ok(true))) {
        let _ = fs::remove_dir_all(&temporary_dir).await;
        send_status(
            &mut stream,
            &request,
            node_id,
            session_id,
            key,
            ShardStageStatus::Rejected,
            Some(
                "received shard failed structural, digest, manifest, or lease verification".into(),
            ),
            None,
            None,
        )
        .await?;
        return Ok(());
    }

    if let Err(error) = authorize_request(&request, node_id, session_id, &allocation_book).await {
        let _ = fs::remove_dir_all(&temporary_dir).await;
        send_status(
            &mut stream,
            &request,
            node_id,
            session_id,
            key,
            ShardStageStatus::Rejected,
            Some(format!("allocation lease is no longer active: {error:#}")),
            None,
            None,
        )
        .await?;
        return Ok(());
    }

    let publish_artifact = artifact_path.clone();
    let publish_manifest = manifest_path.clone();
    let source_artifact = temporary_artifact.clone();
    let source_manifest = temporary_manifest.clone();
    let publication = tokio::task::spawn_blocking(move || {
        publish_no_overwrite(
            &source_artifact,
            &source_manifest,
            &publish_artifact,
            &publish_manifest,
        )
    })
    .await;
    let publication = match publication {
        Ok(result) => result,
        Err(error) => Err(error.into()),
    };
    if let Err(error) = publication {
        let _ = fs::remove_dir_all(&temporary_dir).await;
        send_status(
            &mut stream,
            &request,
            node_id,
            session_id,
            key,
            ShardStageStatus::Rejected,
            Some(
                "worker could not publish the verified shard without overwriting an artifact"
                    .into(),
            ),
            None,
            None,
        )
        .await?;
        return Err(error).context("publishing verified GGUF shard");
    }

    fs::remove_dir_all(&temporary_dir).await?;
    send_status(
        &mut stream,
        &request,
        node_id,
        session_id,
        key,
        ShardStageStatus::Complete,
        None,
        Some(request.manifest.shard_file.clone()),
        Some(manifest_file),
    )
    .await
}

async fn authorize_request(
    request: &ShardStageRequest,
    node_id: &str,
    session_id: &str,
    allocation_book: &Arc<Mutex<NodeAllocationBook>>,
) -> Result<()> {
    let target = request
        .lease
        .targets
        .iter()
        .find(|target| target.node_id == request.target_node_id)
        .context("shard target is absent from the allocation lease")?;
    allocation_book
        .lock()
        .await
        .authorize_shard_stage(
            &request.lease.coordinator_node_id,
            node_id,
            session_id,
            &request.lease.lease_id,
            &request.lease.model_sha256,
            target.first_layer,
            target.end_layer_exclusive,
            target.reserved_bytes,
            request.lease.expires_at_unix,
            Instant::now(),
        )
        .map_err(anyhow::Error::msg)
}

async fn path_exists(path: &Path) -> Result<bool> {
    match fs::symlink_metadata(path).await {
        Ok(_) => Ok(true),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error.into()),
    }
}

async fn receive_payload(
    stream: &mut TcpStream,
    output: &mut fs::File,
    request: &ShardStageRequest,
) -> Result<()> {
    let mut remaining = request.shard_bytes;
    let mut buffer = vec![0u8; COPY_BUFFER_BYTES];
    let mut hasher = Sha256::new();
    while remaining > 0 {
        let count = remaining.min(buffer.len() as u64) as usize;
        timeout(IO_IDLE_TIMEOUT, stream.read_exact(&mut buffer[..count]))
            .await
            .context("timed out waiting for GGUF shard bytes")??;
        output.write_all(&buffer[..count]).await?;
        hasher.update(&buffer[..count]);
        remaining -= count as u64;
    }
    output.sync_all().await?;
    if format!("{:x}", hasher.finalize()) != request.shard_sha256 {
        bail!("received shard SHA-256 does not match the signed manifest");
    }
    let metadata = output.metadata().await?;
    if !metadata.is_file() || metadata.len() != request.shard_bytes {
        bail!("received shard file type or byte length is invalid");
    }
    Ok(())
}

/// Remove a crash-left manifest only when it is exactly the manifest expected for
/// this request and the corresponding artifact is still absent. This repairs the
/// manifest-first publication window without accepting or replacing foreign files.
fn recover_orphan_manifest(
    manifest_path: &Path,
    artifact_path: &Path,
    expected: &GgufShardManifest,
) -> Result<bool> {
    match std::fs::symlink_metadata(artifact_path) {
        Ok(_) => return Ok(false),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error).context("checking shard artifact during recovery"),
    }

    let metadata =
        std::fs::symlink_metadata(manifest_path).context("inspecting orphan shard manifest")?;
    if !metadata.file_type().is_file()
        || metadata.len() == 0
        || metadata.len() > shard::MAX_SHARD_MANIFEST_BYTES as u64
    {
        bail!("orphan shard manifest is not a bounded regular file");
    }
    let mut file = shard::open_regular_file_no_follow(manifest_path)?;
    let mut encoded = Vec::with_capacity(metadata.len() as usize);
    file.take((shard::MAX_SHARD_MANIFEST_BYTES + 1) as u64)
        .read_to_end(&mut encoded)?;
    if encoded.len() > shard::MAX_SHARD_MANIFEST_BYTES {
        bail!("orphan shard manifest exceeds its size limit");
    }
    let existing: GgufShardManifest =
        serde_json::from_slice(&encoded).context("decoding orphan shard manifest")?;
    existing.validate()?;
    if &existing != expected {
        bail!("orphan shard manifest does not match this allocation and worker request");
    }

    // Recheck immediately before unlinking. The service serializes uploads per
    // worker process; this also avoids deleting a sidecar if an artifact appeared.
    match std::fs::symlink_metadata(artifact_path) {
        Ok(_) => return Ok(false),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error).context("rechecking shard artifact during recovery"),
    }
    std::fs::remove_file(manifest_path).context("removing verified orphan shard manifest")?;
    Ok(true)
}

fn publish_no_overwrite(
    source_artifact: &Path,
    source_manifest: &Path,
    final_artifact: &Path,
    final_manifest: &Path,
) -> Result<()> {
    std::fs::hard_link(source_manifest, final_manifest)
        .context("publishing shard manifest without overwriting an existing file")?;
    if let Err(error) = std::fs::hard_link(source_artifact, final_artifact) {
        let _ = std::fs::remove_file(final_manifest);
        return Err(error)
            .context("publishing shard artifact without overwriting an existing file");
    }
    Ok(())
}

async fn send_status(
    stream: &mut TcpStream,
    request: &ShardStageRequest,
    node_id: &str,
    session_id: &str,
    key: &[u8],
    status: ShardStageStatus,
    reason: Option<String>,
    artifact_file: Option<String>,
    manifest_file: Option<String>,
) -> Result<()> {
    let mut reply = ShardStageReply {
        version: SHARD_STAGE_PROTOCOL_VERSION,
        coordinator_node_id: request.lease.coordinator_node_id.clone(),
        node_id: node_id.to_owned(),
        session_id: session_id.to_owned(),
        lease_id: request.lease.lease_id.clone(),
        request_id: request.request_id.clone(),
        shard_sha256: request.shard_sha256.clone(),
        shard_bytes: request.shard_bytes,
        status,
        artifact_file,
        manifest_file,
        reason,
        auth_tag: Vec::new(),
    };
    sign_reply(&mut reply, key)?;
    write_frame(stream, &reply, MAX_REPLY_FRAME_BYTES).await
}

pub async fn send_to_worker(
    target: SocketAddr,
    shard_path: &Path,
    lease: &AllocationLeaseRecord,
    manifest: &GgufShardManifest,
    key: &[u8],
) -> Result<ShardStageReply> {
    // Keep one no-follow handle for the complete send. The receiver verifies the
    // digest and reparses the GGUF before publishing it under the lease.
    let source_file = shard::open_regular_file_no_follow(shard_path)?;
    let mut source = fs::File::from_std(source_file);
    let metadata = source.metadata().await?;
    if !metadata.is_file() || metadata.len() != manifest.shard_bytes {
        bail!("local shard must be a regular file matching its manifest byte length");
    }

    let mut request = ShardStageRequest {
        version: SHARD_STAGE_PROTOCOL_VERSION,
        request_id: Uuid::new_v4().to_string(),
        target_node_id: manifest.node_id.clone(),
        target_session_id: manifest.node_session_id.clone(),
        shard_bytes: manifest.shard_bytes,
        shard_sha256: manifest.shard_sha256.clone(),
        lease: lease.clone(),
        manifest: manifest.clone(),
        auth_tag: Vec::new(),
    };
    sign_request(&mut request, key)?;

    let mut stream = timeout(CONNECT_TIMEOUT, TcpStream::connect(target))
        .await
        .context("timed out connecting to worker shard-stage port")??;
    stream.set_nodelay(true)?;
    write_frame(&mut stream, &request, MAX_REQUEST_FRAME_BYTES).await?;

    let ready: ShardStageReply = read_frame(&mut stream, MAX_REPLY_FRAME_BYTES).await?;
    verify_reply_for_request(&ready, &request, key)?;
    match ready.status {
        ShardStageStatus::AlreadyPresent => return Ok(ready),
        ShardStageStatus::Rejected => bail!(
            "worker {} rejected shard staging: {}",
            ready.node_id,
            ready.reason.as_deref().unwrap_or("no reason supplied")
        ),
        ShardStageStatus::Ready => {}
        ShardStageStatus::Complete => {
            bail!("worker returned COMPLETE before receiving shard bytes")
        }
    }

    let mut remaining = request.shard_bytes;
    let mut buffer = vec![0u8; COPY_BUFFER_BYTES];
    let mut hasher = Sha256::new();
    while remaining > 0 {
        let count = remaining.min(buffer.len() as u64) as usize;
        let read = source.read(&mut buffer[..count]).await?;
        if read == 0 {
            bail!("source shard became shorter while staging");
        }
        timeout(IO_IDLE_TIMEOUT, stream.write_all(&buffer[..read]))
            .await
            .context("timed out sending GGUF shard bytes")??;
        hasher.update(&buffer[..read]);
        remaining -= read as u64;
    }
    if format!("{:x}", hasher.finalize()) != request.shard_sha256 {
        bail!("local shard changed after verification; worker must reject mismatched bytes");
    }

    let completed: ShardStageReply = read_frame(&mut stream, MAX_REPLY_FRAME_BYTES).await?;
    verify_reply_for_request(&completed, &request, key)?;
    match completed.status {
        ShardStageStatus::Complete | ShardStageStatus::AlreadyPresent => Ok(completed),
        ShardStageStatus::Rejected => bail!(
            "worker {} rejected shard staging: {}",
            completed.node_id,
            completed.reason.as_deref().unwrap_or("no reason supplied")
        ),
        ShardStageStatus::Ready => bail!("worker did not complete shard staging"),
    }
}

/// Add one serialized sidecar to a batch while enforcing the aggregate metadata limit.
pub fn add_manifest_batch_bytes(
    current_bytes: usize,
    manifest: &GgufShardManifest,
) -> Result<usize> {
    let encoded_bytes = serde_json::to_vec(manifest)
        .context("serializing GGUF shard manifest for batch-size validation")?
        .len();
    let total = current_bytes
        .checked_add(encoded_bytes)
        .context("aggregate shard manifest byte count overflow")?;
    if total > MAX_SHARD_STAGE_BATCH_MANIFEST_BYTES {
        bail!(
            "aggregate GGUF shard manifests exceed the {} MiB staging-batch limit",
            MAX_SHARD_STAGE_BATCH_MANIFEST_BYTES / (1024 * 1024)
        );
    }
    Ok(total)
}

/// Stage worker-specific shard files using a bounded number of concurrent TCP streams.
/// Every manifest is checked against the same saved lease before any network task starts.
pub async fn send_to_workers(
    jobs: Vec<(SocketAddr, PathBuf, GgufShardManifest)>,
    lease: &AllocationLeaseRecord,
    key: &[u8],
    parallelism: usize,
) -> Result<Vec<ShardStageWorkerResult>> {
    if !(1..=MAX_SHARD_STAGE_PARALLELISM).contains(&parallelism) {
        bail!("shard-stage parallelism must be between 1 and {MAX_SHARD_STAGE_PARALLELISM}");
    }
    if jobs.len() > MAX_SHARD_STAGE_TARGETS {
        bail!("shard-stage target count exceeds the safety limit of {MAX_SHARD_STAGE_TARGETS}");
    }
    allocation::validate_lease_record(lease)
        .context("validating allocation lease before shard fan-out")?;
    if lease.expires_at_unix <= allocation::unix_now()? {
        bail!("allocation lease expired before shard staging");
    }
    if jobs.is_empty() {
        return Ok(Vec::new());
    }

    let mut node_ids = HashSet::with_capacity(jobs.len());
    let mut manifest_batch_bytes = 0usize;
    for (address, _, manifest) in &jobs {
        manifest_batch_bytes = add_manifest_batch_bytes(manifest_batch_bytes, manifest)?;
        if address.port() == 0 || address.ip().is_unspecified() {
            bail!("shard-stage target address must have a specified IP and nonzero port");
        }
        if !node_ids.insert(manifest.node_id.clone()) {
            bail!("shard-stage target list contains a duplicate worker node ID");
        }
        // Constructing a request here runs the same complete lease, layer-partition,
        // reservation, session, and manifest checks used by the worker protocol.
        let request = ShardStageRequest {
            version: SHARD_STAGE_PROTOCOL_VERSION,
            request_id: Uuid::new_v4().to_string(),
            target_node_id: manifest.node_id.clone(),
            target_session_id: manifest.node_session_id.clone(),
            shard_bytes: manifest.shard_bytes,
            shard_sha256: manifest.shard_sha256.clone(),
            lease: lease.clone(),
            manifest: manifest.clone(),
            auth_tag: Vec::new(),
        };
        request.validate()?;
    }

    let total = jobs.len();
    let mut pending = jobs.into_iter().enumerate();
    let shared_lease = Arc::new(lease.clone());
    let shared_key: Arc<[u8]> = Arc::<[u8]>::from(key.to_vec());
    let mut tasks: JoinSet<(usize, ShardStageWorkerResult)> = JoinSet::new();

    for _ in 0..parallelism {
        if let Some((index, job)) = pending.next() {
            spawn_shard_stage_worker(
                &mut tasks,
                index,
                job,
                shared_lease.clone(),
                shared_key.clone(),
            );
        }
    }

    let mut completed = Vec::with_capacity(total);
    while let Some(joined) = tasks.join_next().await {
        completed.push(joined.context("joining shard-stage worker transfer task")?);
        if let Some((index, job)) = pending.next() {
            spawn_shard_stage_worker(
                &mut tasks,
                index,
                job,
                shared_lease.clone(),
                shared_key.clone(),
            );
        }
    }

    completed.sort_unstable_by_key(|(index, _)| *index);
    Ok(completed.into_iter().map(|(_, result)| result).collect())
}

fn spawn_shard_stage_worker(
    tasks: &mut JoinSet<(usize, ShardStageWorkerResult)>,
    index: usize,
    job: (SocketAddr, PathBuf, GgufShardManifest),
    lease: Arc<AllocationLeaseRecord>,
    key: Arc<[u8]>,
) {
    tasks.spawn(async move {
        let (address, shard_path, manifest) = job;
        let node_id = manifest.node_id.clone();
        let result = send_to_worker(
            address,
            &shard_path,
            lease.as_ref(),
            &manifest,
            key.as_ref(),
        )
        .await;
        (
            index,
            ShardStageWorkerResult {
                node_id,
                address,
                result,
            },
        )
    });
}

fn verify_reply_for_request(
    reply: &ShardStageReply,
    request: &ShardStageRequest,
    key: &[u8],
) -> Result<()> {
    if !verify_reply(reply, key)? {
        bail!("worker returned an invalid shard-stage response signature");
    }
    if reply.version != SHARD_STAGE_PROTOCOL_VERSION
        || reply.coordinator_node_id != request.lease.coordinator_node_id
        || reply.node_id != request.target_node_id
        || reply.session_id != request.target_session_id
        || reply.lease_id != request.lease.lease_id
        || reply.request_id != request.request_id
        || reply.shard_sha256 != request.shard_sha256
        || reply.shard_bytes != request.shard_bytes
    {
        bail!("worker shard-stage response does not match the authenticated request");
    }
    if matches!(
        reply.status,
        ShardStageStatus::Complete | ShardStageStatus::AlreadyPresent
    ) {
        let expected_manifest = manifest_filename(&request.lease.lease_id, &request.target_node_id);
        if reply.artifact_file.as_deref() != Some(request.manifest.shard_file.as_str())
            || reply.manifest_file.as_deref() != Some(expected_manifest.as_str())
        {
            bail!("worker shard-stage receipt contains unexpected artifact paths");
        }
    }
    Ok(())
}

pub fn sign_request(request: &mut ShardStageRequest, key: &[u8]) -> Result<()> {
    request.auth_tag.clear();
    request.validate()?;
    request.auth_tag = request_mac(request, key)?.finalize().into_bytes().to_vec();
    Ok(())
}

pub fn verify_request(request: &ShardStageRequest, key: &[u8]) -> Result<bool> {
    if request.auth_tag.len() != 32 || request.validate().is_err() {
        return Ok(false);
    }
    Ok(request_mac(request, key)?
        .verify_slice(&request.auth_tag)
        .is_ok())
}

fn request_mac(request: &ShardStageRequest, key: &[u8]) -> Result<HmacSha256> {
    let mut mac = new_mac(key, b"AITP/GGUF_SHARD_STAGE_REQUEST/V1\0")?;
    mac.update(&request.version.to_be_bytes());
    update_blob(&mut mac, request.request_id.as_bytes());
    update_blob(&mut mac, request.target_node_id.as_bytes());
    update_blob(&mut mac, request.target_session_id.as_bytes());
    mac.update(&request.shard_bytes.to_be_bytes());
    update_blob(&mut mac, request.shard_sha256.as_bytes());
    let lease = serde_json::to_vec(&request.lease)?;
    let manifest = serde_json::to_vec(&request.manifest)?;
    update_blob(&mut mac, &lease);
    update_blob(&mut mac, &manifest);
    Ok(mac)
}

pub fn sign_reply(reply: &mut ShardStageReply, key: &[u8]) -> Result<()> {
    reply.auth_tag = reply_mac(reply, key)?.finalize().into_bytes().to_vec();
    Ok(())
}

pub fn verify_reply(reply: &ShardStageReply, key: &[u8]) -> Result<bool> {
    if reply.auth_tag.len() != 32 {
        return Ok(false);
    }
    Ok(reply_mac(reply, key)?.verify_slice(&reply.auth_tag).is_ok())
}

fn reply_mac(reply: &ShardStageReply, key: &[u8]) -> Result<HmacSha256> {
    let mut mac = new_mac(key, b"AITP/GGUF_SHARD_STAGE_REPLY/V1\0")?;
    mac.update(&reply.version.to_be_bytes());
    update_blob(&mut mac, reply.coordinator_node_id.as_bytes());
    update_blob(&mut mac, reply.node_id.as_bytes());
    update_blob(&mut mac, reply.session_id.as_bytes());
    update_blob(&mut mac, reply.lease_id.as_bytes());
    update_blob(&mut mac, reply.request_id.as_bytes());
    update_blob(&mut mac, reply.shard_sha256.as_bytes());
    mac.update(&reply.shard_bytes.to_be_bytes());
    mac.update(&[match reply.status {
        ShardStageStatus::Ready => 1,
        ShardStageStatus::AlreadyPresent => 2,
        ShardStageStatus::Rejected => 3,
        ShardStageStatus::Complete => 4,
    }]);
    update_option_blob(&mut mac, reply.artifact_file.as_deref().map(str::as_bytes));
    update_option_blob(&mut mac, reply.manifest_file.as_deref().map(str::as_bytes));
    update_option_blob(&mut mac, reply.reason.as_deref().map(str::as_bytes));
    Ok(mac)
}

fn new_mac(key: &[u8], domain: &[u8]) -> Result<HmacSha256> {
    if key.len() < 32 {
        bail!("AITP cluster key must contain at least 32 bytes");
    }
    let mut mac =
        HmacSha256::new_from_slice(key).map_err(|_| anyhow::anyhow!("invalid HMAC key"))?;
    mac.update(domain);
    Ok(mac)
}

fn update_blob(mac: &mut HmacSha256, bytes: &[u8]) {
    mac.update(&(bytes.len() as u64).to_be_bytes());
    mac.update(bytes);
}

fn update_option_blob(mac: &mut HmacSha256, bytes: Option<&[u8]>) {
    match bytes {
        Some(bytes) => {
            mac.update(&[1]);
            update_blob(mac, bytes);
        }
        None => mac.update(&[0]),
    }
}

async fn write_frame<T: Serialize>(
    stream: &mut TcpStream,
    value: &T,
    maximum: usize,
) -> Result<()> {
    let encoded = serde_json::to_vec(value)?;
    if encoded.is_empty() || encoded.len() > maximum {
        bail!("shard-stage control frame exceeds the configured size limit");
    }
    let length = u32::try_from(encoded.len()).context("shard-stage frame is too large")?;
    timeout(IO_IDLE_TIMEOUT, stream.write_all(&length.to_be_bytes()))
        .await
        .context("timed out writing shard-stage frame length")??;
    timeout(IO_IDLE_TIMEOUT, stream.write_all(&encoded))
        .await
        .context("timed out writing shard-stage frame")??;
    stream.flush().await?;
    Ok(())
}

async fn read_frame<T: for<'de> Deserialize<'de>>(
    stream: &mut TcpStream,
    maximum: usize,
) -> Result<T> {
    let mut length = [0u8; 4];
    timeout(IO_IDLE_TIMEOUT, stream.read_exact(&mut length))
        .await
        .context("timed out waiting for shard-stage frame length")??;
    let length = u32::from_be_bytes(length) as usize;
    if length == 0 || length > maximum {
        bail!("shard-stage frame length is invalid");
    }
    let mut encoded = vec![0u8; length];
    timeout(IO_IDLE_TIMEOUT, stream.read_exact(&mut encoded))
        .await
        .context("timed out waiting for shard-stage frame payload")??;
    Ok(serde_json::from_slice(&encoded).context("parsing shard-stage frame")?)
}

fn parse_layer_index(name: &str) -> Result<Option<u64>> {
    let Some(rest) = name.strip_prefix("blk.") else {
        return Ok(None);
    };
    let (index, suffix) = rest
        .split_once('.')
        .context("malformed transformer tensor name in shard manifest")?;
    if index.is_empty() || suffix.is_empty() {
        bail!("malformed transformer tensor name in shard manifest");
    }
    Ok(Some(
        index.parse().context("invalid transformer layer index")?,
    ))
}

fn valid_uuid(value: &str) -> bool {
    Uuid::parse_str(value).is_ok()
}

fn is_lower_hex_digest(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_request() -> ShardStageRequest {
        let coordinator = "00000000-0000-4000-8000-000000000001";
        let node = "00000000-0000-4000-8000-000000000002";
        let session = "00000000-0000-4000-8000-000000000003";
        let lease_id = "00000000-0000-4000-8000-000000000004";
        let now = allocation::unix_now().unwrap();
        let lease = AllocationLeaseRecord {
            schema_version: 1,
            lease_id: lease_id.into(),
            coordinator_node_id: coordinator.into(),
            model_filename: "model.gguf".into(),
            model_sha256: "a".repeat(64),
            created_at_unix: now,
            expires_at_unix: now + 120,
            targets: vec![allocation::AllocationLeaseTarget {
                node_id: node.into(),
                node_session_id: session.into(),
                address: "127.0.0.1:9001".into(),
                first_layer: Some(0),
                end_layer_exclusive: Some(2),
                reserved_bytes: 8,
            }],
        };
        let manifest = GgufShardManifest {
            schema_version: 1,
            artifact_kind: "aitp_gguf_layer_shard".into(),
            lease_id: lease_id.into(),
            coordinator_node_id: coordinator.into(),
            node_id: node.into(),
            node_session_id: session.into(),
            lease_expires_at_unix: now + 120,
            source_model_filename: "model.gguf".into(),
            source_model_sha256: "a".repeat(64),
            source_model_bytes: 1024,
            architecture: Some("llama".into()),
            gguf_version: 3,
            alignment: 32,
            model_layer_count: 2,
            first_layer: Some(0),
            end_layer_exclusive: Some(2),
            includes_non_layer_tensors: false,
            tensor_count: 2,
            tensor_records: vec![
                shard::ShardTensorRecord {
                    name: "blk.0.attn_q.weight".into(),
                    ggml_type_id: 0,
                    dimensions: vec![1],
                    source_file_offset: 128,
                    shard_relative_offset: 0,
                    byte_len: 4,
                },
                shard::ShardTensorRecord {
                    name: "blk.1.attn_q.weight".into(),
                    ggml_type_id: 0,
                    dimensions: vec![1],
                    source_file_offset: 160,
                    shard_relative_offset: 32,
                    byte_len: 4,
                },
            ],
            shard_file: format!("aitp-shard-{lease_id}-{node}.gguf"),
            shard_bytes: 512,
            shard_sha256: "b".repeat(64),
            generated_at_unix: now,
        };
        ShardStageRequest {
            version: SHARD_STAGE_PROTOCOL_VERSION,
            request_id: "00000000-0000-4000-8000-000000000005".into(),
            target_node_id: node.into(),
            target_session_id: session.into(),
            shard_bytes: manifest.shard_bytes,
            shard_sha256: manifest.shard_sha256.clone(),
            lease,
            manifest,
            auth_tag: Vec::new(),
        }
    }

    #[test]
    fn orphan_manifest_recovery_removes_only_the_exact_sidecar() {
        let request = sample_request();
        let root = std::env::temp_dir().join(format!("aitp-orphan-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        let manifest_path = root.join("manifest.json");
        let artifact_path = root.join(&request.manifest.shard_file);
        std::fs::write(
            &manifest_path,
            serde_json::to_vec_pretty(&request.manifest).unwrap(),
        )
        .unwrap();

        assert!(
            recover_orphan_manifest(&manifest_path, &artifact_path, &request.manifest).unwrap()
        );
        assert!(!manifest_path.exists());
        assert!(!artifact_path.exists());

        let mut mismatched = request.manifest.clone();
        mismatched.shard_sha256 = "c".repeat(64);
        std::fs::write(
            &manifest_path,
            serde_json::to_vec_pretty(&mismatched).unwrap(),
        )
        .unwrap();
        assert!(
            recover_orphan_manifest(&manifest_path, &artifact_path, &request.manifest).is_err()
        );
        assert!(manifest_path.exists());

        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn orphan_manifest_recovery_refuses_an_artifact_or_symlink() {
        let request = sample_request();
        let root = std::env::temp_dir().join(format!("aitp-orphan-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        let manifest_path = root.join("manifest.json");
        let artifact_path = root.join(&request.manifest.shard_file);
        std::fs::write(
            &manifest_path,
            serde_json::to_vec_pretty(&request.manifest).unwrap(),
        )
        .unwrap();
        std::fs::write(&artifact_path, b"present").unwrap();

        assert!(
            !recover_orphan_manifest(&manifest_path, &artifact_path, &request.manifest).unwrap()
        );
        assert!(manifest_path.exists());

        std::fs::remove_file(&artifact_path).unwrap();
        std::fs::remove_file(&manifest_path).unwrap();
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn shard_manifest_batch_metadata_has_an_aggregate_size_limit() {
        let manifest = sample_request().manifest;
        let first_size = add_manifest_batch_bytes(0, &manifest).unwrap();
        assert!(first_size > 0);
        assert!(first_size <= MAX_SHARD_STAGE_BATCH_MANIFEST_BYTES);
        assert!(add_manifest_batch_bytes(MAX_SHARD_STAGE_BATCH_MANIFEST_BYTES, &manifest).is_err());
    }

    #[tokio::test]
    async fn shard_stage_fanout_rejects_invalid_limits_and_duplicate_workers() {
        let request = sample_request();
        let address = "127.0.0.1:9005".parse().unwrap();
        let job = (
            address,
            PathBuf::from("unused.gguf"),
            request.manifest.clone(),
        );
        let key = [0x5a; 32];

        assert!(send_to_workers(vec![job.clone()], &request.lease, &key, 0,)
            .await
            .is_err());
        assert!(send_to_workers(
            vec![job.clone()],
            &request.lease,
            &key,
            MAX_SHARD_STAGE_PARALLELISM + 1,
        )
        .await
        .is_err());
        assert!(
            send_to_workers(vec![job.clone(), job], &request.lease, &key, 2,)
                .await
                .is_err()
        );
        assert!(send_to_workers(Vec::new(), &request.lease, &key, 1,)
            .await
            .unwrap()
            .is_empty());
    }

    #[tokio::test]
    async fn bounded_shard_fanout_transfers_and_verifies_a_worker_receipt() -> Result<()> {
        let mut request = sample_request();
        let key = vec![0x5a; 32];
        let payload = vec![0x6d; 1024 * 1024 + 29];
        request.manifest.shard_bytes = payload.len() as u64;
        request.manifest.shard_sha256 = format!("{:x}", Sha256::digest(&payload));
        request.shard_bytes = request.manifest.shard_bytes;
        request.shard_sha256 = request.manifest.shard_sha256.clone();

        let root = std::env::temp_dir().join(format!("aitp-shard-fanout-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&root)?;
        let shard_path = root.join(&request.manifest.shard_file);
        std::fs::write(&shard_path, &payload)?;

        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let address = listener.local_addr()?;
        let server_key = key.clone();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await?;
            let received: ShardStageRequest =
                read_frame(&mut stream, MAX_REQUEST_FRAME_BYTES).await?;
            assert!(verify_request(&received, &server_key)?);
            send_status(
                &mut stream,
                &received,
                &received.target_node_id,
                &received.target_session_id,
                &server_key,
                ShardStageStatus::Ready,
                None,
                None,
                None,
            )
            .await?;

            let mut bytes = vec![0u8; received.shard_bytes as usize];
            stream.read_exact(&mut bytes).await?;
            assert_eq!(
                format!("{:x}", Sha256::digest(&bytes)),
                received.shard_sha256
            );

            send_status(
                &mut stream,
                &received,
                &received.target_node_id,
                &received.target_session_id,
                &server_key,
                ShardStageStatus::Complete,
                None,
                Some(received.manifest.shard_file.clone()),
                Some(manifest_filename(
                    &received.lease.lease_id,
                    &received.target_node_id,
                )),
            )
            .await?;
            Ok::<(), anyhow::Error>(())
        });

        let results = send_to_workers(
            vec![(address, shard_path.clone(), request.manifest.clone())],
            &request.lease,
            &key,
            1,
        )
        .await?;
        server.await??;
        assert_eq!(results.len(), 1);
        let reply = results.into_iter().next().unwrap().result?;
        assert_eq!(reply.status, ShardStageStatus::Complete);
        assert_eq!(reply.node_id, request.target_node_id);
        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn shard_stage_request_is_bound_to_lease_manifest_and_worker_session() {
        let mut request = sample_request();
        request.validate().unwrap();
        let key = [0x5a; 32];
        sign_request(&mut request, &key).unwrap();
        assert!(verify_request(&request, &key).unwrap());

        let mut changed_digest = request.clone();
        changed_digest.manifest.shard_sha256 = "c".repeat(64);
        assert!(!verify_request(&changed_digest, &key).unwrap());

        let mut changed_reservation = request.clone();
        changed_reservation.lease.targets[0].reserved_bytes += 1;
        assert!(!verify_request(&changed_reservation, &key).unwrap());

        let mut changed_session = request;
        changed_session.manifest.node_session_id = "00000000-0000-4000-8000-000000000099".into();
        assert!(!verify_request(&changed_session, &key).unwrap());
    }

    #[test]
    fn shard_stage_rejects_invalid_frame_metadata_and_expired_lease() {
        let mut request = sample_request();
        request.shard_bytes = MAX_SHARD_BYTES + 1;
        assert!(request.validate().is_err());

        let mut expired = sample_request();
        expired.lease.expires_at_unix = allocation::unix_now().unwrap().saturating_sub(1);
        expired.manifest.lease_expires_at_unix = expired.lease.expires_at_unix;
        assert!(expired.validate().is_err());
    }
}
