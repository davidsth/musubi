//! Bounded-memory construction of lease-specific GGUF layer shards.
//!
//! Each shard is a valid GGUF container with the source metadata preserved
//! byte-for-byte and only the tensors assigned to one worker. It is a partial
//! model artifact, not a standalone model that stock llama.cpp can execute.
//! Runtime assembly and authenticated shard staging are separate milestones.

use crate::{
    allocation::{AllocationLeaseRecord, AllocationLeaseTarget, MAX_LEASE_TTL_SECS},
    gguf::{self, GgufModelSummary, GgufTensorInfo, MAX_TENSOR_DIMS, MAX_TENSOR_NAME_BYTES},
};
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    fs::{self, File, OpenOptions},
    io::{BufReader, Read, Seek, SeekFrom, Write},
    net::SocketAddr,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};
use uuid::Uuid;

const GGUF_HEADER_BYTES: u64 = 24;
const COPY_BUFFER_BYTES: usize = 1024 * 1024;
const MAX_SHARD_TARGETS: usize = 256;
pub(crate) const MAX_SHARD_MANIFEST_BYTES: usize = 32 * 1024 * 1024;
const ARTIFACT_KIND: &str = "aitp_gguf_layer_shard";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ShardTensorRecord {
    pub name: String,
    pub ggml_type_id: u32,
    pub dimensions: Vec<u64>,
    pub source_file_offset: u64,
    pub shard_relative_offset: u64,
    pub byte_len: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GgufShardManifest {
    pub schema_version: u8,
    pub artifact_kind: String,
    pub lease_id: String,
    pub coordinator_node_id: String,
    pub node_id: String,
    pub node_session_id: String,
    pub lease_expires_at_unix: u64,
    pub source_model_filename: String,
    pub source_model_sha256: String,
    pub source_model_bytes: u64,
    pub architecture: Option<String>,
    pub gguf_version: u32,
    pub alignment: u32,
    pub model_layer_count: u64,
    pub first_layer: Option<u64>,
    pub end_layer_exclusive: Option<u64>,
    pub includes_non_layer_tensors: bool,
    pub tensor_count: u64,
    pub tensor_records: Vec<ShardTensorRecord>,
    pub shard_file: String,
    pub shard_bytes: u64,
    pub shard_sha256: String,
    pub generated_at_unix: u64,
}

impl GgufShardManifest {
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != 1
            || self.artifact_kind != ARTIFACT_KIND
            || !valid_uuid(&self.lease_id)
            || !valid_uuid(&self.coordinator_node_id)
            || !valid_uuid(&self.node_id)
            || !valid_uuid(&self.node_session_id)
            || !is_safe_basename(&self.source_model_filename)
            || !is_lower_hex_digest(&self.source_model_sha256)
            || !is_lower_hex_digest(&self.shard_sha256)
            || !is_safe_basename(&self.shard_file)
            || self.source_model_bytes == 0
            || self.shard_bytes == 0
            || self.generated_at_unix == 0
            || self.generated_at_unix > self.lease_expires_at_unix
            || self.tensor_count == 0
            || self.tensor_count != self.tensor_records.len() as u64
            || self.model_layer_count == 0
            || self.model_layer_count > 4096
            || !(8..=gguf::MAX_ALIGNMENT).contains(&self.alignment)
            || self.alignment % 8 != 0
            || !matches!(self.gguf_version, 2 | 3)
        {
            bail!("GGUF shard manifest contains invalid metadata");
        }

        match (self.first_layer, self.end_layer_exclusive) {
            (Some(start), Some(end)) if start < end && end <= self.model_layer_count => {}
            (None, None) if self.includes_non_layer_tensors => {}
            _ => bail!("GGUF shard manifest contains an invalid layer range"),
        }

        let mut names = HashSet::with_capacity(self.tensor_records.len());
        let mut ranges = Vec::with_capacity(self.tensor_records.len());
        for tensor in &self.tensor_records {
            if tensor.name.is_empty()
                || tensor.name.len() as u64 > MAX_TENSOR_NAME_BYTES
                || tensor.dimensions.is_empty()
                || tensor.dimensions.len() > MAX_TENSOR_DIMS as usize
                || tensor.byte_len == 0
                || tensor.shard_relative_offset % u64::from(self.alignment) != 0
                || !names.insert(tensor.name.as_str())
            {
                bail!("GGUF shard manifest contains an invalid or duplicate tensor");
            }
            let source_end = tensor
                .source_file_offset
                .checked_add(tensor.byte_len)
                .context("GGUF shard source tensor range overflow")?;
            let shard_end = tensor
                .shard_relative_offset
                .checked_add(tensor.byte_len)
                .context("GGUF shard tensor range overflow")?;
            if source_end > self.source_model_bytes {
                bail!("GGUF shard manifest references bytes beyond the source model");
            }
            ranges.push((tensor.shard_relative_offset, shard_end));
        }

        ranges.sort_unstable_by_key(|range| range.0);
        for pair in ranges.windows(2) {
            if pair[1].0 < pair[0].1 {
                bail!("GGUF shard manifest contains overlapping tensor ranges");
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct GgufShardArtifact {
    pub manifest: GgufShardManifest,
    pub shard_path: PathBuf,
    pub manifest_path: PathBuf,
}

struct ShardSelection<'a> {
    target: &'a AllocationLeaseTarget,
    tensors: Vec<&'a GgufTensorInfo>,
    includes_non_layer_tensors: bool,
}

struct PendingShard {
    temporary_path: PathBuf,
    final_path: PathBuf,
    manifest: GgufShardManifest,
    manifest_path: PathBuf,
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

fn is_safe_basename(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 255
        && Path::new(value).file_name().and_then(|name| name.to_str()) == Some(value)
        && !value.bytes().any(|byte| byte == b'/' || byte == b'\\')
        && value != "."
        && value != ".."
}

fn unix_now() -> Result<u64> {
    Ok(SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .context("system clock is before the Unix epoch")?
        .as_secs())
}

fn align_up(value: u64, alignment: u32) -> Result<u64> {
    let alignment = u64::from(alignment);
    if alignment == 0 {
        bail!("GGUF alignment cannot be zero");
    }
    let remainder = value % alignment;
    if remainder == 0 {
        Ok(value)
    } else {
        value
            .checked_add(alignment - remainder)
            .context("GGUF alignment calculation overflow")
    }
}

fn parse_block_layer(name: &str) -> Result<Option<usize>> {
    let Some(rest) = name.strip_prefix("blk.") else {
        return Ok(None);
    };
    let (index, suffix) = rest
        .split_once('.')
        .with_context(|| format!("malformed GGUF transformer tensor name '{name}'"))?;
    if index.is_empty() || suffix.is_empty() {
        bail!("malformed GGUF transformer tensor name '{name}'");
    }
    let index = index
        .parse::<usize>()
        .with_context(|| format!("invalid GGUF transformer layer index in '{name}'"))?;
    Ok(Some(index))
}

fn validate_and_select<'a>(
    model: &'a GgufModelSummary,
    record: &'a AllocationLeaseRecord,
) -> Result<Vec<ShardSelection<'a>>> {
    if record.schema_version != 1
        || !valid_uuid(&record.lease_id)
        || !valid_uuid(&record.coordinator_node_id)
        || !is_safe_basename(&record.model_filename)
        || !is_lower_hex_digest(&record.model_sha256)
        || record.expires_at_unix <= record.created_at_unix
        || record.expires_at_unix - record.created_at_unix > MAX_LEASE_TTL_SECS
        || record.expires_at_unix <= unix_now()?
        || record.targets.is_empty()
        || record.targets.len() > MAX_SHARD_TARGETS
    {
        bail!("allocation lease record is invalid, expired, or unsupported for sharding");
    }
    if record.model_filename != model.filename || record.model_filename.is_empty() {
        bail!("allocation lease model filename does not match the opened GGUF file");
    }
    if model.tensor_count != model.tensors.len() as u64 {
        bail!("GGUF tensor count does not match its parsed tensor table");
    }
    if model.unsupported_tensor_count != 0 {
        bail!(
            "GGUF contains {} tensors with unknown storage sizes; refusing incomplete shards",
            model.unsupported_tensor_count
        );
    }

    let layer_count = model
        .layer_count
        .context("GGUF model does not declare its transformer layer count")?;
    if layer_count == 0 || layer_count > 4096 {
        bail!("GGUF transformer layer count must be between 1 and 4096");
    }

    let mut layers: Vec<Vec<&GgufTensorInfo>> = vec![Vec::new(); layer_count as usize];
    let mut non_layer_tensors = Vec::new();
    let mut total_tensor_bytes = 0u64;
    let mut non_layer_bytes = 0u64;

    for tensor in &model.tensors {
        let byte_len = tensor
            .byte_len
            .with_context(|| format!("tensor '{}' has no verified byte length", tensor.name))?;
        if byte_len == 0 {
            bail!("tensor '{}' has zero storage bytes", tensor.name);
        }
        let source_end = tensor
            .file_offset
            .checked_add(byte_len)
            .context("GGUF tensor source range overflow")?;
        if tensor.file_offset < model.data_offset || source_end > model.file_bytes {
            bail!("tensor '{}' has an invalid source file range", tensor.name);
        }
        total_tensor_bytes = total_tensor_bytes
            .checked_add(byte_len)
            .context("GGUF tensor byte total overflow")?;

        match parse_block_layer(&tensor.name)? {
            Some(index) => {
                if index >= layers.len() {
                    bail!(
                        "tensor '{}' refers to layer {}, outside the declared layer count {}",
                        tensor.name,
                        index,
                        layer_count
                    );
                }
                layers[index].push(tensor);
            }
            None => {
                non_layer_bytes = non_layer_bytes
                    .checked_add(byte_len)
                    .context("GGUF non-layer tensor byte total overflow")?;
                non_layer_tensors.push(tensor);
            }
        }
    }

    if total_tensor_bytes != model.known_tensor_bytes
        || total_tensor_bytes == 0
        || model.tensors.is_empty()
    {
        bail!("GGUF tensor table does not account for the complete known tensor byte total");
    }
    for (index, tensors) in layers.iter().enumerate() {
        if tensors.is_empty() {
            bail!("GGUF transformer layer {index} has no recognized tensors");
        }
    }

    let mut node_ids = HashSet::with_capacity(record.targets.len());
    let mut ranges = Vec::new();
    for (index, target) in record.targets.iter().enumerate() {
        let address: SocketAddr = target
            .address
            .parse()
            .with_context(|| format!("invalid worker address for node {}", target.node_id))?;
        if !valid_uuid(&target.node_id)
            || !valid_uuid(&target.node_session_id)
            || address.port() == 0
            || address.ip().is_unspecified()
            || !node_ids.insert(target.node_id.as_str())
            || target.reserved_bytes == 0
        {
            bail!("allocation lease contains an invalid or duplicate worker target");
        }
        match (target.first_layer, target.end_layer_exclusive) {
            (Some(start), Some(end)) if start < end && end <= layer_count => {
                ranges.push((start, end, index));
            }
            (None, None) => {}
            _ => bail!("allocation lease contains an invalid worker layer range"),
        }
    }

    ranges.sort_unstable_by_key(|range| range.0);
    let mut next_layer = 0u64;
    for (start, end, _) in &ranges {
        if *start != next_layer {
            bail!("allocation lease has overlapping or missing transformer layer ranges");
        }
        next_layer = *end;
    }
    if next_layer != layer_count {
        bail!("allocation lease does not assign every transformer layer");
    }

    let mut selections: Vec<Vec<&GgufTensorInfo>> =
        (0..record.targets.len()).map(|_| Vec::new()).collect();
    let mut layer_bytes_by_target = vec![0u64; record.targets.len()];
    for (target_index, target) in record.targets.iter().enumerate() {
        if let (Some(start), Some(end)) = (target.first_layer, target.end_layer_exclusive) {
            for index in start..end {
                for tensor in &layers[index as usize] {
                    let byte_len = tensor
                        .byte_len
                        .context("missing verified tensor byte length")?;
                    layer_bytes_by_target[target_index] = layer_bytes_by_target[target_index]
                        .checked_add(byte_len)
                        .context("worker layer byte total overflow")?;
                    selections[target_index].push(tensor);
                }
            }
        }
    }

    let mut non_layer_owner = None;
    for (index, target) in record.targets.iter().enumerate() {
        let remainder = target
            .reserved_bytes
            .checked_sub(layer_bytes_by_target[index])
            .with_context(|| {
                format!(
                    "worker {} reservation is smaller than its layer tensors",
                    target.node_id
                )
            })?;
        if remainder > 0 {
            if remainder != non_layer_bytes || non_layer_owner.replace(index).is_some() {
                bail!("allocation lease does not assign all non-layer tensors exactly once");
            }
        }
    }
    if (non_layer_bytes > 0) != non_layer_owner.is_some() {
        bail!("allocation lease is missing its non-layer tensor owner");
    }
    if let Some(owner) = non_layer_owner {
        selections[owner].extend(non_layer_tensors.iter().copied());
    }

    let mut assigned_tensor_count = 0u64;
    let mut assigned_bytes = 0u128;
    let mut result = Vec::with_capacity(record.targets.len());
    for (index, target) in record.targets.iter().enumerate() {
        let mut selected = std::mem::take(&mut selections[index]);
        selected.sort_unstable_by_key(|tensor| tensor.file_offset);
        let selected_bytes = selected.iter().try_fold(0u64, |total, tensor| {
            total
                .checked_add(
                    tensor
                        .byte_len
                        .context("missing selected tensor byte length")?,
                )
                .context("worker selected tensor byte total overflow")
        })?;
        if selected.is_empty() || selected_bytes != target.reserved_bytes {
            bail!(
                "worker {} selected tensor bytes ({selected_bytes}) do not match its reservation ({})",
                target.node_id,
                target.reserved_bytes
            );
        }
        assigned_tensor_count = assigned_tensor_count
            .checked_add(selected.len() as u64)
            .context("assigned tensor count overflow")?;
        assigned_bytes += selected_bytes as u128;
        result.push(ShardSelection {
            target,
            tensors: selected,
            includes_non_layer_tensors: non_layer_owner == Some(index),
        });
    }

    if assigned_tensor_count != model.tensor_count || assigned_bytes != total_tensor_bytes as u128 {
        bail!("allocation lease does not account for every GGUF tensor exactly once");
    }
    Ok(result)
}

fn ensure_real_directory(path: &Path) -> Result<()> {
    fs::create_dir_all(path)
        .with_context(|| format!("creating shard output directory {}", path.display()))?;
    let metadata = fs::symlink_metadata(path)
        .with_context(|| format!("inspecting shard output directory {}", path.display()))?;
    if metadata.file_type().is_symlink() || !metadata.is_dir() {
        bail!("shard output path must be a real directory, not a symbolic link");
    }
    Ok(())
}

pub(crate) fn open_regular_file_no_follow(path: &Path) -> Result<File> {
    let path_metadata = fs::symlink_metadata(path)
        .with_context(|| format!("inspecting file {}", path.display()))?;
    if !path_metadata.file_type().is_file() {
        bail!(
            "refusing non-regular file or symbolic link: {}",
            path.display()
        );
    }

    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
        options.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
    }

    let file = options
        .open(path)
        .with_context(|| format!("opening file {}", path.display()))?;
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        bail!("opened path is not a regular file: {}", path.display());
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
        if metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
            bail!("refusing Windows reparse-point file: {}", path.display());
        }
    }
    Ok(file)
}

fn hash_open_file(file: &mut File, expected_bytes: u64) -> Result<String> {
    if file.metadata()?.len() != expected_bytes {
        bail!("opened file does not match the expected byte length");
    }
    file.seek(SeekFrom::Start(0))?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; COPY_BUFFER_BYTES];
    let mut remaining = expected_bytes;
    while remaining > 0 {
        let capacity = remaining.min(buffer.len() as u64) as usize;
        let count = file.read(&mut buffer[..capacity])?;
        if count == 0 {
            bail!("file became shorter while computing SHA-256");
        }
        hasher.update(&buffer[..count]);
        remaining -= count as u64;
    }
    let mut extra = [0u8; 1];
    if file.read(&mut extra)? != 0 || file.metadata()?.len() != expected_bytes {
        bail!("file changed length while computing SHA-256");
    }
    file.seek(SeekFrom::Start(0))?;
    Ok(format!("{:x}", hasher.finalize()))
}

fn write_and_hash<W: Write>(writer: &mut W, hasher: &mut Sha256, bytes: &[u8]) -> Result<()> {
    writer.write_all(bytes)?;
    hasher.update(bytes);
    Ok(())
}

fn write_zeros<W: Write>(writer: &mut W, hasher: &mut Sha256, mut count: u64) -> Result<()> {
    const ZEROES: [u8; 4096] = [0; 4096];
    while count > 0 {
        let length = count.min(ZEROES.len() as u64) as usize;
        write_and_hash(writer, hasher, &ZEROES[..length])?;
        count -= length as u64;
    }
    Ok(())
}

fn copy_source_range(
    source: &mut File,
    output: &mut File,
    hasher: &mut Sha256,
    source_offset: u64,
    byte_len: u64,
    buffer: &mut [u8],
) -> Result<()> {
    source.seek(SeekFrom::Start(source_offset))?;
    let mut remaining = byte_len;
    while remaining > 0 {
        let capacity = remaining.min(buffer.len() as u64) as usize;
        let count = source.read(&mut buffer[..capacity])?;
        if count == 0 {
            bail!("source GGUF tensor range became shorter while writing a shard");
        }
        write_and_hash(output, hasher, &buffer[..count])?;
        remaining -= count as u64;
    }
    Ok(())
}

fn put_u32(bytes: &mut Vec<u8>, value: u32) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

fn put_u64(bytes: &mut Vec<u8>, value: u64) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

fn put_string(bytes: &mut Vec<u8>, value: &str) {
    put_u64(bytes, value.len() as u64);
    bytes.extend_from_slice(value.as_bytes());
}

fn write_shard_temp(
    source: &mut File,
    model: &GgufModelSummary,
    record: &AllocationLeaseRecord,
    selection: &ShardSelection<'_>,
    output_dir: &Path,
) -> Result<PendingShard> {
    let target = selection.target;
    let temporary_path = output_dir.join(format!(".aitp-shard-{}.tmp", Uuid::new_v4()));
    // Use full UUIDs: independently generated node IDs commonly share the
    // same leading bytes, so prefixes are not a safe artifact identity.
    let final_name = format!("aitp-shard-{}-{}.gguf", record.lease_id, target.node_id);
    let final_path = output_dir.join(&final_name);
    let manifest_path = output_dir.join(format!(
        "aitp-shard-{}-{}.json",
        record.lease_id, target.node_id
    ));

    let mut output = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&temporary_path)
        .with_context(|| format!("creating temporary shard {}", temporary_path.display()))?;

    let write_result = (|| -> Result<(u64, String, Vec<ShardTensorRecord>)> {
        if model.metadata_end < GGUF_HEADER_BYTES || model.metadata_end > model.file_bytes {
            bail!("GGUF parser returned an invalid metadata-section boundary");
        }
        if selection.tensors.is_empty() {
            bail!("worker has no tensors assigned for this shard");
        }

        let mut descriptor_bytes = Vec::new();
        let mut relative_offsets = Vec::with_capacity(selection.tensors.len());
        let mut next_relative_offset = 0u64;
        for tensor in &selection.tensors {
            let byte_len = tensor
                .byte_len
                .context("selected GGUF tensor has no verified byte length")?;
            let relative_offset = align_up(next_relative_offset, model.alignment)?;
            relative_offsets.push(relative_offset);
            put_string(&mut descriptor_bytes, &tensor.name);
            put_u32(&mut descriptor_bytes, tensor.dimensions.len() as u32);
            for dimension in &tensor.dimensions {
                put_u64(&mut descriptor_bytes, *dimension);
            }
            put_u32(&mut descriptor_bytes, tensor.ggml_type_id);
            put_u64(&mut descriptor_bytes, relative_offset);
            next_relative_offset = relative_offset
                .checked_add(byte_len)
                .context("shard tensor-data length overflow")?;
        }

        let descriptor_end = model
            .metadata_end
            .checked_add(descriptor_bytes.len() as u64)
            .context("shard tensor descriptor section overflow")?;
        let data_offset = align_up(descriptor_end, model.alignment)?;

        let mut hasher = Sha256::new();
        write_and_hash(&mut output, &mut hasher, b"GGUF")?;
        write_and_hash(&mut output, &mut hasher, &model.version.to_le_bytes())?;
        write_and_hash(
            &mut output,
            &mut hasher,
            &(selection.tensors.len() as u64).to_le_bytes(),
        )?;
        write_and_hash(
            &mut output,
            &mut hasher,
            &model.metadata_count.to_le_bytes(),
        )?;

        // Copy the raw metadata block intact so skipped tokenizer arrays and
        // metadata types remain exactly as they appeared in the source model.
        let mut buffer = vec![0u8; COPY_BUFFER_BYTES];
        copy_source_range(
            source,
            &mut output,
            &mut hasher,
            GGUF_HEADER_BYTES,
            model.metadata_end - GGUF_HEADER_BYTES,
            &mut buffer,
        )?;
        write_and_hash(&mut output, &mut hasher, &descriptor_bytes)?;

        let descriptor_position = output.stream_position()?;
        if descriptor_position > data_offset {
            bail!("generated GGUF descriptors exceed their aligned data offset");
        }
        write_zeros(&mut output, &mut hasher, data_offset - descriptor_position)?;

        let mut tensor_records = Vec::with_capacity(selection.tensors.len());
        for (tensor, relative_offset) in selection.tensors.iter().zip(relative_offsets) {
            let expected_position = data_offset
                .checked_add(relative_offset)
                .context("shard tensor absolute offset overflow")?;
            let current_position = output.stream_position()?;
            if current_position > expected_position {
                bail!("generated GGUF tensor offsets are not monotonic");
            }
            write_zeros(
                &mut output,
                &mut hasher,
                expected_position - current_position,
            )?;

            let byte_len = tensor
                .byte_len
                .context("selected GGUF tensor has no verified byte length")?;
            copy_source_range(
                source,
                &mut output,
                &mut hasher,
                tensor.file_offset,
                byte_len,
                &mut buffer,
            )?;
            tensor_records.push(ShardTensorRecord {
                name: tensor.name.clone(),
                ggml_type_id: tensor.ggml_type_id,
                dimensions: tensor.dimensions.clone(),
                source_file_offset: tensor.file_offset,
                shard_relative_offset: relative_offset,
                byte_len,
            });
        }

        output.flush()?;
        output.sync_all()?;
        let shard_bytes = output.metadata()?.len();
        let shard_sha256 = format!("{:x}", hasher.finalize());

        output.seek(SeekFrom::Start(0))?;
        let mut verify_reader = BufReader::new(output);
        let verified = gguf::parse_reader(&mut verify_reader, shard_bytes, final_name.clone())
            .context("validating generated GGUF shard")?;
        if verified.tensors.len() != selection.tensors.len()
            || verified.metadata_count != model.metadata_count
            || verified.alignment != model.alignment
            || verified.version != model.version
        {
            bail!("generated GGUF shard does not match its expected tensor table");
        }
        for (actual, expected) in verified.tensors.iter().zip(&selection.tensors) {
            if actual.name != expected.name
                || actual.ggml_type_id != expected.ggml_type_id
                || actual.dimensions != expected.dimensions
                || actual.byte_len != expected.byte_len
            {
                bail!("generated GGUF shard contains an unexpected tensor descriptor");
            }
        }

        Ok((shard_bytes, shard_sha256, tensor_records))
    })();

    let (shard_bytes, shard_sha256, tensor_records) = match write_result {
        Ok(result) => result,
        Err(error) => {
            let _ = fs::remove_file(&temporary_path);
            return Err(error);
        }
    };

    let manifest = GgufShardManifest {
        schema_version: 1,
        artifact_kind: ARTIFACT_KIND.to_owned(),
        lease_id: record.lease_id.clone(),
        coordinator_node_id: record.coordinator_node_id.clone(),
        node_id: target.node_id.clone(),
        node_session_id: target.node_session_id.clone(),
        lease_expires_at_unix: record.expires_at_unix,
        source_model_filename: record.model_filename.clone(),
        source_model_sha256: record.model_sha256.clone(),
        source_model_bytes: model.file_bytes,
        architecture: model.architecture.clone(),
        gguf_version: model.version,
        alignment: model.alignment,
        model_layer_count: model.layer_count.unwrap_or(0),
        first_layer: target.first_layer,
        end_layer_exclusive: target.end_layer_exclusive,
        includes_non_layer_tensors: selection.includes_non_layer_tensors,
        tensor_count: tensor_records.len() as u64,
        tensor_records,
        shard_file: final_name,
        shard_bytes,
        shard_sha256,
        generated_at_unix: unix_now()?,
    };
    if let Err(error) = manifest.validate() {
        let _ = fs::remove_file(&temporary_path);
        return Err(error);
    }

    Ok(PendingShard {
        temporary_path,
        final_path,
        manifest,
        manifest_path,
    })
}

fn publish_shard(pending: &PendingShard) -> Result<()> {
    if let Ok(metadata) = fs::symlink_metadata(&pending.final_path) {
        if !metadata.file_type().is_file() {
            bail!("refusing to replace non-regular shard artifact");
        }
        let mut existing = open_regular_file_no_follow(&pending.final_path)?;
        if metadata.len() != pending.manifest.shard_bytes
            || hash_open_file(&mut existing, pending.manifest.shard_bytes)?
                != pending.manifest.shard_sha256
        {
            bail!("existing shard artifact does not match the expected SHA-256");
        }
        fs::remove_file(&pending.temporary_path)?;
        return Ok(());
    }

    match fs::hard_link(&pending.temporary_path, &pending.final_path) {
        Ok(()) => fs::remove_file(&pending.temporary_path)
            .context("removing published shard temporary file"),
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
            let mut existing = open_regular_file_no_follow(&pending.final_path)?;
            if hash_open_file(&mut existing, pending.manifest.shard_bytes)?
                != pending.manifest.shard_sha256
            {
                bail!("racing shard artifact has an unexpected SHA-256");
            }
            fs::remove_file(&pending.temporary_path)?;
            Ok(())
        }
        Err(error) => Err(error).with_context(|| {
            format!(
                "publishing shard with a no-overwrite hard link at {}",
                pending.final_path.display()
            )
        }),
    }
}

fn read_existing_manifest(path: &Path) -> Result<GgufShardManifest> {
    let metadata = fs::symlink_metadata(path)
        .with_context(|| format!("inspecting shard manifest {}", path.display()))?;
    if !metadata.file_type().is_file()
        || metadata.len() == 0
        || metadata.len() > MAX_SHARD_MANIFEST_BYTES as u64
    {
        bail!("existing shard manifest is not a bounded regular file");
    }

    let mut file = open_regular_file_no_follow(path)?;
    let mut bytes = Vec::with_capacity(metadata.len() as usize);
    file.take((MAX_SHARD_MANIFEST_BYTES + 1) as u64)
        .read_to_end(&mut bytes)?;
    if bytes.len() > MAX_SHARD_MANIFEST_BYTES {
        bail!("existing shard manifest exceeds its size limit");
    }
    let manifest: GgufShardManifest =
        serde_json::from_slice(&bytes).context("decoding existing GGUF shard manifest")?;
    manifest.validate()?;
    Ok(manifest)
}

/// Verify a generated shard against its sidecar manifest and the exact saved allocation lease.
///
/// This is a local preflight check. It does not transfer or execute the artifact.
pub fn verify_shard_artifact(
    manifest_path: &Path,
    record: &AllocationLeaseRecord,
) -> Result<GgufShardArtifact> {
    crate::allocation::validate_lease_record(record)
        .context("validating allocation lease for shard verification")?;
    if record.expires_at_unix <= unix_now()? {
        bail!("allocation lease has expired; create a fresh lease before verifying this shard");
    }

    let directory = manifest_path
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let directory_metadata = fs::symlink_metadata(directory)
        .with_context(|| format!("inspecting shard directory {}", directory.display()))?;
    if directory_metadata.file_type().is_symlink() || !directory_metadata.is_dir() {
        bail!("shard directory must be a real directory, not a symbolic link");
    }

    let manifest = read_existing_manifest(manifest_path)?;
    manifest.validate()?;
    if manifest.lease_id != record.lease_id
        || manifest.coordinator_node_id != record.coordinator_node_id
        || manifest.source_model_filename != record.model_filename
        || manifest.source_model_sha256 != record.model_sha256
        || manifest.lease_expires_at_unix != record.expires_at_unix
        || manifest.generated_at_unix < record.created_at_unix
        || manifest.generated_at_unix > unix_now()?
    {
        bail!("GGUF shard manifest does not match the saved allocation lease");
    }

    // Revalidate the entire layer partition from the lease. Verifying one
    // worker must not let a malformed or partial lease hide another gap.
    if record.targets.is_empty() || record.targets.len() > MAX_SHARD_TARGETS {
        bail!("allocation lease contains an invalid number of shard targets");
    }
    let mut node_ids = HashSet::with_capacity(record.targets.len());
    let mut ranges = Vec::with_capacity(record.targets.len());
    for (index, target) in record.targets.iter().enumerate() {
        if !valid_uuid(&target.node_id)
            || !valid_uuid(&target.node_session_id)
            || !node_ids.insert(target.node_id.as_str())
        {
            bail!("allocation lease contains an invalid or duplicate shard target");
        }
        match (target.first_layer, target.end_layer_exclusive) {
            (Some(start), Some(end)) if start < end && end <= manifest.model_layer_count => {
                ranges.push((start, end, index));
            }
            (None, None) => {}
            _ => bail!("allocation lease contains an invalid worker layer range"),
        }
    }
    ranges.sort_unstable_by_key(|range| range.0);
    let mut next_layer = 0u64;
    for (start, end, _) in ranges {
        if start != next_layer {
            bail!("allocation lease has overlapping or missing transformer layer ranges");
        }
        next_layer = end;
    }
    if next_layer != manifest.model_layer_count {
        bail!("allocation lease does not assign every transformer layer");
    }

    let target = record
        .targets
        .iter()
        .find(|target| target.node_id == manifest.node_id)
        .context("shard manifest names a worker that is not assigned by this lease")?;
    if target.node_session_id != manifest.node_session_id
        || target.first_layer != manifest.first_layer
        || target.end_layer_exclusive != manifest.end_layer_exclusive
    {
        bail!("GGUF shard manifest worker session or layer range does not match the lease");
    }

    // Check that the shard's tensor inventory agrees with the worker's assigned
    // layer interval, non-layer flag, and exact logical byte reservation.
    let (layer_start, layer_end) = match (manifest.first_layer, manifest.end_layer_exclusive) {
        (Some(start), Some(end)) => (Some(start as usize), Some(end as usize)),
        (None, None) => (None, None),
        _ => bail!("GGUF shard manifest contains an invalid layer range"),
    };
    let mut tensor_bytes = 0u64;
    let mut layer_tensor_count = 0usize;
    let mut has_non_layer_tensors = false;
    for tensor in &manifest.tensor_records {
        tensor_bytes = tensor_bytes
            .checked_add(tensor.byte_len)
            .context("GGUF shard tensor byte total overflow")?;
        match parse_block_layer(&tensor.name)? {
            Some(index) => {
                let (Some(start), Some(end)) = (layer_start, layer_end) else {
                    bail!("shard without a layer assignment contains a transformer tensor");
                };
                if index < start || index >= end {
                    bail!(
                        "shard contains tensor '{}' outside its assigned layer range",
                        tensor.name
                    );
                }
                layer_tensor_count += 1;
            }
            None => has_non_layer_tensors = true,
        }
    }
    if tensor_bytes != target.reserved_bytes
        || has_non_layer_tensors != manifest.includes_non_layer_tensors
        || (layer_start.is_some() && layer_tensor_count == 0)
        || (layer_start.is_none() && !has_non_layer_tensors)
    {
        bail!("GGUF shard tensor inventory does not match its worker reservation and layer assignment");
    }

    if !manifest.shard_file.to_ascii_lowercase().ends_with(".gguf") {
        bail!("GGUF shard manifest must reference a .gguf artifact");
    }
    let shard_path = directory.join(&manifest.shard_file);
    let mut shard_file = open_regular_file_no_follow(&shard_path)
        .with_context(|| format!("opening shard artifact {}", shard_path.display()))?;
    let metadata = shard_file.metadata()?;
    if metadata.len() != manifest.shard_bytes {
        bail!("GGUF shard byte length does not match its manifest");
    }
    let digest_before = hash_open_file(&mut shard_file, manifest.shard_bytes)?;
    if digest_before != manifest.shard_sha256 {
        bail!("GGUF shard SHA-256 does not match its manifest");
    }

    // Parse and hash through the same opened file handle, so replacing the path
    // after the initial no-follow open cannot change the object being verified.
    let mut reader = BufReader::new(shard_file);
    let summary = gguf::parse_reader(
        &mut reader,
        manifest.shard_bytes,
        manifest.shard_file.clone(),
    )
    .context("parsing staged GGUF shard")?;
    let mut shard_file = reader.into_inner();
    let digest_after = hash_open_file(&mut shard_file, manifest.shard_bytes)?;
    if digest_after != digest_before {
        bail!("GGUF shard changed while its structure was being verified");
    }

    if summary.file_bytes != manifest.shard_bytes
        || summary.version != manifest.gguf_version
        || summary.alignment != manifest.alignment
        || summary.architecture != manifest.architecture
        || summary.layer_count != Some(manifest.model_layer_count)
        || summary.tensor_count != manifest.tensor_count
        || summary.tensors.len() != manifest.tensor_records.len()
    {
        bail!("GGUF shard container metadata does not match its manifest");
    }

    for (actual, expected) in summary.tensors.iter().zip(&manifest.tensor_records) {
        if actual.name != expected.name
            || actual.ggml_type_id != expected.ggml_type_id
            || actual.dimensions != expected.dimensions
            || actual.relative_offset != expected.shard_relative_offset
            || actual.byte_len != Some(expected.byte_len)
        {
            bail!(
                "GGUF shard tensor descriptor '{}' does not match its manifest record",
                actual.name
            );
        }
    }

    if record.expires_at_unix <= unix_now()? {
        bail!("allocation lease expired during shard verification");
    }

    Ok(GgufShardArtifact {
        shard_path,
        manifest_path: manifest_path.to_path_buf(),
        manifest,
    })
}

fn manifests_match_for_retry(existing: &GgufShardManifest, expected: &GgufShardManifest) -> bool {
    let mut normalized = existing.clone();
    normalized.generated_at_unix = expected.generated_at_unix;
    normalized == expected.clone()
}

fn publish_manifest(pending: &PendingShard, encoded: &[u8]) -> Result<GgufShardManifest> {
    if encoded.len() > MAX_SHARD_MANIFEST_BYTES {
        bail!("GGUF shard manifest exceeds its size limit");
    }
    let temporary_path = pending
        .manifest_path
        .with_extension(format!("{}.tmp", Uuid::new_v4()));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary_path)?;
    if let Err(error) = file.write_all(encoded).and_then(|_| file.sync_all()) {
        let _ = fs::remove_file(&temporary_path);
        return Err(error).context("writing temporary GGUF shard manifest");
    }
    drop(file);

    if fs::symlink_metadata(&pending.manifest_path).is_ok() {
        let existing = read_existing_manifest(&pending.manifest_path);
        let _ = fs::remove_file(&temporary_path);
        let existing = existing?;
        if !manifests_match_for_retry(&existing, &pending.manifest) {
            bail!("existing shard manifest conflicts with the generated manifest");
        }
        return Ok(existing);
    }

    match fs::hard_link(&temporary_path, &pending.manifest_path) {
        Ok(()) => {
            fs::remove_file(&temporary_path)
                .context("removing published shard-manifest temporary file")?;
            Ok(pending.manifest.clone())
        }
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
            let existing = read_existing_manifest(&pending.manifest_path);
            let _ = fs::remove_file(&temporary_path);
            let existing = existing?;
            if !manifests_match_for_retry(&existing, &pending.manifest) {
                bail!("racing shard manifest conflicts with the generated manifest");
            }
            Ok(existing)
        }
        Err(error) => {
            let _ = fs::remove_file(&temporary_path);
            Err(error).with_context(|| "publishing shard manifest")
        }
    }
}

/// Build one GGUF container per lease target. The full lease is validated
/// before applying an optional node filter, so a selected shard cannot hide
/// missing, overlapping, or duplicated model-layer assignments.
pub fn create_shards(
    model_path: &Path,
    record: &AllocationLeaseRecord,
    output_dir: &Path,
    node_filter: Option<&str>,
) -> Result<Vec<GgufShardArtifact>> {
    if let Some(node_id) = node_filter {
        if !valid_uuid(node_id) {
            bail!("--node-id must be a worker UUID");
        }
    }
    ensure_real_directory(output_dir)?;

    let opened = gguf::open_gguf_file(model_path)
        .with_context(|| format!("opening source model {}", model_path.display()))?;
    let file_bytes = opened.metadata()?.len();
    let filename = model_path
        .file_name()
        .and_then(|value| value.to_str())
        .context("source GGUF filename is not valid UTF-8")?
        .to_owned();
    let mut reader = BufReader::new(opened);
    let model = gguf::parse_reader(&mut reader, file_bytes, filename)
        .context("inspecting source GGUF tensor table")?;
    let mut source = reader.into_inner();

    if record.model_filename != model.filename {
        bail!("allocation lease does not identify this source GGUF model");
    }
    let selections = validate_and_select(&model, record)?;
    let selected: Vec<_> = selections
        .into_iter()
        .filter(|selection| {
            node_filter
                .map(|node_id| selection.target.node_id == node_id)
                .unwrap_or(true)
        })
        .collect();
    if selected.is_empty() {
        match node_filter {
            Some(node_id) => bail!("node {node_id} is not assigned by this allocation lease"),
            None => bail!("allocation lease contains no shard targets"),
        }
    }

    let initial_digest = hash_open_file(&mut source, model.file_bytes)?;
    if initial_digest != record.model_sha256 {
        bail!("source GGUF SHA-256 does not match the saved allocation lease");
    }

    let mut pending = Vec::with_capacity(selected.len());
    for selection in &selected {
        match write_shard_temp(&mut source, &model, record, selection, output_dir) {
            Ok(shard) => pending.push(shard),
            Err(error) => {
                for shard in &pending {
                    let _ = fs::remove_file(&shard.temporary_path);
                }
                return Err(error).with_context(|| {
                    format!(
                        "building GGUF shard for worker {}",
                        selection.target.node_id
                    )
                });
            }
        }
    }

    let final_digest = match hash_open_file(&mut source, model.file_bytes) {
        Ok(digest) => digest,
        Err(error) => {
            for shard in &pending {
                let _ = fs::remove_file(&shard.temporary_path);
            }
            return Err(error);
        }
    };
    if final_digest != initial_digest {
        for shard in &pending {
            let _ = fs::remove_file(&shard.temporary_path);
        }
        bail!("source GGUF changed while shards were generated; no shard was published");
    }

    if record.expires_at_unix <= unix_now()? {
        for shard in &pending {
            let _ = fs::remove_file(&shard.temporary_path);
        }
        bail!("allocation lease expired while GGUF shards were being generated");
    }

    let encoded_manifests: Vec<Vec<u8>> = match pending
        .iter()
        .map(|shard| serde_json::to_vec_pretty(&shard.manifest).context("encoding shard manifest"))
        .collect::<Result<_>>()
    {
        Ok(encoded) => encoded,
        Err(error) => {
            for shard in &pending {
                let _ = fs::remove_file(&shard.temporary_path);
            }
            return Err(error);
        }
    };
    if encoded_manifests
        .iter()
        .any(|encoded| encoded.len() > MAX_SHARD_MANIFEST_BYTES)
    {
        for shard in &pending {
            let _ = fs::remove_file(&shard.temporary_path);
        }
        bail!("GGUF shard manifest exceeds its size limit");
    }

    let mut artifacts = Vec::with_capacity(pending.len());
    for (shard, encoded) in pending.iter().zip(&encoded_manifests) {
        if let Err(error) = publish_shard(shard) {
            for cleanup in &pending {
                let _ = fs::remove_file(&cleanup.temporary_path);
            }
            return Err(error);
        }
        let manifest = match publish_manifest(shard, encoded) {
            Ok(manifest) => manifest,
            Err(error) => {
                for cleanup in &pending {
                    let _ = fs::remove_file(&cleanup.temporary_path);
                }
                return Err(error);
            }
        };
        artifacts.push(GgufShardArtifact {
            manifest,
            shard_path: shard.final_path.clone(),
            manifest_path: shard.manifest_path.clone(),
        });
    }
    Ok(artifacts)
}

#[cfg(test)]
mod tests {
    use super::*;

    const COORDINATOR_ID: &str = "00000000-0000-4000-8000-000000000001";
    const NODE_ONE_ID: &str = "00000000-0000-4000-8000-000000000002";
    const NODE_TWO_ID: &str = "00000000-0000-4000-8000-000000000003";
    const SESSION_ONE_ID: &str = "00000000-0000-4000-8000-000000000012";
    const SESSION_TWO_ID: &str = "00000000-0000-4000-8000-000000000013";
    const LEASE_ID: &str = "00000000-0000-4000-8000-000000000099";

    fn put_u32(bytes: &mut Vec<u8>, value: u32) {
        bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn put_u64(bytes: &mut Vec<u8>, value: u64) {
        bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn put_string(bytes: &mut Vec<u8>, value: &[u8]) {
        put_u64(bytes, value.len() as u64);
        bytes.extend_from_slice(value);
    }

    fn put_string_metadata(bytes: &mut Vec<u8>, key: &str, value: &str) {
        put_string(bytes, key.as_bytes());
        put_u32(bytes, 8);
        put_string(bytes, value.as_bytes());
    }

    fn put_u32_metadata(bytes: &mut Vec<u8>, key: &str, value: u32) {
        put_string(bytes, key.as_bytes());
        put_u32(bytes, 4);
        put_u32(bytes, value);
    }

    fn put_u64_metadata(bytes: &mut Vec<u8>, key: &str, value: u64) {
        put_string(bytes, key.as_bytes());
        put_u32(bytes, 10);
        put_u64(bytes, value);
    }

    fn fixture() -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        put_u32(&mut bytes, 3);
        put_u64(&mut bytes, 3);
        put_u64(&mut bytes, 4);
        put_string_metadata(&mut bytes, "general.architecture", "llama");
        put_u32_metadata(&mut bytes, "general.alignment", 32);
        put_u64_metadata(&mut bytes, "llama.block_count", 2);

        // Keep opaque tokenizer bytes, including non-UTF8 data, unchanged.
        put_string(&mut bytes, b"tokenizer.ggml.tokens");
        put_u32(&mut bytes, 9);
        put_u32(&mut bytes, 8);
        put_u64(&mut bytes, 2);
        put_string(&mut bytes, b"hello");
        put_string(&mut bytes, &[0xff, 0x00]);

        put_string(&mut bytes, b"blk.0.attn_q.weight");
        put_u32(&mut bytes, 1);
        put_u64(&mut bytes, 32);
        put_u32(&mut bytes, 0);
        put_u64(&mut bytes, 0);

        put_string(&mut bytes, b"blk.1.attn_q.weight");
        put_u32(&mut bytes, 1);
        put_u64(&mut bytes, 32);
        put_u32(&mut bytes, 0);
        put_u64(&mut bytes, 128);

        put_string(&mut bytes, b"output.weight");
        put_u32(&mut bytes, 1);
        put_u64(&mut bytes, 32);
        put_u32(&mut bytes, 1);
        put_u64(&mut bytes, 256);

        while bytes.len() % 32 != 0 {
            bytes.push(0);
        }
        bytes.extend(std::iter::repeat(0x11).take(128));
        bytes.extend(std::iter::repeat(0x22).take(128));
        bytes.extend(std::iter::repeat(0x33).take(64));
        bytes
    }

    fn digest(bytes: &[u8]) -> String {
        format!("{:x}", Sha256::digest(bytes))
    }

    fn lease(model_sha256: String) -> AllocationLeaseRecord {
        let created_at = unix_now().unwrap();
        AllocationLeaseRecord {
            schema_version: 1,
            lease_id: LEASE_ID.into(),
            coordinator_node_id: COORDINATOR_ID.into(),
            model_filename: "tiny.gguf".into(),
            model_sha256,
            created_at_unix: created_at,
            expires_at_unix: created_at + 120,
            targets: vec![
                AllocationLeaseTarget {
                    node_id: NODE_ONE_ID.into(),
                    node_session_id: SESSION_ONE_ID.into(),
                    address: "127.0.0.1:9001".into(),
                    first_layer: Some(0),
                    end_layer_exclusive: Some(1),
                    reserved_bytes: 192,
                },
                AllocationLeaseTarget {
                    node_id: NODE_TWO_ID.into(),
                    node_session_id: SESSION_TWO_ID.into(),
                    address: "127.0.0.1:9001".into(),
                    first_layer: Some(1),
                    end_layer_exclusive: Some(2),
                    reserved_bytes: 128,
                },
            ],
        }
    }

    fn temp_path(label: &str) -> PathBuf {
        std::env::temp_dir().join(format!("aitp-shard-{label}-{}", Uuid::new_v4()))
    }

    fn parse_file(path: &Path) -> GgufModelSummary {
        let file = File::open(path).unwrap();
        let length = file.metadata().unwrap().len();
        let name = path.file_name().unwrap().to_str().unwrap().to_owned();
        let mut reader = BufReader::new(file);
        gguf::parse_reader(&mut reader, length, name).unwrap()
    }

    #[test]
    fn writes_valid_layer_shards_and_preserves_raw_metadata_and_payload_bytes() {
        let root = temp_path("valid");
        fs::create_dir_all(&root).unwrap();
        let model_path = root.join("tiny.gguf");
        let output_dir = root.join("shards");
        let source_bytes = fixture();
        fs::write(&model_path, &source_bytes).unwrap();
        let model = gguf::inspect_file(&model_path).unwrap();
        assert_eq!(model.known_tensor_bytes, 320);

        let record = lease(digest(&source_bytes));
        let artifacts = create_shards(&model_path, &record, &output_dir, None).unwrap();
        assert_eq!(artifacts.len(), 2);

        let source_metadata =
            &source_bytes[GGUF_HEADER_BYTES as usize..model.metadata_end as usize];
        let mut seen = HashSet::new();
        for artifact in &artifacts {
            artifact.manifest.validate().unwrap();
            let shard = parse_file(&artifact.shard_path);
            assert_eq!(shard.tensor_count, artifact.manifest.tensor_count);
            assert_eq!(
                shard
                    .tensors
                    .iter()
                    .map(|tensor| tensor.name.as_str())
                    .collect::<Vec<_>>(),
                artifact
                    .manifest
                    .tensor_records
                    .iter()
                    .map(|tensor| tensor.name.as_str())
                    .collect::<Vec<_>>()
            );

            let shard_bytes = fs::read(&artifact.shard_path).unwrap();
            assert_eq!(
                &shard_bytes[GGUF_HEADER_BYTES as usize..shard.metadata_end as usize],
                source_metadata
            );
            for tensor in &shard.tensors {
                let expected = artifact
                    .manifest
                    .tensor_records
                    .iter()
                    .find(|record| record.name == tensor.name)
                    .unwrap();
                let actual = &shard_bytes[tensor.file_offset as usize
                    ..(tensor.file_offset + tensor.byte_len.unwrap()) as usize];
                let original = &source_bytes[expected.source_file_offset as usize
                    ..(expected.source_file_offset + expected.byte_len) as usize];
                assert_eq!(actual, original);
                seen.insert(tensor.name.clone());
            }
            assert_eq!(digest(&shard_bytes), artifact.manifest.shard_sha256);
            assert_eq!(shard_bytes.len() as u64, artifact.manifest.shard_bytes);
            assert!(artifact.manifest_path.is_file());

            let verified = verify_shard_artifact(&artifact.manifest_path, &record).unwrap();
            assert_eq!(verified.manifest, artifact.manifest);
            assert_eq!(verified.shard_path, artifact.shard_path);
        }

        assert_eq!(seen.len(), 3);
        assert!(artifacts.iter().any(|artifact| {
            artifact.manifest.node_id == NODE_ONE_ID
                && artifact.manifest.includes_non_layer_tensors
                && artifact.manifest.tensor_count == 2
        }));
        assert!(artifacts.iter().any(|artifact| {
            artifact.manifest.node_id == NODE_TWO_ID
                && !artifact.manifest.includes_non_layer_tensors
                && artifact.manifest.tensor_count == 1
        }));

        // Repeating the same lease is safe: content-addressed outputs are
        // checked and existing sidecars are compared without their generation time.
        let repeated = create_shards(&model_path, &record, &output_dir, None).unwrap();
        assert_eq!(repeated.len(), artifacts.len());
        for (first, second) in artifacts.iter().zip(&repeated) {
            assert_eq!(first.shard_path, second.shard_path);
            assert_eq!(first.manifest.shard_sha256, second.manifest.shard_sha256);
            assert_eq!(first.manifest, second.manifest);
        }
        assert_eq!(fs::read_dir(&output_dir).unwrap().count(), 4);

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn rejects_a_source_that_does_not_match_the_lease_digest() {
        let root = temp_path("digest");
        fs::create_dir_all(&root).unwrap();
        let model_path = root.join("tiny.gguf");
        let output_dir = root.join("shards");
        let bytes = fixture();
        fs::write(&model_path, &bytes).unwrap();

        let error =
            create_shards(&model_path, &lease("0".repeat(64)), &output_dir, None).unwrap_err();
        assert!(error.to_string().contains("SHA-256"));
        assert_eq!(fs::read_dir(&output_dir).unwrap().count(), 0);

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn rejects_reservation_totals_that_do_not_match_exact_tensor_assignment() {
        let root = temp_path("reservation");
        fs::create_dir_all(&root).unwrap();
        let model_path = root.join("tiny.gguf");
        let output_dir = root.join("shards");
        let bytes = fixture();
        fs::write(&model_path, &bytes).unwrap();
        let mut record = lease(digest(&bytes));
        record.targets[0].reserved_bytes += 1;

        let error = create_shards(&model_path, &record, &output_dir, None).unwrap_err();
        assert!(error.to_string().contains("non-layer tensors exactly once"));
        assert_eq!(fs::read_dir(&output_dir).unwrap().count(), 0);

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn validates_all_assignments_before_writing_only_the_requested_worker() {
        let root = temp_path("filter");
        fs::create_dir_all(&root).unwrap();
        let model_path = root.join("tiny.gguf");
        let output_dir = root.join("shards");
        let bytes = fixture();
        fs::write(&model_path, &bytes).unwrap();
        let record = lease(digest(&bytes));

        let artifacts =
            create_shards(&model_path, &record, &output_dir, Some(NODE_TWO_ID)).unwrap();
        assert_eq!(artifacts.len(), 1);
        assert_eq!(artifacts[0].manifest.node_id, NODE_TWO_ID);
        assert_eq!(artifacts[0].manifest.tensor_count, 1);
        assert!(create_shards(&model_path, &record, &output_dir, Some(COORDINATOR_ID)).is_err());

        let _ = fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn refuses_a_symbolic_link_source() {
        use std::os::unix::fs::symlink;
        let root = temp_path("symlink");
        fs::create_dir_all(&root).unwrap();
        let model_path = root.join("tiny.gguf");
        let link_path = root.join("model-link.gguf");
        let bytes = fixture();
        fs::write(&model_path, &bytes).unwrap();
        symlink(&model_path, &link_path).unwrap();
        let mut record = lease(digest(&bytes));
        record.model_filename = "model-link.gguf".into();

        assert!(create_shards(&link_path, &record, &root.join("shards"), None).is_err());
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn shard_verification_rejects_modified_tensor_manifest_and_payload() {
        let root = temp_path("verify-tamper");
        fs::create_dir_all(&root).unwrap();
        let model_path = root.join("tiny.gguf");
        let output_dir = root.join("shards");
        let source = fixture();
        fs::write(&model_path, &source).unwrap();
        let record = lease(digest(&source));
        let artifacts = create_shards(&model_path, &record, &output_dir, None).unwrap();
        let artifact = &artifacts[0];

        let mut manifest = read_existing_manifest(&artifact.manifest_path).unwrap();
        manifest.tensor_records[0].name = "blk.0.attn_q.bias".into();
        fs::write(
            &artifact.manifest_path,
            serde_json::to_vec_pretty(&manifest).unwrap(),
        )
        .unwrap();
        let error = verify_shard_artifact(&artifact.manifest_path, &record).unwrap_err();
        assert!(error.to_string().contains("does not match its manifest"));

        fs::write(
            &artifact.manifest_path,
            serde_json::to_vec_pretty(&artifact.manifest).unwrap(),
        )
        .unwrap();
        let mut bytes = fs::read(&artifact.shard_path).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0x80;
        fs::write(&artifact.shard_path, bytes).unwrap();
        let error = verify_shard_artifact(&artifact.manifest_path, &record).unwrap_err();
        assert!(error.to_string().contains("SHA-256"));

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn shard_verification_rejects_manifest_bound_to_another_lease() {
        let root = temp_path("verify-lease");
        fs::create_dir_all(&root).unwrap();
        let model_path = root.join("tiny.gguf");
        let output_dir = root.join("shards");
        let source = fixture();
        fs::write(&model_path, &source).unwrap();
        let record = lease(digest(&source));
        let artifacts = create_shards(&model_path, &record, &output_dir, None).unwrap();

        let mut other_lease = record.clone();
        other_lease.lease_id = Uuid::new_v4().to_string();
        assert!(verify_shard_artifact(&artifacts[0].manifest_path, &other_lease).is_err());

        let _ = fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn shard_verification_refuses_symbolic_link_artifacts() {
        use std::os::unix::fs::symlink;

        let root = temp_path("verify-symlink");
        fs::create_dir_all(&root).unwrap();
        let model_path = root.join("tiny.gguf");
        let output_dir = root.join("shards");
        let source = fixture();
        fs::write(&model_path, &source).unwrap();
        let record = lease(digest(&source));
        let artifacts = create_shards(&model_path, &record, &output_dir, None).unwrap();
        let artifact = &artifacts[0];

        let link_name = "linked-shard.gguf";
        symlink(&artifact.shard_path, output_dir.join(link_name)).unwrap();
        let mut manifest = artifact.manifest.clone();
        manifest.shard_file = link_name.into();
        let linked_manifest = output_dir.join("linked-shard.json");
        fs::write(
            &linked_manifest,
            serde_json::to_vec_pretty(&manifest).unwrap(),
        )
        .unwrap();

        assert!(verify_shard_artifact(&linked_manifest, &record).is_err());
        let _ = fs::remove_dir_all(root);
    }
}
