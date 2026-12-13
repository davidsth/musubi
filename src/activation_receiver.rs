//! Safe publication boundary for authenticated activation payloads.
use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};
use tokio::{fs, io::{AsyncRead, AsyncWriteExt}};

use crate::activation::{ActivationEnvelope, ActivationReplayGuard};
use crate::activation_stream::{read_authenticated_envelope, receive_verified_payload_with_timeout};

struct StagedFile { path: PathBuf, published: bool }
impl Drop for StagedFile {
    fn drop(&mut self) { if !self.published { let _ = std::fs::remove_file(&self.path); } }
}

/// Receive one authenticated activation and publish it without overwriting an existing artifact.
/// The parent directory must already exist and be trusted.
pub async fn receive_activation_file<R>(reader: &mut R, key: &[u8], receiver_node: &str, receiver_session: &str, replay: &mut ActivationReplayGuard, destination: &Path, deadline: std::time::Duration) -> Result<ActivationEnvelope>
where R: AsyncRead + Unpin {
    if destination.file_name().is_none() { bail!("activation destination must name a file"); }
    if fs::symlink_metadata(destination).await.is_ok() { bail!("activation destination already exists"); }
    let envelope = read_authenticated_envelope(reader, key, receiver_node, receiver_session).await.context("admitting activation metadata")?;
    let parent = destination.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let staged_path = parent.join(format!(".aitp-activation-{}.part", uuid::Uuid::new_v4()));
    let mut staged = StagedFile { path: staged_path.clone(), published: false };
    let mut file = fs::OpenOptions::new().write(true).create_new(true).open(&staged_path).await.context("creating private activation staging file")?;
    receive_verified_payload_with_timeout(reader, &mut file, envelope.payload_len, &envelope.payload_sha256, deadline).await?;
    file.flush().await.context("flushing activation staging file")?;
    file.sync_all().await.context("syncing activation staging file")?;
    drop(file);
    replay.accept(&envelope).context("rejecting replayed activation")?;
    fs::hard_link(&staged_path, destination).await.context("publishing verified activation without overwrite")?;
    fs::remove_file(&staged_path).await.context("removing activation staging link")?;
    staged.published = true;
    Ok(envelope)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::activation::ACTIVATION_ENVELOPE_VERSION;
    use crate::tensor::{TensorDType, TensorDescriptor, TensorEncoding, TensorLayout};
    use sha2::{Digest, Sha256};
    use tokio::io::AsyncWriteExt;

    fn envelope(payload: &[u8]) -> ActivationEnvelope {
        let mut value = ActivationEnvelope { version: ACTIVATION_ENVELOPE_VERSION, request_id: uuid::Uuid::new_v4(), sender_node_id: "node-a".into(), sender_session_id: "session-a".into(), receiver_node_id: "node-b".into(), receiver_session_id: "session-b".into(), sequence: 1, layer_index: 0, descriptor: TensorDescriptor { tensor_id: 1, name: "hidden".into(), dtype: TensorDType::I8, shape: vec![payload.len() as u64], layout: TensorLayout::RowMajor, encoding: TensorEncoding::Raw, byte_len: payload.len() as u64 }, payload_len: payload.len() as u64, payload_sha256: format!("{:x}", Sha256::digest(payload)), auth_tag: Vec::new() };
        value.sign(&[9; 32]).unwrap(); value
    }

    #[tokio::test]
    async fn publishes_only_verified_payload_and_rejects_overwrite() {
        let payload = b"activation-bytes"; let value = envelope(payload);
        let destination = std::env::temp_dir().join(format!("aitp-activation-{}.bin", uuid::Uuid::new_v4()));
        let (mut tx, mut rx) = tokio::io::duplex(4096);
        let sender = tokio::spawn(async move { crate::activation_stream::write_envelope(&mut tx, &value).await.unwrap(); tx.write_all(payload).await.unwrap(); });
        let mut replay = ActivationReplayGuard::default();
        receive_activation_file(&mut rx, &[9; 32], "node-b", "session-b", &mut replay, &destination, std::time::Duration::from_secs(2)).await.unwrap();
        sender.await.unwrap(); assert_eq!(fs::read(&destination).await.unwrap(), payload);
        let (mut tx, mut rx) = tokio::io::duplex(4096); let value = envelope(payload);
        let sender = tokio::spawn(async move { crate::activation_stream::write_envelope(&mut tx, &value).await.unwrap(); tx.write_all(payload).await.unwrap(); });
        assert!(receive_activation_file(&mut rx, &[9; 32], "node-b", "session-b", &mut replay, &destination, std::time::Duration::from_secs(2)).await.is_err());
        sender.await.unwrap(); fs::remove_file(destination).await.unwrap();
    }

    #[tokio::test]
    async fn digest_failure_never_publishes_destination() {
        let payload = b"wrong-payload!!!"; let mut value = envelope(b"expected-payload"); value.sign(&[9; 32]).unwrap();
        let destination = std::env::temp_dir().join(format!("aitp-activation-{}.bin", uuid::Uuid::new_v4()));
        let (mut tx, mut rx) = tokio::io::duplex(4096);
        let sender = tokio::spawn(async move { crate::activation_stream::write_envelope(&mut tx, &value).await.unwrap(); tx.write_all(payload).await.unwrap(); });
        let mut replay = ActivationReplayGuard::default();
        assert!(receive_activation_file(&mut rx, &[9; 32], "node-b", "session-b", &mut replay, &destination, std::time::Duration::from_secs(2)).await.is_err());
        sender.await.unwrap(); assert!(fs::symlink_metadata(&destination).await.is_err());
    }
}
