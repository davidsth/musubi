//! Safe publication boundary for authenticated activation payloads.
use anyhow::{bail, Context, Result};
use std::{
    path::{Path, PathBuf},
    time::Duration,
};
use tokio::{
    fs,
    io::{AsyncRead, AsyncWriteExt},
    time::timeout,
};

use crate::activation::{ActivationEnvelope, ActivationReplayGuard};
use crate::activation_stream::{
    read_authenticated_envelope, receive_verified_payload_with_timeout,
};
use crate::allocation::NodeAllocationBook;
use std::sync::Arc;
use tokio::sync::Mutex;

struct StagedFile {
    path: PathBuf,
    published: bool,
}

impl Drop for StagedFile {
    fn drop(&mut self) {
        if !self.published {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// Receive one authenticated activation and publish it without overwriting an
/// existing destination. The parent directory must already exist and be trusted.
///
/// The deadline independently bounds metadata admission and payload transfer, so
/// an unauthenticated peer cannot hold a connection indefinitely before sending
/// its frame prefix. A failed or cancelled transfer is never published.
pub(crate) async fn receive_activation_file<R>(
    reader: &mut R,
    key: &[u8],
    receiver_node: &str,
    receiver_session: &str,
    replay: &mut ActivationReplayGuard,
    destination: &Path,
    deadline: Duration,
    allocation_book: Option<Arc<Mutex<NodeAllocationBook>>>,
) -> Result<ActivationEnvelope>
where
    R: AsyncRead + Unpin,
{
    if destination.file_name().is_none() {
        bail!("activation destination must name a file");
    }
    match fs::symlink_metadata(destination).await {
        Ok(_) => bail!("activation destination already exists"),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error).context("checking activation destination"),
    }

    let envelope = timeout(
        deadline,
        read_authenticated_envelope(reader, key, receiver_node, receiver_session),
    )
    .await
    .context("activation metadata admission deadline exceeded")?
    .context("admitting activation metadata")?;

    if let Some(book) = &allocation_book {
        book.lock()
            .await
            .authorize_activation_layer(
                &envelope.coordinator_node_id,
                receiver_node,
                receiver_session,
                &envelope.allocation_lease_id,
                &envelope.model_sha256,
                envelope.layer_index,
                tokio::time::Instant::now().into_std(),
            )
            .map_err(|reason| {
                anyhow::anyhow!("activation allocation authorization failed: {reason}")
            })?;
    }

    let parent = destination
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let staged_path = parent.join(format!(".aitp-activation-{}.part", uuid::Uuid::new_v4()));
    let mut staged = StagedFile {
        path: staged_path.clone(),
        published: false,
    };
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&staged_path)
        .await
        .context("creating private activation staging file")?;

    receive_verified_payload_with_timeout(
        reader,
        &mut file,
        envelope.payload_len,
        &envelope.payload_sha256,
        deadline,
    )
    .await?;
    file.flush()
        .await
        .context("flushing activation staging file")?;
    file.sync_all()
        .await
        .context("syncing activation staging file")?;
    drop(file);

    // Re-check immediately before publication: a lease may expire or be
    // released while a large activation payload is streaming.
    if let Some(book) = &allocation_book {
        book.lock()
            .await
            .authorize_activation_layer(
                &envelope.coordinator_node_id,
                receiver_node,
                receiver_session,
                &envelope.allocation_lease_id,
                &envelope.model_sha256,
                envelope.layer_index,
                tokio::time::Instant::now().into_std(),
            )
            .map_err(|reason| {
                anyhow::anyhow!(
                    "activation allocation expired or was revoked during transfer: {reason}"
                )
            })?;
    }

    // Do not consume replay state until the complete payload has been verified.
    replay
        .accept(&envelope)
        .context("rejecting replayed activation")?;

    // Hard-link creation is the publication/commit point: it is atomic and
    // fails if destination already exists. Never report failure after this point
    // merely because best-effort removal of the private staging link fails.
    fs::hard_link(&staged_path, destination)
        .await
        .context("publishing verified activation without overwrite")?;
    staged.published = true;
    let _ = fs::remove_file(&staged_path).await;

    Ok(envelope)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        activation::ACTIVATION_ENVELOPE_VERSION,
        activation_stream::write_envelope,
        tensor::{TensorDType, TensorDescriptor, TensorEncoding, TensorLayout},
    };
    use sha2::{Digest, Sha256};
    use tokio::io::AsyncWriteExt;

    fn envelope(payload: &[u8]) -> ActivationEnvelope {
        let mut value = ActivationEnvelope {
            version: ACTIVATION_ENVELOPE_VERSION,
            request_id: uuid::Uuid::new_v4(),
            sender_node_id: "node-a".into(),
            sender_session_id: "session-a".into(),
            receiver_node_id: "node-b".into(),
            receiver_session_id: "session-b".into(),
            sequence: 1,
            layer_index: 0,
            allocation_lease_id: "00000000-0000-4000-8000-000000000001".into(),
            coordinator_node_id: "coordinator-a".into(),
            model_sha256: "cd".repeat(32),
            descriptor: TensorDescriptor {
                tensor_id: 1,
                name: "hidden".into(),
                dtype: TensorDType::I8,
                shape: vec![payload.len() as u64],
                layout: TensorLayout::RowMajor,
                encoding: TensorEncoding::Raw,
                byte_len: payload.len() as u64,
            },
            payload_len: payload.len() as u64,
            payload_sha256: format!("{:x}", Sha256::digest(payload)),
            auth_tag: Vec::new(),
        };
        value.sign(&[9; 32]).unwrap();
        value
    }

    #[tokio::test]
    async fn publishes_only_verified_payload_and_rejects_overwrite() {
        let payload = b"activation-bytes";
        let value = envelope(payload);
        let destination =
            std::env::temp_dir().join(format!("aitp-activation-{}.bin", uuid::Uuid::new_v4()));
        let (mut tx, mut rx) = tokio::io::duplex(4096);
        let sender = tokio::spawn(async move {
            write_envelope(&mut tx, &value).await.unwrap();
            tx.write_all(payload).await.unwrap();
        });
        let mut replay = ActivationReplayGuard::default();
        receive_activation_file(
            &mut rx,
            &[9; 32],
            "node-b",
            "session-b",
            &mut replay,
            &destination,
            Duration::from_secs(2),
            None,
        )
        .await
        .unwrap();
        sender.await.unwrap();
        assert_eq!(fs::read(&destination).await.unwrap(), payload);

        let (mut tx, mut rx) = tokio::io::duplex(4096);
        let value = envelope(payload);
        let sender = tokio::spawn(async move {
            write_envelope(&mut tx, &value).await.unwrap();
            tx.write_all(payload).await.unwrap();
        });
        assert!(receive_activation_file(
            &mut rx,
            &[9; 32],
            "node-b",
            "session-b",
            &mut replay,
            &destination,
            Duration::from_secs(2),
            None,
        )
        .await
        .is_err());
        sender.await.unwrap();
        fs::remove_file(destination).await.unwrap();
    }

    #[tokio::test]
    async fn valid_allocation_authorizes_verified_activation_publication() {
        use crate::{
            allocation::NodeAllocationBook,
            auth,
            control::{AllocationPrepare, CONTROL_VERSION},
        };
        use std::{sync::Arc, time::Instant};
        use tokio::sync::Mutex;

        const KEY: [u8; 32] = [9; 32];
        let coordinator = uuid::Uuid::new_v4().to_string();
        let receiver = uuid::Uuid::new_v4().to_string();
        let session = uuid::Uuid::new_v4().to_string();
        let lease_id = uuid::Uuid::new_v4().to_string();
        let model_sha256 = "cd".repeat(32);
        let now_unix = crate::allocation::unix_now().unwrap();

        let mut prepare = AllocationPrepare {
            version: CONTROL_VERSION,
            coordinator_node_id: coordinator.clone(),
            target_node_id: receiver.clone(),
            target_session_id: session.clone(),
            lease_id: lease_id.clone(),
            model_sha256: model_sha256.clone(),
            first_layer: Some(0),
            end_layer_exclusive: Some(4),
            reserved_bytes: 1024,
            expires_at_unix: now_unix + 120,
            auth_tag: Vec::new(),
        };
        auth::sign_allocation_prepare(&mut prepare, &KEY).unwrap();
        let mut book = NodeAllocationBook::default();
        book.prepare(
            &prepare,
            &receiver,
            &session,
            &KEY,
            4096,
            Instant::now(),
            now_unix,
        )
        .unwrap();

        let payload = b"authorized-hidden-state";
        let mut value = envelope(payload);
        value.receiver_node_id = receiver.clone();
        value.receiver_session_id = session.clone();
        value.coordinator_node_id = coordinator;
        value.allocation_lease_id = lease_id;
        value.model_sha256 = model_sha256;
        value.layer_index = 3;
        value.sign(&KEY).unwrap();

        let destination = std::env::temp_dir().join(format!(
            "aitp-activation-authorized-{}.bin",
            uuid::Uuid::new_v4()
        ));
        let (mut tx, mut rx) = tokio::io::duplex(4096);
        let sender = tokio::spawn(async move {
            write_envelope(&mut tx, &value).await.unwrap();
            tx.write_all(payload).await.unwrap();
        });
        let allocation_book = Arc::new(Mutex::new(book));
        let mut replay = ActivationReplayGuard::default();

        let received = receive_activation_file(
            &mut rx,
            &KEY,
            &receiver,
            &session,
            &mut replay,
            &destination,
            Duration::from_secs(2),
            Some(allocation_book.clone()),
        )
        .await
        .unwrap();
        sender.await.unwrap();

        assert_eq!(received.layer_index, 3);
        assert_eq!(fs::read(&destination).await.unwrap(), payload);
        assert_eq!(replay.tracked_sessions(), 1);
        assert_eq!(allocation_book.lock().await.lease_count(), 1);
        fs::remove_file(destination).await.unwrap();
    }

    #[tokio::test]
    async fn digest_failure_never_publishes_destination() {
        let payload = b"wrong-payload!!!";
        let mut value = envelope(b"expected-payload");
        value.sign(&[9; 32]).unwrap();
        let destination =
            std::env::temp_dir().join(format!("aitp-activation-{}.bin", uuid::Uuid::new_v4()));
        let (mut tx, mut rx) = tokio::io::duplex(4096);
        let sender = tokio::spawn(async move {
            write_envelope(&mut tx, &value).await.unwrap();
            tx.write_all(payload).await.unwrap();
        });
        let mut replay = ActivationReplayGuard::default();
        assert!(receive_activation_file(
            &mut rx,
            &[9; 32],
            "node-b",
            "session-b",
            &mut replay,
            &destination,
            Duration::from_secs(2),
            None,
        )
        .await
        .is_err());
        sender.await.unwrap();
        assert!(fs::symlink_metadata(&destination).await.is_err());
    }

    #[tokio::test]
    async fn stalled_unauthenticated_peer_is_timed_out_before_staging() {
        let destination =
            std::env::temp_dir().join(format!("aitp-activation-{}.bin", uuid::Uuid::new_v4()));
        let (_tx, mut rx) = tokio::io::duplex(64);
        let mut replay = ActivationReplayGuard::default();
        let result = receive_activation_file(
            &mut rx,
            &[9; 32],
            "node-b",
            "session-b",
            &mut replay,
            &destination,
            Duration::from_millis(10),
            None,
        )
        .await;
        assert!(result.is_err());
        assert!(fs::symlink_metadata(&destination).await.is_err());
        assert_eq!(replay.tracked_sessions(), 0);
    }
    #[tokio::test]
    async fn inactive_allocation_is_rejected_before_payload_staging() {
        use crate::allocation::NodeAllocationBook;
        use std::sync::Arc;
        use tokio::sync::Mutex;

        let payload = b"activation-bytes";
        let value = envelope(payload);
        let destination =
            std::env::temp_dir().join(format!("aitp-activation-{}.bin", uuid::Uuid::new_v4()));
        let (mut tx, mut rx) = tokio::io::duplex(4096);
        let sender = tokio::spawn(async move {
            write_envelope(&mut tx, &value).await.unwrap();
            // Deliberately do not send payload bytes: admission must fail first.
        });
        let mut replay = ActivationReplayGuard::default();
        let result = receive_activation_file(
            &mut rx,
            &[9; 32],
            "node-b",
            "session-b",
            &mut replay,
            &destination,
            Duration::from_secs(2),
            Some(Arc::new(Mutex::new(NodeAllocationBook::default()))),
        )
        .await;
        assert!(result.is_err());
        sender.await.unwrap();
        assert!(fs::symlink_metadata(&destination).await.is_err());
        assert_eq!(replay.tracked_sessions(), 0);
    }
}


#[cfg(test)]
#[path = "activation_revocation_tests.rs"]
mod revocation_tests;
