//! Bounded length-prefixed codec for authenticated activation metadata.
//!
//! The codec deliberately stops before payload bytes. A receiver authenticates
//! and routes the envelope before accepting the separately streamed tensor body.
use anyhow::{bail, Context, Result};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

use crate::activation::{ActivationEnvelope, MAX_ACTIVATION_ENVELOPE_BYTES};

const PREFIX_BYTES: usize = 4;

/// Write one JSON activation envelope preceded by a big-endian u32 length.
pub async fn write_envelope<W>(writer: &mut W, envelope: &ActivationEnvelope) -> Result<()>
where
    W: AsyncWrite + Unpin,
{
    envelope.validate()?;
    let bytes = serde_json::to_vec(envelope)?;
    if bytes.is_empty() || bytes.len() > MAX_ACTIVATION_ENVELOPE_BYTES {
        bail!("activation envelope length is outside the permitted range");
    }
    let length = u32::try_from(bytes.len()).context("activation envelope length overflow")?;
    writer.write_all(&length.to_be_bytes()).await?;
    writer.write_all(&bytes).await?;
    writer.flush().await?;
    Ok(())
}

/// Read and authenticate metadata before the caller begins reading payload bytes.
///
/// The length prefix is checked before allocation. Authentication, recipient node,
/// and recipient process-session checks are mandatory and fail closed.
pub async fn read_authenticated_envelope<R>(
    reader: &mut R,
    key: &[u8],
    expected_receiver_node: &str,
    expected_receiver_session: &str,
) -> Result<ActivationEnvelope>
where
    R: AsyncRead + Unpin,
{
    let mut prefix = [0_u8; PREFIX_BYTES];
    reader
        .read_exact(&mut prefix)
        .await
        .context("reading activation frame length")?;
    let length = u32::from_be_bytes(prefix) as usize;
    if length == 0 || length > MAX_ACTIVATION_ENVELOPE_BYTES {
        bail!("activation envelope frame length exceeds limit");
    }

    let mut bytes = vec![0_u8; length];
    reader
        .read_exact(&mut bytes)
        .await
        .context("reading activation envelope")?;
    let envelope: ActivationEnvelope =
        serde_json::from_slice(&bytes).context("decoding activation envelope")?;
    envelope.validate()?;
    if !envelope.verify(key)? {
        bail!("activation envelope authentication failed");
    }
    if envelope.receiver_node_id != expected_receiver_node
        || envelope.receiver_session_id != expected_receiver_session
    {
        bail!("activation envelope is addressed to a different worker session");
    }
    Ok(envelope)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::activation::ACTIVATION_ENVELOPE_VERSION;
    use crate::tensor::{TensorDType, TensorDescriptor, TensorEncoding, TensorLayout};
    use uuid::Uuid;

    fn signed() -> ActivationEnvelope {
        let mut envelope = ActivationEnvelope {
            version: ACTIVATION_ENVELOPE_VERSION,
            request_id: Uuid::new_v4(),
            sender_node_id: "worker-a".into(),
            sender_session_id: "session-a".into(),
            receiver_node_id: "worker-b".into(),
            receiver_session_id: "session-b".into(),
            sequence: 1,
            layer_index: 3,
            allocation_lease_id: "00000000-0000-4000-8000-000000000001".into(),
            coordinator_node_id: "coordinator-a".into(),
            model_sha256: "cd".repeat(32),
            descriptor: TensorDescriptor {
                tensor_id: 1,
                name: "hidden".into(),
                dtype: TensorDType::F16,
                shape: vec![2, 4],
                layout: TensorLayout::RowMajor,
                encoding: TensorEncoding::Raw,
                byte_len: 16,
            },
            payload_len: 16,
            payload_sha256: "ab".repeat(32),
            auth_tag: Vec::new(),
        };
        envelope.sign(&[7; 32]).unwrap();
        envelope
    }

    #[tokio::test]
    async fn round_trip_authenticates_and_binds_recipient_before_body() {
        let envelope = signed();
        let (mut tx, mut rx) = tokio::io::duplex(4096);
        write_envelope(&mut tx, &envelope).await.unwrap();
        let decoded = read_authenticated_envelope(&mut rx, &[7; 32], "worker-b", "session-b")
            .await
            .unwrap();
        assert_eq!(decoded, envelope);
    }

    #[tokio::test]
    async fn rejects_oversized_prefix_before_body_allocation() {
        let (mut tx, mut rx) = tokio::io::duplex(16);
        tx.write_all(&((MAX_ACTIVATION_ENVELOPE_BYTES as u32) + 1).to_be_bytes())
            .await
            .unwrap();
        assert!(
            read_authenticated_envelope(&mut rx, &[7; 32], "worker-b", "session-b")
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn rejects_wrong_recipient_and_wrong_key() {
        let envelope = signed();
        let (mut tx, mut rx) = tokio::io::duplex(4096);
        write_envelope(&mut tx, &envelope).await.unwrap();
        assert!(
            read_authenticated_envelope(&mut rx, &[7; 32], "worker-c", "session-b")
                .await
                .is_err()
        );

        let (mut tx, mut rx) = tokio::io::duplex(4096);
        write_envelope(&mut tx, &envelope).await.unwrap();
        assert!(
            read_authenticated_envelope(&mut rx, &[8; 32], "worker-b", "session-b")
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn rejects_truncated_metadata() {
        let (mut tx, mut rx) = tokio::io::duplex(16);
        tx.write_all(&20_u32.to_be_bytes()).await.unwrap();
        tx.write_all(b"{}").await.unwrap();
        drop(tx);
        assert!(
            read_authenticated_envelope(&mut rx, &[7; 32], "worker-b", "session-b")
                .await
                .is_err()
        );
    }
}

/// Receive one verified payload with a wall-clock deadline. A timeout or any
/// verification error leaves the staging sink untrusted; callers must discard it.
pub async fn receive_verified_payload_with_timeout<R, W>(
    reader: &mut R,
    staging: &mut W,
    expected_len: u64,
    expected_sha256: &str,
    timeout: std::time::Duration,
) -> Result<()>
where
    R: AsyncRead + Unpin,
    W: AsyncWrite + Unpin,
{
    tokio::time::timeout(
        timeout,
        receive_verified_payload(reader, staging, expected_len, expected_sha256),
    )
    .await
    .context("activation payload transfer deadline exceeded")?
}

/// Maximum scratch buffer used while receiving one activation payload.
pub const ACTIVATION_COPY_BUFFER_BYTES: usize = 64 * 1024;

/// Copy exactly the declared payload length while calculating SHA-256.
///
/// The destination must be a private staging sink (for example, a newly-created
/// temporary file). Callers must not publish it unless this function succeeds.
/// Bytes beyond `expected_len` remain unread for the next protocol frame.
pub async fn receive_verified_payload<R, W>(
    reader: &mut R,
    staging: &mut W,
    expected_len: u64,
    expected_sha256: &str,
) -> Result<()>
where
    R: AsyncRead + Unpin,
    W: AsyncWrite + Unpin,
{
    use sha2::{Digest, Sha256};

    if expected_len == 0 || expected_len > crate::activation::MAX_ACTIVATION_PAYLOAD_BYTES {
        bail!("activation payload length is outside the permitted range");
    }
    if expected_sha256.len() != 64
        || !expected_sha256
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        bail!("activation payload digest is not canonical lowercase SHA-256");
    }

    let mut remaining = expected_len;
    let mut buffer = [0_u8; ACTIVATION_COPY_BUFFER_BYTES];
    let mut hasher = Sha256::new();

    while remaining > 0 {
        let count = usize::try_from(remaining.min(buffer.len() as u64))?;
        reader
            .read_exact(&mut buffer[..count])
            .await
            .context("reading activation payload")?;
        hasher.update(&buffer[..count]);
        staging
            .write_all(&buffer[..count])
            .await
            .context("writing activation staging payload")?;
        remaining -= count as u64;
    }

    let actual = format!("{:x}", hasher.finalize());
    if actual != expected_sha256 {
        bail!("activation payload SHA-256 mismatch");
    }
    staging
        .flush()
        .await
        .context("flushing activation staging payload")?;
    Ok(())
}

#[cfg(test)]
mod payload_tests {
    use super::*;
    use sha2::{Digest, Sha256};
    use std::io::Cursor;

    #[tokio::test]
    async fn streams_payload_larger_than_copy_buffer() {
        let payload = vec![0x5a; ACTIVATION_COPY_BUFFER_BYTES * 2 + 17];
        let digest = format!("{:x}", Sha256::digest(&payload));
        let mut reader = Cursor::new(payload.clone());
        let (mut staging, mut staged_reader) = tokio::io::duplex(payload.len() + 1);

        receive_verified_payload(&mut reader, &mut staging, payload.len() as u64, &digest)
            .await
            .unwrap();
        drop(staging);

        let mut staged = Vec::new();
        staged_reader.read_to_end(&mut staged).await.unwrap();
        assert_eq!(staged, payload);
        assert_eq!(reader.position(), payload.len() as u64);
    }

    #[tokio::test]
    async fn rejects_truncated_payload() {
        let payload = b"short";
        let digest = format!("{:x}", Sha256::digest(payload));
        let mut reader = Cursor::new(payload);
        let (mut staging, _staged_reader) = tokio::io::duplex(64);
        assert!(
            receive_verified_payload(&mut reader, &mut staging, 10, &digest)
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn enforces_payload_deadline() {
        let (_tx, mut rx) = tokio::io::duplex(64);
        let (mut staging, _staged_reader) = tokio::io::duplex(64);
        let result = receive_verified_payload_with_timeout(
            &mut rx,
            &mut staging,
            8,
            &"00".repeat(32),
            std::time::Duration::from_millis(10),
        )
        .await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn rejects_digest_mismatch() {
        let payload = b"payload";
        let mut reader = Cursor::new(payload);
        let (mut staging, _staged_reader) = tokio::io::duplex(64);
        assert!(receive_verified_payload(
            &mut reader,
            &mut staging,
            payload.len() as u64,
            &"00".repeat(32)
        )
        .await
        .is_err());
    }
}
