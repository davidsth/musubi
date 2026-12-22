//! Single-transfer TCP activation worker listener.
//!
//! This listener is deliberately sequential: at most one peer can occupy the
//! receiver at a time. Per-connection metadata and payload deadlines prevent a
//! peer from holding the listener indefinitely.
use anyhow::{Context, Result};
use std::{path::PathBuf, time::Duration};
use tokio::net::TcpListener;

use std::sync::Arc;
use tokio::sync::Mutex;
use crate::{
    allocation::NodeAllocationBook,
    activation::ActivationReplayGuard,
    activation_receiver::receive_activation_file,
};

/// Serve authenticated activation transfers until the listener is closed.
///
/// The destination directory must be trusted and writable only by this
/// process. One connection is processed at a time; excess connections remain
/// in the OS accept queue. Failed peers are logged without stopping the
/// listener.
pub async fn serve_activation_listener(
    listener: TcpListener,
    key: Vec<u8>,
    receiver_node: String,
    receiver_session: String,
    directory: PathBuf,
    deadline: Duration,
    mut replay: ActivationReplayGuard,
    allocation_book: Arc<Mutex<NodeAllocationBook>>,
) -> Result<()> {
    tokio::fs::create_dir_all(&directory)
        .await
        .context("creating activation store directory")?;

    loop {
        let (mut stream, peer) = listener.accept().await?;
        let destination = directory.join(format!("{}.activation", uuid::Uuid::new_v4()));
        match receive_activation_file(
            &mut stream,
            &key,
            &receiver_node,
            &receiver_session,
            &mut replay,
            &destination,
            deadline,
            Some(allocation_book.clone()),
        )
        .await
        {
            Ok(envelope) => eprintln!(
                "accepted activation request {} layer {} from {} ({} bytes)",
                envelope.request_id, envelope.layer_index, peer, envelope.payload_len
            ),
            Err(error) => eprintln!("rejected activation transfer from {peer}: {error:#}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        activation::{ActivationEnvelope, ACTIVATION_ENVELOPE_VERSION},
        activation_stream::write_envelope,
        tensor::{TensorDType, TensorDescriptor, TensorEncoding, TensorLayout},
    };
    use sha2::{Digest, Sha256};
    use tokio::{io::AsyncWriteExt, net::TcpStream};

    #[tokio::test]
    async fn tcp_listener_publishes_authenticated_payload() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let directory = std::env::temp_dir()
            .join(format!("aitp-listener-{}", uuid::Uuid::new_v4()));
        let service_dir = directory.clone();
        let service = tokio::spawn(async move {
            serve_activation_listener(
                listener,
                vec![9; 32],
                "node-b".into(),
                "session-b".into(),
                service_dir,
                Duration::from_secs(2),
                ActivationReplayGuard::default(),
                Arc::new(Mutex::new(NodeAllocationBook::default())),
            )
            .await
        });

        let payload = b"two-process-activation-payload";
        let mut envelope = ActivationEnvelope {
            version: ACTIVATION_ENVELOPE_VERSION,
            request_id: uuid::Uuid::new_v4(),
            sender_node_id: "node-a".into(),
            sender_session_id: "session-a".into(),
            receiver_node_id: "node-b".into(),
            receiver_session_id: "session-b".into(),
            sequence: 1,
            layer_index: 4,
            allocation_lease_id: "00000000-0000-4000-8000-000000000001".into(),
            coordinator_node_id: "coordinator-a".into(),
            model_sha256: "cd".repeat(32),
            descriptor: TensorDescriptor {
                tensor_id: 7,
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
        envelope.sign(&[9; 32]).unwrap();

        let mut sender = TcpStream::connect(address).await.unwrap();
        write_envelope(&mut sender, &envelope).await.unwrap();
        sender.write_all(payload).await.unwrap();
        sender.shutdown().await.unwrap();

        let mut published = false;
        for _ in 0..100 {
            if let Ok(mut entries) = tokio::fs::read_dir(&directory).await {
                if let Some(entry) = entries.next_entry().await.unwrap() {
                    let bytes = tokio::fs::read(entry.path()).await.unwrap();
                    assert_eq!(bytes, payload);
                    published = true;
                    break;
                }
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        service.abort();
        let _ = service.await;
        assert!(published, "listener did not publish the verified activation");
        tokio::fs::remove_dir_all(directory).await.unwrap();
    }
}
