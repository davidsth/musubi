//! Regression coverage for leases revoked while an activation payload is in flight.
use crate::{
    activation::{ActivationEnvelope, ActivationReplayGuard, ACTIVATION_ENVELOPE_VERSION},
    activation_receiver::receive_activation_file,
    activation_stream::write_envelope,
    allocation::NodeAllocationBook,
    auth,
    control::{AllocationPrepare, AllocationRelease, CONTROL_VERSION},
    tensor::{TensorDType, TensorDescriptor, TensorEncoding, TensorLayout},
};
use sha2::{Digest, Sha256};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::{io::AsyncWriteExt, sync::Mutex};

#[tokio::test]
async fn revoked_lease_during_payload_transfer_prevents_publication() {
    const KEY: [u8; 32] = [0x5a; 32];
    let coordinator = uuid::Uuid::new_v4().to_string();
    let receiver = uuid::Uuid::new_v4().to_string();
    let session = uuid::Uuid::new_v4().to_string();
    let lease_id = uuid::Uuid::new_v4().to_string();
    let model_sha256 = "ab".repeat(32);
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
    let allocation_book = Arc::new(Mutex::new(book));

    let payload = b"activation-revoked-mid-transfer";
    let mut envelope = ActivationEnvelope {
        version: ACTIVATION_ENVELOPE_VERSION,
        request_id: uuid::Uuid::new_v4(),
        sender_node_id: uuid::Uuid::new_v4().to_string(),
        sender_session_id: uuid::Uuid::new_v4().to_string(),
        receiver_node_id: receiver.clone(),
        receiver_session_id: session.clone(),
        sequence: 1,
        layer_index: 2,
        allocation_lease_id: lease_id.clone(),
        coordinator_node_id: coordinator.clone(),
        model_sha256,
        descriptor: TensorDescriptor {
            tensor_id: 9,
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
    envelope.sign(&KEY).unwrap();

    let directory = std::env::temp_dir().join(format!("aitp-revocation-{}", uuid::Uuid::new_v4()));
    tokio::fs::create_dir_all(&directory).await.unwrap();
    let destination = directory.join("must-not-publish.activation");
    let (mut tx, mut rx) = tokio::io::duplex(4096);
    let service_book = allocation_book.clone();
    let service_destination = destination.clone();
    let receiver_task = tokio::spawn(async move {
        let mut replay = ActivationReplayGuard::default();
        let result = receive_activation_file(
            &mut rx,
            &KEY,
            &receiver,
            &session,
            &mut replay,
            &service_destination,
            Duration::from_secs(3),
            Some(service_book),
        )
        .await;
        (result, replay.tracked_sessions())
    });

    write_envelope(&mut tx, &envelope).await.unwrap();
    // Wait until authenticated admission has created its private staging file.
    tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            let mut entries = tokio::fs::read_dir(&directory).await.unwrap();
            if entries.next_entry().await.unwrap().is_some() {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("receiver never entered payload staging");

    let mut release = AllocationRelease {
        version: CONTROL_VERSION,
        coordinator_node_id: coordinator,
        target_node_id: receiver_for_release(&envelope),
        target_session_id: envelope.receiver_session_id.clone(),
        lease_id,
        auth_tag: Vec::new(),
    };
    auth::sign_allocation_release(&mut release, &KEY).unwrap();
    allocation_book
        .lock()
        .await
        .release(
            &release,
            &envelope.receiver_node_id,
            &envelope.receiver_session_id,
            &KEY,
            Instant::now(),
        )
        .unwrap();

    tx.write_all(payload).await.unwrap();
    tx.shutdown().await.unwrap();
    let (result, replay_count) = receiver_task.await.unwrap();
    assert!(
        result.is_err(),
        "revoked allocation must reject publication"
    );
    assert_eq!(
        replay_count, 0,
        "rejected activation must not consume replay state"
    );
    assert!(tokio::fs::symlink_metadata(&destination).await.is_err());
    let mut entries = tokio::fs::read_dir(&directory).await.unwrap();
    assert!(
        entries.next_entry().await.unwrap().is_none(),
        "staging file must be cleaned"
    );
    tokio::fs::remove_dir_all(directory).await.unwrap();
}

fn receiver_for_release(envelope: &ActivationEnvelope) -> String {
    envelope.receiver_node_id.clone()
}
