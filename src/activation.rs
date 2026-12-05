//! Authenticated metadata contract for inter-worker activation frames.
//!
//! Activation payload bytes are intentionally not carried by this JSON envelope.
//! A future bounded TCP data channel streams exactly `payload_len` bytes and
//! verifies `payload_sha256` before exposing them to a runtime adapter. This
//! module does not execute code or alter the existing 32-byte UDP tensor header.
use anyhow::{bail, Result};
use hmac::{Hmac, Mac};
use serde::{Deserialize, Serialize};
use sha2::Sha256;
use uuid::Uuid;

use crate::tensor::TensorDescriptor;

type HmacSha256 = Hmac<Sha256>;

pub const ACTIVATION_ENVELOPE_VERSION: u8 = 1;
pub const MAX_ACTIVATION_ENVELOPE_BYTES: usize = 64 * 1024;
/// Hard upper bound for one activation payload. Runtime-specific limits should
/// normally be substantially lower and are checked separately by the receiver.
pub const MAX_ACTIVATION_PAYLOAD_BYTES: u64 = 1024 * 1024 * 1024;
const MAX_ID_BYTES: usize = 64;

/// Signed description of one intermediate tensor moving between two workers.
/// The request UUID and monotonically increasing per-sender sequence let the
/// receiver bind the payload to a single inference step and reject replays.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ActivationEnvelope {
    pub version: u8,
    pub request_id: Uuid,
    pub sender_node_id: String,
    pub sender_session_id: String,
    pub receiver_node_id: String,
    pub receiver_session_id: String,
    pub sequence: u64,
    pub layer_index: u32,
    pub descriptor: TensorDescriptor,
    pub payload_len: u64,
    /// Lowercase hexadecimal SHA-256 of the exact streamed payload.
    pub payload_sha256: String,
    /// HMAC-SHA256 over the envelope with this field empty.
    pub auth_tag: Vec<u8>,
}

impl ActivationEnvelope {
    pub fn validate(&self) -> Result<()> {
        if self.version != ACTIVATION_ENVELOPE_VERSION {
            bail!("unsupported activation envelope version");
        }
        for (label, value) in [
            ("sender node ID", &self.sender_node_id),
            ("sender session ID", &self.sender_session_id),
            ("receiver node ID", &self.receiver_node_id),
            ("receiver session ID", &self.receiver_session_id),
        ] {
            if value.trim().is_empty() || value.len() > MAX_ID_BYTES {
                bail!("{label} must be non-empty and at most {MAX_ID_BYTES} bytes");
            }
        }
        if self.sender_node_id == self.receiver_node_id
            && self.sender_session_id == self.receiver_session_id
        {
            bail!("activation sender and receiver must be distinct worker sessions");
        }
        if self.sequence == 0 {
            bail!("activation sequence must be nonzero");
        }
        self.descriptor.validate()?;
        if self.payload_len != self.descriptor.byte_len
            || self.payload_len == 0
            || self.payload_len > MAX_ACTIVATION_PAYLOAD_BYTES
        {
            bail!("activation payload length does not match the bounded tensor descriptor");
        }
        if self.payload_sha256.len() != 64
            || !self.payload_sha256.bytes().all(|b| b.is_ascii_hexdigit())
        {
            bail!("activation payload SHA-256 must be 64 hexadecimal characters");
        }
        if self.auth_tag.len() != 32 {
            bail!("activation envelope requires a 32-byte HMAC-SHA256 tag");
        }
        let encoded = serde_json::to_vec(self)?;
        if encoded.len() > MAX_ACTIVATION_ENVELOPE_BYTES {
            bail!("activation envelope exceeds metadata size limit");
        }
        Ok(())
    }

    /// Sign after all fields except auth_tag have been populated.
    pub fn sign(&mut self, key: &[u8]) -> Result<()> {
        self.auth_tag.clear();
        let bytes = serde_json::to_vec(self)?;
        let mut mac = HmacSha256::new_from_slice(key)?;
        mac.update(&bytes);
        self.auth_tag = mac.finalize().into_bytes().to_vec();
        self.validate()
    }

    pub fn verify(&self, key: &[u8]) -> Result<bool> {
        self.validate()?;
        let mut unsigned = self.clone();
        unsigned.auth_tag.clear();
        let bytes = serde_json::to_vec(&unsigned)?;
        let mut mac = HmacSha256::new_from_slice(key)?;
        mac.update(&bytes);
        Ok(mac.verify_slice(&self.auth_tag).is_ok())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::{TensorDType, TensorEncoding, TensorLayout};

    fn envelope() -> ActivationEnvelope {
        let descriptor = TensorDescriptor {
            tensor_id: 19,
            name: "hidden_states".into(),
            dtype: TensorDType::F16,
            shape: vec![2, 4],
            layout: TensorLayout::RowMajor,
            encoding: TensorEncoding::Raw,
            byte_len: 16,
        };
        ActivationEnvelope {
            version: ACTIVATION_ENVELOPE_VERSION,
            request_id: Uuid::new_v4(),
            sender_node_id: "worker-a".into(),
            sender_session_id: "session-a".into(),
            receiver_node_id: "worker-b".into(),
            receiver_session_id: "session-b".into(),
            sequence: 1,
            layer_index: 12,
            descriptor,
            payload_len: 16,
            payload_sha256: "ab".repeat(32),
            auth_tag: Vec::new(),
        }
    }

    #[test]
    fn signed_envelope_verifies_and_binds_worker_sessions() {
        let key = [0x5a; 32];
        let mut value = envelope();
        value.sign(&key).unwrap();
        assert!(value.verify(&key).unwrap());
        assert!(!value.verify(&[0x33; 32]).unwrap());
        value.receiver_session_id = "different-session".into();
        assert!(!value.verify(&key).unwrap());
    }

    #[test]
    fn rejects_replay_sequence_and_payload_descriptor_mismatch() {
        let mut value = envelope();
        value.sequence = 0;
        assert!(value.validate().is_err());
        let mut value = envelope();
        value.payload_len += 1;
        assert!(value.validate().is_err());
    }

    #[test]
    fn rejects_invalid_digest_and_same_worker_session() {
        let mut value = envelope();
        value.payload_sha256 = "not-a-digest".into();
        assert!(value.validate().is_err());
        let mut value = envelope();
        value.receiver_node_id = value.sender_node_id.clone();
        value.receiver_session_id = value.sender_session_id.clone();
        assert!(value.validate().is_err());
    }
}
