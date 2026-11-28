use super::*;
use crate::vectordb::config::BackendKind;

fn identity(fingerprint: &str) -> BackendIdentity {
    BackendIdentity {
        backend: BackendKind::Local,
        embedding_fingerprint: fingerprint.to_owned(),
        dimensions: 4096,
        namespace: "default".into(),
    }
}

#[test]
fn changed_embedding_fingerprint_is_rejected_with_a_force_hint() {
    let dir = tempfile::tempdir().unwrap();
    let stored = identity("litellm-oldhash");
    write_identity(dir.path(), &stored, 0).unwrap();

    let error = load_and_validate(dir.path(), &identity("litellm-newhash"), false)
        .expect_err("a changed embedding fingerprint must not reuse the index");
    let text = format!("{error:#}");
    assert!(text.contains("embedding=litellm-oldhash"), "{text}");
    assert!(text.contains("embedding=litellm-newhash"), "{text}");
    assert!(text.contains("--force"), "{text}");

    let generation = load_and_validate(dir.path(), &stored, false).unwrap();
    assert_eq!(generation, 0);
}

#[test]
fn missing_identity_is_adopted_and_a_partial_identity_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let expected = identity("litellm-hash");
    assert_eq!(load_and_validate(dir.path(), &expected, true).unwrap(), 0);

    let metadata = dir.path().join("metadata.json");
    let mut data: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&metadata).unwrap()).unwrap();
    data.as_object_mut().unwrap().remove(KEY_DIMENSIONS);
    std::fs::write(&metadata, serde_json::to_vec(&data).unwrap()).unwrap();

    let error = load_and_validate(dir.path(), &expected, false)
        .expect_err("a partial identity must be rejected");
    assert!(format!("{error:#}").contains("incomplete"));
}
