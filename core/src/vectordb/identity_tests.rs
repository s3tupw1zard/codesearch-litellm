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
fn previous_release_openai_metadata_validates_without_force_and_litellm_rejects_it() {
    use crate::embed::EmbedConfig;
    use sha2::{Digest, Sha256};

    let openai = EmbedConfig {
        embed_provider: Some("openai".into()),
        embed_base_url: Some("http://localhost:4000/v1".into()),
        embed_dimensions: Some(4096),
        embed_query_prefix: "query: ".into(),
        embed_document_prefix: "document: ".into(),
        model: "bedrock/model".into(),
        ..Default::default()
    };
    // The exact identity array the pre-LiteLLM release hashed.
    let legacy = serde_json::json!([
        "openai",
        openai.model,
        openai.embed_dimensions,
        openai.embed_query_prefix,
        openai.embed_document_prefix,
        openai.embed_max_input_bytes
    ]);
    let hex = Sha256::digest(legacy.to_string().as_bytes())
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    let legacy_fingerprint = format!("openai-{hex}");
    assert_eq!(openai.fingerprint(), legacy_fingerprint);

    let dir = tempfile::tempdir().unwrap();
    write_identity(dir.path(), &identity(&legacy_fingerprint), 0).unwrap();
    assert_eq!(
        load_and_validate(dir.path(), &identity(&openai.fingerprint()), false)
            .expect("a legacy openai index must keep opening without --force"),
        0
    );

    let litellm = EmbedConfig {
        embed_provider: Some("litellm".into()),
        ..openai
    };
    let error = load_and_validate(dir.path(), &identity(&litellm.fingerprint()), false)
        .expect_err("a litellm configuration must not adopt an openai index");
    let text = format!("{error:#}");
    assert!(text.contains(&legacy_fingerprint), "{text}");
    assert!(text.contains(&litellm.fingerprint()), "{text}");
    assert!(text.contains("--force"), "{text}");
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
