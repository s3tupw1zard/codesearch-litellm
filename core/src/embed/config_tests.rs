use super::*;

fn remote() -> EmbedConfig {
    EmbedConfig {
        embed_provider: Some("openai".into()),
        embed_base_url: Some("http://localhost:4000/v1".into()),
        model: "bedrock/model".into(),
        ..Default::default()
    }
}

#[test]
fn explicit_endpoint_and_safe_url_required() {
    for url in [
        None,
        Some("https://user:secret@localhost/v1"),
        Some("https://localhost/v1?key=secret"),
        Some("file:///v1"),
    ] {
        let config = EmbedConfig {
            embed_base_url: url.map(str::to_owned),
            ..remote()
        };
        let error = config.validate().unwrap_err().to_string();
        assert!(!error.contains("secret"));
    }
    assert_eq!(
        remote().endpoint().unwrap().as_str(),
        "http://localhost:4000/v1/embeddings"
    );
}

#[test]
fn transforms_truncate_on_utf8_boundary_and_isolate_identity() {
    let config = EmbedConfig {
        embed_query_prefix: "Q:".into(),
        embed_document_prefix: "D:".into(),
        embed_max_input_bytes: 5,
        ..remote()
    };
    assert_eq!(config.transform("ééé", true), "Q:é");
    assert_eq!(config.transform("ééé", false), "D:é");
    assert_ne!(config.fingerprint(), remote().fingerprint());
    assert!(!config.fingerprint().contains('/'));
}

#[test]
fn openai_fingerprint_is_byte_identical_to_the_previous_release() {
    let config = EmbedConfig {
        embed_dimensions: Some(4096),
        embed_query_prefix: "query: ".into(),
        embed_document_prefix: "document: ".into(),
        ..remote()
    };
    // Deliberately reimplement the pre-LiteLLM formula here instead of calling
    // the production helper: a shared helper would keep passing if both sides
    // drifted together.
    let legacy = serde_json::json!([
        "openai",
        config.model,
        config.embed_dimensions,
        config.embed_query_prefix,
        config.embed_document_prefix,
        config.embed_max_input_bytes
    ]);
    let hex = Sha256::digest(legacy.to_string().as_bytes())
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    assert_eq!(config.fingerprint(), format!("openai-{hex}"));

    // Same model and transformations, different provider: the litellm identity
    // is deliberately distinct and names its own provider prefix.
    let litellm = EmbedConfig {
        embed_provider: Some("litellm".into()),
        ..config.clone()
    };
    assert_ne!(litellm.fingerprint(), config.fingerprint());
    assert!(litellm.fingerprint().starts_with("litellm-"));
}

#[test]
fn litellm_is_a_remote_provider_with_its_own_fingerprint_identity() {
    let openai = EmbedConfig {
        embed_dimensions: Some(4096),
        ..remote()
    };
    let litellm = EmbedConfig {
        embed_provider: Some("litellm".into()),
        ..openai.clone()
    };
    assert!(litellm.remote() && litellm.validate().is_ok());
    assert_eq!(litellm.provider(), "litellm");
    assert!(litellm.fingerprint().starts_with("litellm-"));
    assert!(openai.fingerprint().starts_with("openai-"));
    assert_ne!(litellm.fingerprint(), openai.fingerprint());

    let mut changed = litellm.clone();
    changed.embed_dimensions = Some(1024);
    assert_ne!(changed.fingerprint(), litellm.fingerprint());
    let mut changed = litellm.clone();
    changed.embed_query_prefix = "Instruct: search\nQuery: ".into();
    assert_ne!(changed.fingerprint(), litellm.fingerprint());
    let mut changed = litellm.clone();
    changed.embed_document_prefix = "passage: ".into();
    assert_ne!(changed.fingerprint(), litellm.fingerprint());
}

#[test]
fn api_key_is_configured_only_as_an_environment_variable_name() {
    for bad in ["", "KEY-WITH-DASH", "SOME KEY", "key=value"] {
        let config = EmbedConfig {
            embed_api_key_env: bad.into(),
            ..remote()
        };
        assert!(config.validate().is_err(), "accepted key env name {bad:?}");
    }
    let config = EmbedConfig {
        embed_api_key_env: "QA_LITELLM_EMBED_KEY".into(),
        ..remote()
    };
    assert!(config.validate().is_ok());
    assert_eq!(config.api_key_env(), "QA_LITELLM_EMBED_KEY");
}

#[test]
#[serial_test::serial]
fn secret_value_never_reaches_config_fingerprint_or_metadata_json() {
    let _env = crate::testing::EnvRestore::set(&[("QA_FINGERPRINT_SECRET", "top-secret-value")]);
    let config = EmbedConfig {
        embed_provider: Some("litellm".into()),
        embed_dimensions: Some(4096),
        embed_query_prefix: "query: ".into(),
        embed_document_prefix: "document: ".into(),
        embed_api_key_env: "QA_FINGERPRINT_SECRET".into(),
        ..remote()
    };
    config.validate().unwrap();
    let serialized = serde_json::to_string(&config).unwrap();
    let debug = format!("{config:?}");
    for text in [
        serialized.as_str(),
        debug.as_str(),
        config.fingerprint().as_str(),
    ] {
        assert!(!text.contains("top-secret-value"));
    }
    assert!(serialized.contains("QA_FINGERPRINT_SECRET"));
}
