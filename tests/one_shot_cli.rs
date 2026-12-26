use std::fs;
use std::process::Command;

#[test]
fn one_shot_request_file_needs_no_music_database_and_keeps_environment_private() {
    let path = std::env::temp_dir().join(format!("bliss-guidance-request-{}.json", std::process::id()));
    let request = serde_json::json!({
        "request_version":"unsupported", "job_id":"mix", "request_id":"r", "deadline_ms":1000,
        "provider":{"provider_id":"fixture", "program":"not-started"},
        "policy":{}, "context":{"scope":"global"}, "candidates":[]
    });
    fs::write(&path, serde_json::to_vec(&request).unwrap()).unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_bliss-mixer"))
        .arg("--guidance-request").arg(&path)
        .env("BLISS_TEST_PRIVATE_VALUE", "not-for-the-output")
        .output().unwrap();
    fs::remove_file(&path).unwrap();
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    assert!(!String::from_utf8_lossy(&result.stdout).contains("not-for-the-output"));
    let response: serde_json::Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(response["reader_lifecycle_v1"], "not_started");
    assert_eq!(response["valid"], false);
}
