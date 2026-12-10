use bliss_playlist_guidance_spi::{
    Diagnostics, GuidanceHostRequestV1, GuidanceHostResponseV1, GuidanceRequest, GuidanceResponse,
    GuidanceSignal, SelectionTraceCandidate, SelectionTraceContribution, SelectionTraceV1,
    SPI_VERSION,
};
use serde_json::Value;
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

const HOST_NAME: &str = "bliss-mixer";
const LOG_EVENTS_KEY: &str = "log_events_v1";
const LOG_EVENT_VERSION: &str = "guidance_log_event_v1";
const MAX_LOG_EVENTS: usize = 64;
const MAX_LOG_EVENT_BYTES: usize = 16 * 1024;

pub fn capabilities() -> Value {
    serde_json::json!({ "bounded_signal_families_v1": true })
}

pub fn score(request: GuidanceHostRequestV1) -> GuidanceHostResponseV1 {
    match run_provider_session(&request) {
        Ok((signals, diagnostics)) => GuidanceHostResponseV1 {
            response_version: "guidance_host_response_v1".into(),
            valid: true,
            selection_trace: Some(selection_trace(&request, &signals)),
            signals,
            diagnostics,
            diagnostic: String::new(),
        },
        Err(diagnostic) => GuidanceHostResponseV1 {
            response_version: "guidance_host_response_v1".into(),
            valid: false,
            signals: vec![],
            diagnostics: Diagnostics::default(),
            selection_trace: None,
            diagnostic,
        },
    }
}

fn run_provider_session(
    request: &GuidanceHostRequestV1,
) -> Result<(Vec<GuidanceSignal>, Diagnostics), String> {
    if request.request_version != "guidance_host_request_v1" {
        return Err("unsupported guidance host request version".into());
    }
    if request.provider.program.is_empty() {
        return Err("provider program is missing".into());
    }
    let mut command = Command::new(&request.provider.program);
    command
        .args(&request.provider.argv)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    let mut child = command
        .spawn()
        .map_err(|error| format!("provider could not be started: {error}"))?;
    let stdin = child.stdin.take().ok_or("provider stdin is unavailable")?;
    let stdout = child
        .stdout
        .take()
        .ok_or("provider stdout is unavailable")?;
    let worker_request = request.clone();
    let (sender, receiver) = mpsc::sync_channel(1);
    std::thread::spawn(move || {
        let result = exchange_session(stdin, stdout, &worker_request);
        let _ = sender.send(result);
    });
    let timeout = Duration::from_millis(request.deadline_ms.max(1));
    let started = Instant::now();
    let result = match receiver.recv_timeout(timeout) {
        Ok(Ok(result)) => result,
        Ok(Err(error)) => {
            let _ = child.kill();
            let _ = child.wait();
            return Err(error);
        }
        Err(error) => {
            let _ = child.kill();
            let _ = child.wait();
            return match error {
                mpsc::RecvTimeoutError::Timeout => {
                    Err("provider session exceeded its deadline".into())
                }
                _ => Err(format!("provider session failed: {error}")),
            };
        }
    };
    loop {
        match child.try_wait() {
            Ok(Some(_)) => return Ok(result),
            Ok(None) if started.elapsed() < timeout => {
                std::thread::sleep(
                    Duration::from_millis(10).min(timeout.saturating_sub(started.elapsed())),
                );
            }
            Ok(None) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err("provider session exceeded its deadline".into());
            }
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("provider process wait failed: {error}"));
            }
        }
    }
}

fn exchange_session(
    mut stdin: impl Write,
    stdout: impl std::io::Read,
    request: &GuidanceHostRequestV1,
) -> Result<(Vec<GuidanceSignal>, Diagnostics), String> {
    let mut stdout = BufReader::new(stdout);
    let manifest = exchange(
        &mut stdin,
        &mut stdout,
        &GuidanceRequest::Describe {
            spi_version: SPI_VERSION,
            protocol: None,
            supported_scopes: None,
            supported_host_policies: None,
            preparation_capabilities: None,
        },
    )?;
    match manifest {
        GuidanceResponse::Manifest(manifest)
            if manifest.provider_id == request.provider.provider_id
                && manifest.spi_version == SPI_VERSION => {}
        GuidanceResponse::Manifest(_) => {
            return Err("provider manifest does not match configuration".into())
        }
        _ => return Err("provider did not return a manifest".into()),
    }
    let prepared_diagnostics = match exchange(
        &mut stdin,
        &mut stdout,
        &GuidanceRequest::Prepare {
            spi_version: SPI_VERSION,
            job_id: request.job_id.clone(),
            options: request.provider.options.clone(),
            artifacts: request.provider.artifacts.clone(),
            resources: request.provider.resources.clone(),
            anchors: request.anchors.clone(),
        },
    )? {
        GuidanceResponse::Prepared {
            provider_id,
            diagnostics,
            ..
        } if provider_id == request.provider.provider_id => diagnostics,
        _ => return Err("provider did not return matching prepared".into()),
    };
    let scores = exchange(
        &mut stdin,
        &mut stdout,
        &GuidanceRequest::Score {
            spi_version: SPI_VERSION,
            request_id: request.request_id.clone(),
            context: request.context.clone(),
            candidates: request.candidates.clone(),
        },
    )?;
    let (signals, mut diagnostics) = match scores {
        GuidanceResponse::Scores {
            provider_id,
            request_id,
            signals,
            diagnostics,
        } if provider_id == request.provider.provider_id && request_id == request.request_id => {
            (signals, diagnostics)
        }
        _ => return Err("provider did not return matching scores".into()),
    };
    merge_log_events(&prepared_diagnostics, &mut diagnostics);
    expect_provider(
        exchange(
            &mut stdin,
            &mut stdout,
            &GuidanceRequest::Close {
                spi_version: SPI_VERSION,
            },
        )?,
        "closed",
        &request.provider.provider_id,
    )?;
    Ok((signals, diagnostics))
}

fn merge_log_events(source: &Diagnostics, target: &mut Diagnostics) {
    let mut events = extract_log_events(source);
    events.extend(extract_log_events(target));
    events.truncate(MAX_LOG_EVENTS);
    if events.is_empty() {
        return;
    }
    let mut details = target
        .details
        .take()
        .unwrap_or_else(|| serde_json::json!({}));
    if !details.is_object() {
        details = serde_json::json!({ "provider_details": details });
    }
    details
        .as_object_mut()
        .unwrap()
        .insert(LOG_EVENTS_KEY.into(), Value::Array(events));
    target.details = Some(details);
}

fn extract_log_events(diagnostics: &Diagnostics) -> Vec<Value> {
    diagnostics
        .details
        .as_ref()
        .and_then(|details| details.get(LOG_EVENTS_KEY))
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|event| {
            event.get("event_version").and_then(Value::as_str) == Some(LOG_EVENT_VERSION)
                && serde_json::to_vec(event)
                    .map(|bytes| bytes.len() <= MAX_LOG_EVENT_BYTES)
                    .unwrap_or(false)
        })
        .take(MAX_LOG_EVENTS)
        .cloned()
        .collect()
}

fn exchange(
    stdin: &mut impl Write,
    stdout: &mut impl BufRead,
    request: &GuidanceRequest,
) -> Result<GuidanceResponse, String> {
    let line = bliss_playlist_guidance_spi::encode(request)
        .map_err(|error| format!("cannot encode provider request: {error}"))?;
    writeln!(stdin, "{line}").map_err(|error| format!("provider input write failed: {error}"))?;
    stdin
        .flush()
        .map_err(|error| format!("provider input flush failed: {error}"))?;
    let mut line = String::new();
    stdout
        .read_line(&mut line)
        .map_err(|error| format!("provider output read failed: {error}"))?;
    if line.is_empty() {
        return Err("provider ended without a response".into());
    }
    let response = bliss_playlist_guidance_spi::decode_response(&line)
        .map_err(|error| format!("provider returned invalid JSON: {error}; line={line:?}"))?;
    if let GuidanceResponse::Error { code, message, .. } = &response {
        return Err(format!("provider error {code}: {message}"));
    }
    Ok(response)
}

fn expect_provider(
    response: GuidanceResponse,
    expected: &str,
    provider_id: &str,
) -> Result<(), String> {
    let matches = match response {
        GuidanceResponse::Prepared {
            provider_id: actual,
            ..
        } if expected == "prepared" => actual == provider_id,
        GuidanceResponse::Closed {
            provider_id: actual,
        } if expected == "closed" => actual == provider_id,
        _ => false,
    };
    matches
        .then_some(())
        .ok_or_else(|| format!("provider did not return matching {expected}"))
}

pub fn selection_trace(
    request: &GuidanceHostRequestV1,
    signals: &[GuidanceSignal],
) -> SelectionTraceV1 {
    let mut by_candidate = BTreeMap::<&str, Vec<&GuidanceSignal>>::new();
    for signal in signals {
        by_candidate
            .entry(signal.candidate_id.as_str())
            .or_default()
            .push(signal);
    }
    let mut family_weights = BTreeMap::<(&str, &str), f64>::new();
    for signal in signals {
        if signal.confidence <= 0.0 {
            continue;
        }
        if let Some(family) = signal_family(signal) {
            *family_weights
                .entry((&signal.candidate_id, family))
                .or_default() += influence(&request.policy, signal).abs();
        }
    }
    let candidates = request
        .candidates
        .iter()
        .map(|candidate| SelectionTraceCandidate {
            candidate_id: candidate.candidate_id.clone(),
            bliss_similarity: None,
            guidance: by_candidate
                .remove(candidate.candidate_id.as_str())
                .unwrap_or_default()
                .into_iter()
                .map(|signal| SelectionTraceContribution {
                    channel: signal.channel.clone(),
                    score: signal.score.clamp(-1.0, 1.0),
                    confidence: signal.confidence.clamp(0.0, 1.0),
                    contribution: contribution(&request.policy, signal)
                        / signal_family(signal)
                            .and_then(|family| {
                                family_weights.get(&(signal.candidate_id.as_str(), family))
                            })
                            .copied()
                            .unwrap_or(1.0)
                            .max(1.0),
                    observation: signal.observation.clone(),
                })
                .collect(),
            final_score: None,
            dominant_boost: None,
            stochastic_key: None,
            cutoff: None,
        })
        .collect();
    SelectionTraceV1 {
        trace_version: "selection_trace_v1".into(),
        provider_id: request.provider.provider_id.clone(),
        host: HOST_NAME.into(),
        policy: request.policy.clone(),
        candidates,
    }
}

fn contribution(policy: &Value, signal: &GuidanceSignal) -> f64 {
    influence(policy, signal) * signal.score.clamp(-1.0, 1.0) * signal.confidence.clamp(0.0, 1.0)
}

fn influence(policy: &Value, signal: &GuidanceSignal) -> f64 {
    if !signal
        .channel
        .bytes()
        .all(|ch| ch.is_ascii_lowercase() || ch.is_ascii_digit() || ch == b'_')
    {
        return 0.0;
    }
    let key = format!("{}_influence", signal.channel);
    let influence = policy
        .get(&key)
        .and_then(Value::as_f64)
        .unwrap_or(0.0)
        .clamp(-100.0, 100.0);
    influence / 100.0
}

fn signal_family(signal: &GuidanceSignal) -> Option<&str> {
    signal
        .observation
        .as_ref()?
        .get("guidance_family_v1")?
        .as_str()
        .filter(|family| {
            !family.is_empty()
                && family.len() <= 64
                && family
                    .bytes()
                    .all(|ch| ch.is_ascii_lowercase() || ch.is_ascii_digit() || ch == b'_')
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use bliss_playlist_guidance_spi::{
        Anchor, Candidate, GuidanceHostRequestV1, GuidanceProviderConfig, GuidanceScope,
        GuidanceSignal, ScoreContext,
    };
    use serde_json::json;

    #[test]
    fn capability_metadata_identifies_bounded_signal_family_support() {
        assert_eq!(super::capabilities()["bounded_signal_families_v1"], true);
    }

    #[cfg(windows)]
    fn fixture_provider_command() -> (String, Vec<String>) {
        let manifest = r#"{"type":"manifest","spi_version":2,"provider_id":"library-signals-guidance","provider_version":"fixture","protocol":"bliss-guidance-jsonl-v2","capabilities":["global_candidate_guidance"],"channels":[]}"#;
        let prepared = r#"{"type":"prepared","provider_id":"library-signals-guidance","snapshot_id":null,"diagnostics":{"details":{"log_events_v1":[{"event_version":"guidance_log_event_v1","level":"info","phase":"prepare","event":"library_signals_prepared","provider_id":"library-signals-guidance"}]}}}"#;
        let scores = r#"{"type":"scores","provider_id":"library-signals-guidance","request_id":"dstm-candidate-pool","signals":[{"candidate_id":"file:///music/example.flac","channel":"playcount","scope":"global","score":-0.5,"confidence":1.0,"observation":{"playcount":2}}],"diagnostics":{"details":{"log_events_v1":[{"event_version":"guidance_log_event_v1","level":"debug","phase":"score","event":"library_signals_scored","provider_id":"library-signals-guidance"}]}}}"#;
        let closed = r#"{"type":"closed","provider_id":"library-signals-guidance"}"#;
        (
            "powershell.exe".into(),
            vec!["-NoProfile".into(), "-Command".into(), format!(
                "[Console]::WriteLine('{manifest}'); [Console]::WriteLine('{prepared}'); [Console]::WriteLine('{scores}'); [Console]::WriteLine('{closed}')",
            )],
        )
    }

    #[cfg(not(windows))]
    fn fixture_provider_command() -> (String, Vec<String>) {
        let transcript = concat!(
            "{\"type\":\"manifest\",\"spi_version\":2,\"provider_id\":\"library-signals-guidance\",\"provider_version\":\"fixture\",\"protocol\":\"bliss-guidance-jsonl-v2\",\"capabilities\":[\"global_candidate_guidance\"],\"channels\":[]}\n",
            "{\"type\":\"prepared\",\"provider_id\":\"library-signals-guidance\",\"snapshot_id\":null,\"diagnostics\":{\"details\":{\"log_events_v1\":[{\"event_version\":\"guidance_log_event_v1\",\"level\":\"info\",\"phase\":\"prepare\",\"event\":\"library_signals_prepared\",\"provider_id\":\"library-signals-guidance\"}]}}}\n",
            "{\"type\":\"scores\",\"provider_id\":\"library-signals-guidance\",\"request_id\":\"dstm-candidate-pool\",\"signals\":[{\"candidate_id\":\"file:///music/example.flac\",\"channel\":\"playcount\",\"scope\":\"global\",\"score\":-0.5,\"confidence\":1.0,\"observation\":{\"playcount\":2}}],\"diagnostics\":{\"details\":{\"log_events_v1\":[{\"event_version\":\"guidance_log_event_v1\",\"level\":\"debug\",\"phase\":\"score\",\"event\":\"library_signals_scored\",\"provider_id\":\"library-signals-guidance\"}]}}}\n",
            "{\"type\":\"closed\",\"provider_id\":\"library-signals-guidance\"}\n"
        );
        let mut responses = transcript.lines();
        let manifest = responses.next().unwrap();
        let prepared = responses.next().unwrap();
        let scores = responses.next().unwrap();
        let closed = responses.next().unwrap();
        (
            "sh".into(),
            vec![
                "-c".into(),
                format!(
                    "read _; printf '%s\\n' '{manifest}'; \
                     read _; printf '%s\\n' '{prepared}'; \
                     read _; printf '%s\\n' '{scores}'; \
                     read _; printf '%s\\n' '{closed}'"
                ),
            ],
        )
    }

    #[test]
    fn provider_that_remains_alive_after_close_cannot_exceed_deadline() {
        let (program, mut argv) = fixture_provider_command();
        #[cfg(windows)]
        argv.last_mut()
            .unwrap()
            .push_str("; Start-Sleep -Seconds 5");
        #[cfg(not(windows))]
        argv.last_mut().unwrap().push_str("; exec sleep 5");
        let started = std::time::Instant::now();
        let response = score(GuidanceHostRequestV1 {
            request_version: "guidance_host_request_v1".into(),
            job_id: "deadline-test".into(),
            request_id: "dstm-candidate-pool".into(),
            deadline_ms: 1_500,
            provider: GuidanceProviderConfig {
                provider_id: "library-signals-guidance".into(),
                program,
                argv,
                options: json!({}),
                artifacts: vec![],
                resources: vec![],
            },
            policy: json!({}),
            anchors: vec![],
            context: ScoreContext {
                scope: GuidanceScope::Global,
                left_anchor_id: None,
                right_anchor_id: None,
                context_track_ids: vec![],
            },
            candidates: vec![],
        });
        let elapsed = started.elapsed();
        assert!(!response.valid);
        assert_eq!(
            response.diagnostic,
            "provider session exceeded its deadline"
        );
        assert!(
            elapsed < Duration::from_secs(4),
            "provider exceeded deadline: {:?}",
            elapsed
        );
    }

    #[test]
    fn selection_trace_preserves_library_signal_observations_and_bounded_contributions() {
        let request = GuidanceHostRequestV1 {
            request_version: "guidance_host_request_v1".into(),
            job_id: "mix-42".into(),
            request_id: "dstm-candidate-pool".into(),
            deadline_ms: 500,
            provider: GuidanceProviderConfig {
                provider_id: "library-signals-guidance".into(),
                program: "/trusted/bliss-guidance-library-signals".into(),
                argv: vec![],
                options: json!({}),
                artifacts: vec![],
                resources: vec![],
            },
            policy: json!({ "playcount_influence": -80 }),
            anchors: vec![],
            context: ScoreContext {
                scope: GuidanceScope::Global,
                left_anchor_id: None,
                right_anchor_id: None,
                context_track_ids: vec![],
            },
            candidates: vec![Candidate {
                candidate_id: "file:///music/example.flac".into(),
                lms_urlmd5: Some("aabbcc".into()),
                database_file: None,
                title: None,
                artist: None,
                album: None,
                recording_mbid: None,
                artist_mbids: vec![],
            }],
        };
        let signals = vec![GuidanceSignal {
            candidate_id: "file:///music/example.flac".into(),
            channel: "playcount".into(),
            scope: GuidanceScope::Global,
            score: -0.5,
            confidence: 1.0,
            rationale: None,
            observed_at: None,
            observation: Some(json!({ "playcount": 2 })),
        }];

        let trace = selection_trace(&request, &signals);

        assert_eq!(trace.trace_version, "selection_trace_v1");
        assert_eq!(
            trace.candidates[0].guidance[0].observation,
            Some(json!({ "playcount": 2 }))
        );
        assert!((trace.candidates[0].guidance[0].contribution - 0.4).abs() < 1e-12);
        assert!(trace.candidates[0].final_score.is_none());

        let mut family_request = request.clone();
        family_request.policy = json!({ "playcount_influence": -80, "album_playcount_influence": -80, "artist_playcount_influence": -80 });
        let family_signals: Vec<GuidanceSignal> =
            ["playcount", "album_playcount", "artist_playcount"]
                .iter()
                .map(|channel| GuidanceSignal {
                    candidate_id: "file:///music/example.flac".into(),
                    channel: (*channel).into(),
                    scope: GuidanceScope::Global,
                    score: -1.0,
                    confidence: 1.0,
                    rationale: None,
                    observed_at: None,
                    observation: Some(json!({"guidance_family_v1":"listening_playcount"})),
                })
                .collect();
        let family_trace = selection_trace(&family_request, &family_signals);
        let combined: f64 = family_trace.candidates[0]
            .guidance
            .iter()
            .map(|item| item.contribution)
            .sum();
        assert!(
            (combined - 1.0).abs() < 1e-12,
            "related signals must contribute one bounded family score"
        );
    }

    #[test]
    fn native_host_runs_a_jsonl_provider_and_returns_library_signal_trace() {
        let (program, argv) = fixture_provider_command();
        let response = score(GuidanceHostRequestV1 {
            request_version: "guidance_host_request_v1".into(),
            job_id: "mix-42".into(),
            request_id: "dstm-candidate-pool".into(),
            // Windows CI can take more than 500 ms merely to start PowerShell;
            // this test verifies the protocol exchange, not the production deadline.
            deadline_ms: 5_000,
            provider: GuidanceProviderConfig {
                provider_id: "library-signals-guidance".into(),
                program,
                argv,
                options: json!({}),
                artifacts: vec![],
                resources: vec![],
            },
            policy: json!({ "playcount_influence": -80 }),
            anchors: vec![],
            context: ScoreContext {
                scope: GuidanceScope::Global,
                left_anchor_id: None,
                right_anchor_id: None,
                context_track_ids: vec![],
            },
            candidates: vec![Candidate {
                candidate_id: "file:///music/example.flac".into(),
                lms_urlmd5: Some("aabbcc".into()),
                database_file: None,
                title: None,
                artist: None,
                album: None,
                recording_mbid: None,
                artist_mbids: vec![],
            }],
        });

        assert!(response.valid, "{}", response.diagnostic);
        assert_eq!(response.signals.len(), 1);
        assert_eq!(
            response.diagnostics.details.as_ref().unwrap()["log_events_v1"]
                .as_array()
                .unwrap()
                .iter()
                .map(|event| event["event"].as_str().unwrap())
                .collect::<Vec<_>>(),
            vec!["library_signals_prepared", "library_signals_scored"],
        );
        assert_eq!(
            response.selection_trace.unwrap().candidates[0].guidance[0].channel,
            "playcount"
        );
    }

    #[test]
    fn native_host_forwards_source_anchors_to_provider_prepare() {
        let (program, argv) = fixture_provider_command();
        let request = GuidanceHostRequestV1 {
            request_version: "guidance_host_request_v1".into(),
            job_id: "mix-anchors".into(),
            request_id: "dstm-candidate-pool".into(),
            deadline_ms: 500,
            provider: GuidanceProviderConfig {
                provider_id: "library-signals-guidance".into(),
                program,
                argv,
                options: json!({}),
                artifacts: vec![],
                resources: vec![],
            },
            policy: json!({}),
            anchors: vec![Anchor {
                anchor_id: "seed-1".into(),
                track: Candidate {
                    candidate_id: "file:///music/seed.flac".into(),
                    lms_urlmd5: Some("seed-md5".into()),
                    database_file: None,
                    title: Some("Seed Song".into()),
                    artist: Some("Seed Artist".into()),
                    album: None,
                    recording_mbid: Some("recording-mbid".into()),
                    artist_mbids: vec!["artist-mbid".into()],
                },
            }],
            context: ScoreContext {
                scope: GuidanceScope::Global,
                left_anchor_id: None,
                right_anchor_id: None,
                context_track_ids: vec!["seed-1".into()],
            },
            candidates: vec![],
        };
        let transcript = concat!(
            "{\"type\":\"manifest\",\"spi_version\":2,\"provider_id\":\"library-signals-guidance\",\"provider_version\":\"fixture\",\"protocol\":\"bliss-guidance-jsonl-v2\",\"capabilities\":[\"global_candidate_guidance\"],\"channels\":[]}\n",
            "{\"type\":\"prepared\",\"provider_id\":\"library-signals-guidance\",\"snapshot_id\":null,\"diagnostics\":{}}\n",
            "{\"type\":\"scores\",\"provider_id\":\"library-signals-guidance\",\"request_id\":\"dstm-candidate-pool\",\"signals\":[],\"diagnostics\":{}}\n",
            "{\"type\":\"closed\",\"provider_id\":\"library-signals-guidance\"}\n"
        );
        let mut written = Vec::new();

        exchange_session(&mut written, transcript.as_bytes(), &request).unwrap();

        let requests = String::from_utf8(written).unwrap();
        let prepare: GuidanceRequest =
            serde_json::from_str(requests.lines().nth(1).unwrap()).unwrap();
        match prepare {
            GuidanceRequest::Prepare { anchors, .. } => {
                assert_eq!(anchors, request.anchors);
            }
            _ => panic!("second request must be prepare"),
        }
    }
}
