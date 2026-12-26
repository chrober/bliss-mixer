use bliss_playlist_guidance_spi::{
    Diagnostics, GuidanceHostRequestV1, GuidanceHostResponseV1, GuidanceRequest, GuidanceResponse,
    GuidanceSignal, ReaderLifecycleV1, SelectionTraceCandidate, SelectionTraceContribution,
    SelectionTraceV1, V3GuidanceSignal, SPI_VERSION,
};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, BufReader, Read, Write};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

const HOST_NAME: &str = "bliss-mixer";
const LOG_EVENTS_KEY: &str = "log_events_v1";
const LOG_EVENT_VERSION: &str = "guidance_log_event_v1";
const MAX_LOG_EVENTS: usize = 64;
const MAX_LOG_EVENT_BYTES: usize = 16 * 1024;
// Additional score-batch diagnostics are bounded independently of log events;
// the response reports how many batch records did not fit.
const MAX_BATCH_DIAGNOSTICS: usize = 64;
const MAX_BATCH_DIAGNOSTIC_BYTES: usize = 256 * 1024;
pub const MAX_HOST_REQUEST_BYTES: usize = 2 * 1024 * 1024;

/// Handle exactly one host request on private standard streams. The caller
/// may give this process a provider-specific environment without putting
/// credentials into the request or the shared HTTP server's environment.
pub fn score_stdio_request(input: impl Read, mut output: impl Write) -> std::io::Result<()> {
    let mut bytes = Vec::new();
    input.take((MAX_HOST_REQUEST_BYTES + 1) as u64).read_to_end(&mut bytes)?;
    if bytes.len() > MAX_HOST_REQUEST_BYTES {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "guidance request exceeds size limit"));
    }
    let request: GuidanceHostRequestV1 = serde_json::from_slice(&bytes)
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid guidance request"))?;
    serde_json::to_writer(&mut output, &score(request))?;
    output.write_all(b"\n")?;
    output.flush()
}

pub fn capabilities() -> Value {
    serde_json::json!({ "bounded_signal_families_v1": true })
}

pub fn score(request: GuidanceHostRequestV1) -> GuidanceHostResponseV1 {
    let (result, lifecycle) = run_provider_session(&request);
    match result {
        Ok((signals, v3_signals, diagnostics)) => GuidanceHostResponseV1 {
            response_version: "guidance_host_response_v1".into(),
            valid: true,
            selection_trace: Some(selection_trace(&request, &signals)),
            signals,
            v3_signals,
            diagnostics,
            diagnostic: String::new(),
            reader_lifecycle_v1: Some(lifecycle),
        },
        Err(diagnostic) => GuidanceHostResponseV1 {
            response_version: "guidance_host_response_v1".into(),
            valid: false,
            signals: vec![],
            v3_signals: vec![],
            diagnostics: Diagnostics::default(),
            selection_trace: None,
            diagnostic,
            reader_lifecycle_v1: Some(lifecycle),
        },
    }
}

fn run_provider_session(
    request: &GuidanceHostRequestV1,
) -> (
    Result<(Vec<GuidanceSignal>, Vec<V3GuidanceSignal>, Diagnostics), String>,
    ReaderLifecycleV1,
) {
    if request.request_version != "guidance_host_request_v1" {
        return (
            Err("unsupported guidance host request version".into()),
            ReaderLifecycleV1::NotStarted,
        );
    }
    if request.provider.program.is_empty() {
        return (
            Err("provider program is missing".into()),
            ReaderLifecycleV1::NotStarted,
        );
    }
    if request.provider.resources_v3.is_some()
        && (request.policy.get("selected_channels").is_none()
            || !request.provider.resources.is_empty())
    {
        return (
            Err(
                "v3 resources require a v3 session and cannot be mixed with legacy resources"
                    .into(),
            ),
            ReaderLifecycleV1::NotStarted,
        );
    }
    let mut command = Command::new(&request.provider.program);
    command
        .args(&request.provider.argv)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(error) => {
            return (
                Err(format!("provider could not be started: {error}")),
                ReaderLifecycleV1::NotStarted,
            )
        }
    };
    let Some(stdin) = child.stdin.take() else {
        return (
            Err("provider stdin is unavailable".into()),
            kill_and_reap(&mut child),
        );
    };
    let Some(stdout) = child.stdout.take() else {
        return (
            Err("provider stdout is unavailable".into()),
            kill_and_reap(&mut child),
        );
    };
    let worker_request = request.clone();
    let (sender, receiver) = mpsc::sync_channel(1);
    std::thread::spawn(move || {
        let result = if worker_request.policy.get("selected_channels").is_some() {
            exchange_session_v3(stdin, stdout, &worker_request)
        } else {
            exchange_session(stdin, stdout, &worker_request)
                .map(|(signals, diagnostics)| (signals, vec![], diagnostics))
        };
        let _ = sender.send(result);
    });
    let timeout = Duration::from_millis(request.deadline_ms.max(1));
    let started = Instant::now();
    let result = match receiver.recv_timeout(timeout) {
        Ok(Ok(result)) => result,
        Ok(Err(error)) => {
            return (Err(error), kill_and_reap(&mut child));
        }
        Err(error) => {
            let lifecycle = kill_and_reap(&mut child);
            return (
                match error {
                    mpsc::RecvTimeoutError::Timeout => {
                        Err("provider session exceeded its deadline".into())
                    }
                    _ => Err(format!("provider session failed: {error}")),
                },
                lifecycle,
            );
        }
    };
    loop {
        match child.try_wait() {
            Ok(Some(status)) if status.success() => return (Ok(result), ReaderLifecycleV1::Reaped),
            Ok(Some(status)) => {
                return (
                    Err(format!("provider exited unsuccessfully: {status}")),
                    ReaderLifecycleV1::Reaped,
                )
            }
            Ok(None) if started.elapsed() < timeout => {
                std::thread::sleep(
                    Duration::from_millis(10).min(timeout.saturating_sub(started.elapsed())),
                );
            }
            Ok(None) => {
                return (
                    Err("provider session exceeded its deadline".into()),
                    kill_and_reap(&mut child),
                );
            }
            Err(error) => {
                return (
                    Err(format!("provider process wait failed: {error}")),
                    kill_and_reap(&mut child),
                );
            }
        }
    }
}

fn kill_and_reap(child: &mut std::process::Child) -> ReaderLifecycleV1 {
    if child.kill().is_err() {
        return match child.try_wait() {
            Ok(Some(_)) => ReaderLifecycleV1::Reaped,
            _ => ReaderLifecycleV1::Unconfirmed,
        };
    }
    match child.wait() {
        Ok(_) => ReaderLifecycleV1::Reaped,
        Err(_) => ReaderLifecycleV1::Unconfirmed,
    }
}

fn exchange_session_v3(
    mut stdin: impl Write,
    stdout: impl std::io::Read,
    request: &GuidanceHostRequestV1,
) -> Result<(Vec<GuidanceSignal>, Vec<V3GuidanceSignal>, Diagnostics), String> {
    use bliss_playlist_guidance_spi::{
        V3Anchor, V3Candidate, V3ChannelSelection, V3GuidanceRequest, V3ResourceConsistency,
        V3ResourceDescriptor, V3_PROTOCOL_NAME, V3_SPI_VERSION,
    };
    let mut stdout = BufReader::new(stdout);
    let selected_channels: Vec<V3ChannelSelection> = serde_json::from_value(
        request
            .policy
            .get("selected_channels")
            .cloned()
            .ok_or("missing channel selection")?,
    )
    .map_err(|error| format!("invalid channel selection: {error}"))?;
    let observation_only = request
        .policy
        .get("observation_only")
        .and_then(Value::as_bool)
        == Some(true);
    if observation_only
        && selected_channels
            .iter()
            .any(|channel| channel.weight != 0.0)
    {
        return Err("observation-only guidance must have zero weights".into());
    }
    // The caller applies pool-dependent target-share selection after scoring.
    let supported_policies = vec!["bounded_influence".into(), "target_share".into()];
    let describe = V3GuidanceRequest::Describe {
        spi_version: V3_SPI_VERSION,
        protocol: V3_PROTOCOL_NAME.into(),
        supported_scopes: vec!["global".into(), "edge".into()],
        supported_host_policies: supported_policies,
        preparation_capabilities: vec!["bounded_score_batches_v1".into()],
        aggregation_capabilities: vec!["bounded_signal_families_v1".into()],
    };
    let manifest_line = exchange_v3(&mut stdin, &mut stdout, &describe)?;
    let manifest = bliss_playlist_guidance_spi::decode_v3_manifest(
        &manifest_line,
        &request.provider.provider_id,
    )
    .map_err(|error| format!("invalid provider manifest: {error}"))?;
    let mut candidate_ids = BTreeSet::new();
    if request
        .candidates
        .iter()
        .any(|candidate| !candidate_ids.insert(&candidate.candidate_id))
    {
        return Err("duplicate candidate identity across score batches".into());
    }
    let prepare = V3GuidanceRequest::Prepare {
        spi_version: V3_SPI_VERSION,
        job_id: request.job_id.clone(),
        options: request.provider.options.clone(),
        artifacts: request.provider.artifacts.clone(),
        resources: request.provider.resources_v3.clone().unwrap_or_else(|| {
            request
                .provider
                .resources
                .iter()
                .map(|resource| V3ResourceDescriptor {
                    kind: resource.kind.clone(),
                    path: resource.path.clone(),
                    access: resource.access.clone(),
                    consistency: V3ResourceConsistency::Live,
                })
                .collect()
        }),
        anchors: request
            .anchors
            .iter()
            .map(|anchor| V3Anchor {
                anchor_id: anchor.anchor_id.clone(),
                track: V3Candidate {
                    candidate: anchor.track.clone(),
                    identities: vec![],
                },
            })
            .collect(),
        selected_channels,
    };
    let report = bliss_playlist_guidance_spi::negotiate_v3_report(
        &request.provider.provider_id,
        &describe,
        &manifest,
        &prepare,
        request.context.scope.clone(),
    )
    .map_err(|error| format!("guidance negotiation failed: {error}"))?;
    let prepare = bliss_playlist_guidance_spi::filter_v3_prepare(&prepare, &[&report])
        .map_err(|error| format!("guidance negotiation failed: {error}"))?;
    let prepared = exchange_v3(&mut stdin, &mut stdout, &prepare)?;
    let prepared: GuidanceResponse = serde_json::from_str(&prepared)
        .map_err(|error| format!("invalid prepared response: {error}"))?;
    let prepared_diagnostics = match prepared {
        GuidanceResponse::Prepared {
            provider_id,
            diagnostics,
            ..
        } if provider_id == request.provider.provider_id => diagnostics,
        _ => return Err("provider did not return matching prepared".into()),
    };
    let limit = manifest
        .max_candidates_per_score
        .map(|limit| limit.get() as usize)
        .unwrap_or_else(|| request.candidates.len().max(1));
    let batches: Vec<&[_]> = if request.candidates.is_empty() {
        vec![&[]]
    } else {
        request.candidates.chunks(limit).collect()
    };
    let mut all_signals = Vec::new();
    let mut diagnostics = None::<Diagnostics>;
    let mut batch_details = Vec::new();
    let mut batch_detail_bytes = 0usize;
    let mut omitted_details = 0usize;
    for (index, candidates) in batches.iter().enumerate() {
        let score = V3GuidanceRequest::Score {
            spi_version: V3_SPI_VERSION,
            request_id: if index == 0 {
                request.request_id.clone()
            } else {
                format!("{}-batch-{}", request.request_id, index + 1)
            },
            context: request.context.clone(),
            candidates: candidates
                .iter()
                .cloned()
                .map(|candidate| V3Candidate {
                    candidate,
                    identities: vec![],
                })
                .collect(),
        };
        let response = exchange_v3(&mut stdin, &mut stdout, &score)?;
        let scores = bliss_playlist_guidance_spi::decode_v3_scores(&response)
            .map_err(|error| format!("invalid provider scores: {error}"))?;
        bliss_playlist_guidance_spi::validate_v3_score_exchange(&prepare, &score, &scores, &report)
            .map_err(|error| format!("invalid provider score exchange: {error}"))?;
        if batches.len() > 1 {
            let record =
                serde_json::json!({"batch_index": index + 1, "diagnostics": scores.diagnostics});
            let bytes = serde_json::to_vec(&record)
                .map_err(|error| error.to_string())?
                .len();
            if batch_details.len() < MAX_BATCH_DIAGNOSTICS
                && bytes <= MAX_BATCH_DIAGNOSTIC_BYTES.saturating_sub(batch_detail_bytes)
            {
                batch_detail_bytes += bytes;
                batch_details.push(record);
            } else {
                omitted_details += 1;
            }
        }
        if let Some(combined) = diagnostics.as_mut() {
            combined.request_count = combined
                .request_count
                .saturating_add(scores.diagnostics.request_count);
            combined.failure_count = combined
                .failure_count
                .saturating_add(scores.diagnostics.failure_count);
            append_log_events(&scores.diagnostics, combined);
        } else {
            diagnostics = Some(scores.diagnostics);
        }
        all_signals.extend(scores.signals);
    }
    let mut diagnostics = diagnostics.unwrap_or_default();
    merge_log_events(&prepared_diagnostics, &mut diagnostics);
    let details = diagnostics
        .details
        .get_or_insert_with(|| serde_json::json!({}));
    if !details.is_object() {
        *details = serde_json::json!({"provider_details": details.clone()});
    }
    if batches.len() > 1 {
        details["guidance_score_batches_v1"] = Value::Array(batch_details);
        details["guidance_score_batches_omitted_v1"] = serde_json::json!(omitted_details);
    }
    details["guidance_v3_negotiation"] = serde_json::to_value(&report)
        .map_err(|error| format!("cannot serialize guidance negotiation report: {error}"))?;
    let closed = exchange_v3(
        &mut stdin,
        &mut stdout,
        &V3GuidanceRequest::Close {
            spi_version: V3_SPI_VERSION,
        },
    )?;
    let closed: GuidanceResponse = serde_json::from_str(&closed)
        .map_err(|error| format!("invalid closed response: {error}"))?;
    expect_provider(closed, "closed", &request.provider.provider_id)?;
    let v3_signals = all_signals;
    let signals = v3_signals
        .iter()
        .map(|signal| signal.signal.clone())
        .collect();
    Ok((signals, v3_signals, diagnostics))
}

fn exchange_v3(
    stdin: &mut impl Write,
    stdout: &mut impl BufRead,
    request: &bliss_playlist_guidance_spi::V3GuidanceRequest,
) -> Result<String, String> {
    use std::io::Read;
    let encoded = serde_json::to_string(request).map_err(|error| error.to_string())?;
    bliss_playlist_guidance_spi::decode_v3_request(&encoded)
        .map_err(|error| format!("invalid v3 host request: {error}"))?;
    writeln!(stdin, "{encoded}")
        .map_err(|error| format!("provider input write failed: {error}"))?;
    stdin
        .flush()
        .map_err(|error| format!("provider input flush failed: {error}"))?;
    let mut line = String::new();
    if matches!(
        request,
        bliss_playlist_guidance_spi::V3GuidanceRequest::Describe { .. }
    ) {
        let limit = bliss_playlist_guidance_spi::MAX_V3_MANIFEST_BYTES;
        stdout
            .take((limit + 1) as u64)
            .read_line(&mut line)
            .map_err(|error| format!("provider output read failed: {error}"))?;
        if line.len() > limit {
            return Err("provider manifest exceeds size limit".into());
        }
    } else {
        stdout
            .read_line(&mut line)
            .map_err(|error| format!("provider output read failed: {error}"))?;
    }
    if line.is_empty() {
        return Err("provider ended without a response".into());
    }
    let value: Value = serde_json::from_str(&line)
        .map_err(|error| format!("invalid provider response: {error}"))?;
    if value.get("type").and_then(Value::as_str) == Some("error") {
        return Err(format!(
            "provider error {}: {}",
            value["code"], value["message"]
        ));
    }
    Ok(line)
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

fn append_log_events(source: &Diagnostics, target: &mut Diagnostics) {
    let mut events = extract_log_events(target);
    events.extend(extract_log_events(source));
    events.truncate(MAX_LOG_EVENTS);
    if !events.is_empty() {
        let details = target.details.get_or_insert_with(|| serde_json::json!({}));
        if !details.is_object() {
            *details = serde_json::json!({"provider_details": details.clone()});
        }
        details[LOG_EVENTS_KEY] = Value::Array(events);
    }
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
    if policy
        .get("selected_channels")
        .and_then(Value::as_array)
        .and_then(|channels| {
            channels.iter().find(|entry| {
                entry.get("channel").and_then(Value::as_str) == Some(signal.channel.as_str())
            })
        })
        .and_then(|entry| entry.get("policy"))
        .and_then(Value::as_str)
        == Some("target_share")
    {
        return 0.0;
    }
    if let Some(weight) = policy
        .get("selected_channels")
        .and_then(Value::as_array)
        .and_then(|channels| {
            channels.iter().find(|entry| {
                entry.get("channel").and_then(Value::as_str) == Some(signal.channel.as_str())
            })
        })
        .and_then(|entry| entry.get("weight"))
        .and_then(Value::as_f64)
    {
        return weight.clamp(-1.0, 1.0);
    }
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

    #[test]
    fn one_shot_transport_returns_the_canonical_lifecycle_response() {
        let payload = json!({
            "request_version":"unsupported", "job_id":"mix", "request_id":"r", "deadline_ms":1000,
            "provider":{"provider_id":"fixture", "program":"not-started"},
            "policy":{}, "context":{"scope":"global"}, "candidates":[]
        }).to_string();
        let mut output = Vec::new();
        super::score_stdio_request(payload.as_bytes(), &mut output).unwrap();
        let response: GuidanceHostResponseV1 = serde_json::from_slice(&output).unwrap();
        assert!(!response.valid);
        assert_eq!(response.reader_lifecycle_v1, Some(ReaderLifecycleV1::NotStarted));
    }

    #[test]
    fn one_shot_transport_rejects_malformed_and_oversized_input_without_output() {
        for input in [b"not json".to_vec(), vec![b' '; 2 * 1024 * 1024 + 1]] {
            let mut output = Vec::new();
            assert!(super::score_stdio_request(input.as_slice(), &mut output).is_err());
            assert!(output.is_empty());
        }
    }

    #[test]
    fn v3_batches_candidate_cohort_in_one_prepared_session() {
        let candidates: Vec<Value> = (0..201)
            .map(|i| json!({"candidate_id":format!("c{i:03}")}))
            .collect();
        let request: GuidanceHostRequestV1 = serde_json::from_value(json!({
            "request_version":"guidance_host_request_v1", "job_id":"mix", "request_id":"r",
            "deadline_ms":1000, "provider":{"provider_id":"bounded-provider", "program":"unused"},
            "policy":{"selected_channels":[{"channel":"rating", "policy":"bounded_influence", "weight":0.7}]},
            "context":{"scope":"global"}, "candidates":candidates
        })).unwrap();
        let transcript = concat!(
            "{\"type\":\"manifest\",\"spi_version\":3,\"provider_id\":\"bounded-provider\",\"provider_version\":\"1\",\"protocol\":\"bliss-guidance-jsonl-v3\",\"capabilities\":[],\"max_candidates_per_score\":200,\"channels\":[{\"channel\":\"rating\",\"scopes\":[\"global\"],\"supported_host_policies\":[\"bounded_influence\"],\"required_capabilities\":[\"bounded_score_batches_v1\"]}]}\n",
            "{\"type\":\"prepared\",\"provider_id\":\"bounded-provider\",\"diagnostics\":{}}\n",
            "{\"type\":\"scores\",\"provider_id\":\"bounded-provider\",\"request_id\":\"r\",\"signals\":[{\"candidate_id\":\"c000\",\"channel\":\"rating\",\"scope\":\"global\",\"score\":0.5,\"confidence\":1.0}],\"diagnostics\":{\"request_count\":1,\"details\":{\"batch_marker\":\"first\",\"log_events_v1\":[{\"event_version\":\"guidance_log_event_v1\",\"event\":\"first\"}]}}}\n",
            "{\"type\":\"scores\",\"provider_id\":\"bounded-provider\",\"request_id\":\"r-batch-2\",\"signals\":[{\"candidate_id\":\"c200\",\"channel\":\"rating\",\"scope\":\"global\",\"score\":0.7,\"confidence\":1.0}],\"diagnostics\":{\"request_count\":2,\"details\":{\"batch_marker\":\"second\",\"log_events_v1\":[{\"event_version\":\"guidance_log_event_v1\",\"event\":\"second\"}]}}}\n",
            "{\"type\":\"closed\",\"provider_id\":\"bounded-provider\"}\n"
        );
        let mut written = Vec::new();
        let (signals, _, diagnostics) =
            exchange_session_v3(&mut written, transcript.as_bytes(), &request).unwrap();
        assert_eq!(diagnostics.request_count, 3);
        let details = diagnostics.details.unwrap();
        assert_eq!(
            details["guidance_score_batches_v1"][0]["diagnostics"]["details"]["batch_marker"],
            "first"
        );
        assert_eq!(
            details["guidance_score_batches_v1"][1]["diagnostics"]["details"]["batch_marker"],
            "second"
        );
        assert_eq!(details["log_events_v1"][0]["event"], "first");
        assert_eq!(details["log_events_v1"][1]["event"], "second");
        let oversized = transcript.replace(
            "\"batch_marker\":\"second\"",
            &format!(
                "\"batch_marker\":\"{}\"",
                "x".repeat(MAX_BATCH_DIAGNOSTIC_BYTES + 1)
            ),
        );
        let (_, _, bounded) =
            exchange_session_v3(&mut Vec::new(), oversized.as_bytes(), &request).unwrap();
        let bounded = bounded.details.unwrap();
        assert_eq!(bounded["guidance_score_batches_omitted_v1"], 1);
        assert_eq!(
            bounded["guidance_score_batches_v1"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            signals
                .iter()
                .map(|s| s.candidate_id.as_str())
                .collect::<Vec<_>>(),
            vec!["c000", "c200"]
        );
        let wire: Vec<Value> = String::from_utf8(written)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(wire.iter().filter(|v| v["type"] == "prepare").count(), 1);
        let scores: Vec<_> = wire.iter().filter(|v| v["type"] == "score").collect();
        assert_eq!(scores.len(), 2);
        assert_eq!(scores[0]["candidates"].as_array().unwrap().len(), 200);
        assert_eq!(scores[1]["candidates"][0]["candidate_id"], "c200");
        let invalid = transcript.replace("\"candidate_id\":\"c200\"", "\"candidate_id\":\"c000\"");
        assert!(
            exchange_session_v3(&mut Vec::new(), invalid.as_bytes(), &request).is_err(),
            "a later batch cannot return a candidate from another batch"
        );
        let mut duplicate = request.clone();
        duplicate.candidates[200] = duplicate.candidates[0].clone();
        assert!(
            exchange_session_v3(&mut Vec::new(), invalid.as_bytes(), &duplicate).is_err(),
            "duplicate candidate IDs must not evade validation across batch boundaries"
        );
    }

    #[test]
    fn v3_observation_scores_target_share_without_selection_influence() {
        let request: GuidanceHostRequestV1 = serde_json::from_value(json!({
            "request_version":"guidance_host_request_v1", "job_id":"mix", "request_id":"r",
            "deadline_ms":1000, "provider":{"provider_id":"third-party", "program":"unused"},
            "policy":{"observation_only":true,"selected_channels":[
                {"channel":"artist", "policy":"target_share", "weight":0.0, "target_percent":75}]},
            "context":{"scope":"global"}, "candidates":[{"candidate_id":"a"}]
        }))
        .unwrap();
        let transcript = concat!(
            "{\"type\":\"manifest\",\"spi_version\":3,\"provider_id\":\"third-party\",\"provider_version\":\"1\",\"protocol\":\"bliss-guidance-jsonl-v3\",\"capabilities\":[],\"channels\":[{\"channel\":\"artist\",\"scopes\":[\"global\"],\"supported_host_policies\":[\"target_share\"]}]}\n",
            "{\"type\":\"prepared\",\"provider_id\":\"third-party\",\"snapshot_id\":null,\"diagnostics\":{}}\n",
            "{\"type\":\"scores\",\"provider_id\":\"third-party\",\"request_id\":\"r\",\"signals\":[{\"candidate_id\":\"a\",\"channel\":\"artist\",\"scope\":\"global\",\"score\":0.8,\"confidence\":1.0}],\"diagnostics\":{}}\n",
            "{\"type\":\"closed\",\"provider_id\":\"third-party\"}\n"
        );
        let mut written = Vec::new();
        let (signals, _, _) =
            exchange_session_v3(&mut written, transcript.as_bytes(), &request).unwrap();
        assert_eq!(signals[0].score, 0.8);
        assert_eq!(
            selection_trace(&request, &signals).candidates[0].guidance[0].contribution,
            0.0
        );
        let requests: Vec<Value> = String::from_utf8(written)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(
            requests[1]["selected_channels"][0]["policy"],
            "target_share"
        );
        assert_eq!(requests[1]["selected_channels"][0]["target_percent"], 75);
        let mut unsafe_request = request.clone();
        unsafe_request.policy["selected_channels"][0]["weight"] = json!(0.5);
        assert!(
            exchange_session_v3(&mut Vec::new(), transcript.as_bytes(), &unsafe_request).is_err()
        );
        let mut active_request = request.clone();
        active_request.policy["observation_only"] = json!(false);
        active_request.policy["selected_channels"][0]["weight"] = json!(0.75);
        let (active_signals, _, _) =
            exchange_session_v3(&mut Vec::new(), transcript.as_bytes(), &active_request).unwrap();
        assert_eq!(active_signals[0].score, 0.8);
        assert_eq!(
            selection_trace(&active_request, &active_signals).candidates[0].guidance[0]
                .contribution,
            0.0,
            "pool-dependent target share is not a per-candidate bounded contribution"
        );
    }

    #[test]
    fn v3_session_negotiates_provider_defined_channels_and_preserves_observations() {
        let request: GuidanceHostRequestV1 = serde_json::from_value(json!({
            "request_version":"guidance_host_request_v1", "job_id":"mix", "request_id":"r",
            "deadline_ms":1000, "provider":{"provider_id":"third-party", "program":"unused",
                "resources_v3":[{"kind":"features","path":"/trusted/features.sqlite","access":"read_only",
                    "consistency":{"kind":"snapshot","generation":"sha256:012345"}},
                    {"kind":"catalog","path":"/trusted/catalog","access":"read_only",
                    "consistency":{"kind":"generation_guard","generation":"revision-42"}},
                    {"kind":"history","path":"/trusted/history","access":"read_only","consistency":{"kind":"live"}}]},
            "policy":{"selected_channels":[{"channel":"personal_rating", "policy":"bounded_influence", "weight":0.7}]},
            "context":{"scope":"global"}, "candidates":[{"candidate_id":"a"}]
        })).unwrap();
        let transcript = concat!(
            "{\"type\":\"manifest\",\"spi_version\":3,\"provider_id\":\"third-party\",\"provider_version\":\"1\",\"protocol\":\"bliss-guidance-jsonl-v3\",\"capabilities\":[],\"channels\":[{\"channel\":\"personal_rating\",\"scopes\":[\"global\"],\"supported_host_policies\":[\"bounded_influence\"]}]}\n",
            "{\"type\":\"prepared\",\"provider_id\":\"third-party\",\"snapshot_id\":null,\"diagnostics\":{}}\n",
            "{\"type\":\"scores\",\"provider_id\":\"third-party\",\"request_id\":\"r\",\"signals\":[{\"candidate_id\":\"a\",\"channel\":\"personal_rating\",\"scope\":\"global\",\"score\":0.5,\"confidence\":1.0,\"observation\":{\"rating\":4},\"explanations\":[{\"message_key\":\"rating.observed\",\"parameters\":{\"stars\":4}}]}],\"diagnostics\":{}}\n",
            "{\"type\":\"closed\",\"provider_id\":\"third-party\"}\n"
        );
        let mut written = Vec::new();
        let (signals, v3_signals, diagnostics) =
            exchange_session_v3(&mut written, transcript.as_bytes(), &request).unwrap();
        assert_eq!(signals[0].observation.as_ref().unwrap()["rating"], 4);
        assert_eq!(v3_signals[0].explanations[0].message_key, "rating.observed");
        assert_eq!(v3_signals[0].explanations[0].parameters["stars"], 4);
        let details = diagnostics.details.unwrap();
        assert_eq!(
            details["guidance_v3_negotiation"]["provider_id"],
            "third-party"
        );
        assert!(
            details.get("guidance_score_batches_v1").is_none(),
            "single-batch diagnostic format remains unchanged"
        );
        assert!(
            (selection_trace(&request, &signals).candidates[0].guidance[0].contribution - 0.35)
                .abs()
                < 1e-12
        );
        let written = String::from_utf8(written).unwrap();
        let requests: Vec<Value> = written
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(requests[0]["spi_version"], 3);
        assert_eq!(
            requests[1]["resources"][0]["consistency"],
            json!({"kind":"snapshot","generation":"sha256:012345"})
        );
        assert_eq!(
            requests[1]["resources"][1]["consistency"],
            json!({"kind":"generation_guard","generation":"revision-42"})
        );
        assert_eq!(
            requests[1]["resources"][2]["consistency"],
            json!({"kind":"live"})
        );
        assert_eq!(
            requests[1]["selected_channels"][0]["channel"],
            "personal_rating"
        );
        let bad_transcript = transcript.replace(
            "\"candidate_id\":\"a\"",
            "\"candidate_id\":\"not-admitted\"",
        );
        assert!(exchange_session_v3(&mut Vec::new(), bad_transcript.as_bytes(), &request).is_err());
    }

    #[test]
    fn real_snapshot_reader_checks_generation_and_is_reaped_before_return() {
        let directory =
            std::env::temp_dir().join(format!("mixer-snapshot-reader-{}", std::process::id()));
        std::fs::create_dir(&directory).unwrap();
        let snapshot = directory.join("snapshot");
        let marker = directory.join("closed");
        std::fs::write(&snapshot, b"abc").unwrap();
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/snapshot_reader.py");
        let mut value = json!({
            "request_version":"guidance_host_request_v1", "job_id":"mix", "request_id":"r",
            "deadline_ms":5000, "provider":{"provider_id":"snapshot-fixture", "program":"python",
                "argv":[fixture,marker], "resources_v3":[{"kind":"features","path":snapshot,
                    "access":"read_only", "consistency":{"kind":"snapshot",
                    "generation":"sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"}}]},
            "policy":{"selected_channels":[{"channel":"rating","policy":"bounded_influence","weight":0.7}]},
            "context":{"scope":"global"}, "candidates":[{"candidate_id":"a"}]
        });
        let response = score(serde_json::from_value(value.clone()).unwrap());
        assert!(response.valid, "{}", response.diagnostic);
        assert_eq!(
            response.reader_lifecycle_v1,
            Some(ReaderLifecycleV1::Reaped)
        );
        assert_eq!(response.signals.len(), 1);
        assert_eq!(std::fs::read_to_string(&marker).unwrap(), "reader closed");
        std::fs::remove_file(&marker).unwrap();
        value["policy"] = json!({"observation_only":true,"selected_channels":[
            {"channel":"rating","policy":"target_share","weight":0.0,"target_percent":75}]});
        let observed = score(serde_json::from_value(value.clone()).unwrap());
        assert!(observed.valid, "{}", observed.diagnostic);
        assert_eq!(observed.signals[0].score, 0.5);
        assert_eq!(
            observed.reader_lifecycle_v1,
            Some(ReaderLifecycleV1::Reaped)
        );
        assert_eq!(std::fs::read_to_string(&marker).unwrap(), "reader closed");
        std::fs::remove_file(&marker).unwrap();
        value["provider"]["resources_v3"][0]["consistency"]["generation"] = json!("sha256:wrong");
        let response = score(serde_json::from_value(value).unwrap());
        assert!(!response.valid);
        assert!(response.signals.is_empty());
        assert_eq!(
            response.reader_lifecycle_v1,
            Some(ReaderLifecycleV1::Reaped)
        );
        assert!(!marker.exists());
        std::fs::remove_file(snapshot).unwrap();
        std::fs::remove_dir(directory).unwrap();
    }

    #[test]
    fn snapshot_reader_survives_http_envelope_and_reports_reaped() {
        actix_web::rt::System::new("snapshot-http-test").block_on(async {
            use actix_web::{test, web, App};
            let directory = std::env::temp_dir()
                .join(format!("mixer-snapshot-http-{}", std::process::id()));
            std::fs::create_dir(&directory).unwrap();
            let snapshot = directory.join("snapshot");
            let marker = directory.join("closed");
            std::fs::write(&snapshot, b"abc").unwrap();
            let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/snapshot_reader.py");
            let mut payload = json!({
                "request_version":"guidance_host_request_v1", "job_id":"mix", "request_id":"r",
                "deadline_ms":5000, "provider":{"provider_id":"snapshot-fixture", "program":"python",
                    "argv":[fixture,marker], "resources_v3":[{"kind":"features","path":snapshot,
                        "access":"read_only", "consistency":{"kind":"snapshot",
                        "generation":"sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"}}]},
                "policy":{"selected_channels":[{"channel":"rating","policy":"bounded_influence","weight":0.7}]},
                "context":{"scope":"global"}, "candidates":[{"candidate_id":"a"}]
            });
            let mut app = test::init_service(
                App::new().route("/api/guidance/score", web::post().to(crate::api::guidance_score)),
            ).await;
            for (weight, expected) in [(0.7, 0.35), (-0.6, -0.3), (0.0, 0.0)] {
                payload["policy"]["selected_channels"][0]["weight"] = json!(weight);
                let request = test::TestRequest::post().uri("/api/guidance/score")
                    .set_json(&payload).to_request();
                let response: GuidanceHostResponseV1 = test::read_response_json(&mut app, request).await;
                assert!(response.valid, "{}", response.diagnostic);
                assert_eq!(response.reader_lifecycle_v1, Some(ReaderLifecycleV1::Reaped));
                assert_eq!(response.signals.len(), 1);
                let trace = response.selection_trace.unwrap();
                assert_eq!(trace.candidates[0].guidance.len(), 1);
                assert!((trace.candidates[0].guidance[0].contribution - expected).abs() < 1e-12);
                assert_eq!(std::fs::read_to_string(&marker).unwrap(), "reader closed");
                std::fs::remove_file(&marker).unwrap();
            }
            for consistency in [
                json!({"kind":"snapshot","generation":"sha256:wrong"}),
                json!({"kind":"live"}),
            ] {
                payload["provider"]["resources_v3"][0]["consistency"] = consistency;
                let request = test::TestRequest::post().uri("/api/guidance/score")
                    .set_json(&payload).to_request();
                let response: GuidanceHostResponseV1 = test::read_response_json(&mut app, request).await;
                assert!(!response.valid);
                assert!(response.signals.is_empty());
                assert_eq!(response.reader_lifecycle_v1, Some(ReaderLifecycleV1::Reaped));
                assert!(!marker.exists());
            }
            std::fs::remove_file(snapshot).unwrap();
            std::fs::remove_dir(directory).unwrap();
        });
    }

    #[test]
    fn guidance_http_accepts_large_cohort_but_rejects_oversized_envelope() {
        actix_web::rt::System::new("large-guidance-http-test").block_on(async {
            use actix_web::{test, App};
            let directory = std::env::temp_dir().join(format!("mixer-large-guidance-{}", std::process::id()));
            std::fs::create_dir(&directory).unwrap();
            let snapshot = directory.join("snapshot");
            let marker = directory.join("closed");
            std::fs::write(&snapshot, b"abc").unwrap();
            let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/snapshot_reader.py");
            let candidates: Vec<Value> = (0..401).map(|i| json!({
                "candidate_id":format!("candidate-{i}"), "title":"x".repeat(200)
            })).collect();
            let mut payload = json!({
                "request_version":"guidance_host_request_v1", "job_id":"mix", "request_id":"r",
                "deadline_ms":10000, "provider":{"provider_id":"snapshot-fixture", "program":"python",
                    "argv":[fixture,marker], "resources_v3":[{"kind":"features","path":snapshot,
                        "access":"read_only", "consistency":{"kind":"snapshot",
                        "generation":"sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"}}]},
                "policy":{"selected_channels":[{"channel":"rating","policy":"bounded_influence","weight":0.0}]},
                "context":{"scope":"global"}, "candidates":candidates
            });
            assert!(serde_json::to_vec(&payload).unwrap().len() > 32 * 1024);
            let mut app = test::init_service(App::new().service(crate::api::guidance_score_resource())).await;
            let request = test::TestRequest::post().uri("/api/guidance/score").set_json(&payload).to_request();
            let response = test::call_service(&mut app, request).await;
            assert_eq!(response.status(), actix_web::http::StatusCode::OK);
            let response: GuidanceHostResponseV1 = test::read_body_json(response).await;
            assert!(response.valid, "{}", response.diagnostic);
            assert_eq!(response.signals.len(), 401);
            assert_eq!(response.reader_lifecycle_v1, Some(ReaderLifecycleV1::Reaped));
            std::fs::remove_file(&marker).unwrap();
            payload["candidates"][0]["title"] = json!("x".repeat(2 * 1024 * 1024));
            let request = test::TestRequest::post().uri("/api/guidance/score").set_json(&payload).to_request();
            let response = test::call_service(&mut app, request).await;
            assert_eq!(response.status(), actix_web::http::StatusCode::PAYLOAD_TOO_LARGE);
            assert!(!marker.exists(), "oversized request must not launch a reader");
            std::fs::remove_file(snapshot).unwrap();
            std::fs::remove_dir(directory).unwrap();
        });
    }

    #[test]
    #[ignore = "requires BLISS_V3_LIBRARY_SIGNALS pointing to the separately built v3 provider"]
    fn v3_session_scores_real_library_signals_provider() {
        let provider = std::env::var("BLISS_V3_LIBRARY_SIGNALS").unwrap();
        let dir = std::env::temp_dir().join(format!("mixer-v3-provider-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let db_path = dir.join("history.sqlite");
        let db = rusqlite::Connection::open(&db_path).unwrap();
        db.execute_batch("CREATE TABLE tracks_persistent(urlmd5 TEXT PRIMARY KEY, playCount INTEGER, lastPlayed INTEGER, added INTEGER); INSERT INTO tracks_persistent VALUES ('track-a', 4, 800, 100);").unwrap();
        drop(db);
        let artifact = dir.join("candidates.json");
        std::fs::write(&artifact, r#"{"schema_version":1,"schema_identity":"eligible-candidate-identities-v1","candidates":[{"candidate_id":"a","lms_urlmd5":"track-a"}]}"#).unwrap();
        let request: GuidanceHostRequestV1 = serde_json::from_value(json!({
            "request_version":"guidance_host_request_v1", "job_id":"mix", "request_id":"r", "deadline_ms":5000,
            "provider":{"provider_id":"library-signals-guidance", "program":provider,
                "options":{"as_of_unix_seconds":1000},
                "artifacts":[{"kind":"eligible-candidate-identities-v1", "path":artifact, "sha256":"814b309bce52b0e3a0f90e562d5ea46133bf97778670549be7c837f095b10535"}],
                "resources":[{"kind":"lms-persist-sqlite-v1", "path":db_path, "access":"read_only"}]},
            "policy":{"selected_channels":[{"channel":"playcount", "policy":"bounded_influence", "weight":-0.8}]},
            "context":{"scope":"global"}, "candidates":[{"candidate_id":"a", "lms_urlmd5":"track-a"}]
        })).unwrap();
        let response = score(request);
        assert!(response.valid, "{}", response.diagnostic);
        assert_eq!(response.signals.len(), 1);
        assert_eq!(response.signals[0].channel, "playcount");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    #[ignore = "requires BLISS_V3_LASTFM and BLISS_V3_LISTENBRAINZ native binaries"]
    fn v3_sessions_score_real_similarity_providers() {
        let lastfm = std::env::var("BLISS_V3_LASTFM").unwrap();
        let listenbrainz = std::env::var("BLISS_V3_LISTENBRAINZ").unwrap();
        let path =
            std::env::temp_dir().join(format!("mixer-v3-similarity-{}.json", std::process::id()));
        let evidence = r#"{"schema_version":1,"edges":[{"source":{"kind":"track","id":"seed"},"resolved_candidate_id":"candidate","raw_score":0.9,"identity_confidence":0.8}]}"#;
        std::fs::write(&path, evidence).unwrap();
        for (provider_id, program, channel) in [
            ("lastfm-guidance", lastfm, "lastfm_track"),
            ("listenbrainz-guidance", listenbrainz, "listenbrainz_track"),
        ] {
            let request: GuidanceHostRequestV1 = serde_json::from_value(json!({
                "request_version":"guidance_host_request_v1", "job_id":"mix", "request_id":"r", "deadline_ms":10000,
                "provider":{"provider_id":provider_id,"program":program,"options":{"acquisition_mode":"artifact"},
                    "artifacts":[{"kind":"resolved-lastfm-evidence-v1","path":path,"sha256":"865cb698c146775862dca0cdaa3186084202c40834c56ec4c07b1cd07cd1b40e"}],"resources":[]},
                "policy":{"selected_channels":[{"channel":channel,"policy":"bounded_influence","weight":0.5}]},
                "anchors":[{"anchor_id":"seed","candidate_id":"seed"}],
                "context":{"scope":"global","context_track_ids":["seed"]},"candidates":[{"candidate_id":"candidate"}]
            })).unwrap();
            let response = score(request);
            assert!(response.valid, "{provider_id}: {}", response.diagnostic);
            assert_eq!(response.signals.len(), 1);
            assert_eq!(response.signals[0].channel, channel);
            assert!(response.selection_trace.unwrap().candidates[0].guidance[0].contribution > 0.0);
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    #[ignore = "requires BLISS_V3_LASTFM and a dummy BLISS_GUIDANCE_LASTFM_API_KEY"]
    fn v3_session_scores_real_lastfm_direct_artist_response() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        let provider = std::env::var("BLISS_V3_LASTFM").unwrap();
        assert_eq!(
            std::env::var("BLISS_GUIDANCE_LASTFM_API_KEY").unwrap(),
            "test-key"
        );
        let server = TcpListener::bind("127.0.0.1:0").unwrap();
        server.set_nonblocking(true).unwrap();
        let endpoint = format!("http://{}", server.local_addr().unwrap());
        let worker = std::thread::spawn(move || {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(8);
            loop {
                match server.accept() {
                    Ok((mut stream, _)) => {
                        let mut request = [0; 8192];
                        let length = stream.read(&mut request).unwrap();
                        assert!(String::from_utf8_lossy(&request[..length])
                            .contains("artist.getSimilar"));
                        let body = r#"{"similarartists":{"artist":[{"name":"Related Artist","mbid":"related-artist","match":"0.8"}]}}"#;
                        write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", body.len(), body).unwrap();
                        break;
                    }
                    Err(error)
                        if error.kind() == std::io::ErrorKind::WouldBlock
                            && std::time::Instant::now() < deadline =>
                    {
                        std::thread::sleep(std::time::Duration::from_millis(10))
                    }
                    Err(error) => panic!("mock Last.fm server: {}", error),
                }
            }
        });
        let dir =
            std::env::temp_dir().join(format!("mixer-v3-direct-lastfm-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let request: GuidanceHostRequestV1 = serde_json::from_value(json!({
            "request_version":"guidance_host_request_v1", "job_id":"mix", "request_id":"r", "deadline_ms":10000,
            "provider":{"provider_id":"lastfm-guidance","program":provider,
                "options":{"acquisition_mode":"direct","api_endpoint":endpoint,
                    "store_path":dir.join("lastfm.sqlite"),"request_deadline_ms":5000,"max_concurrent_requests":1},
                "artifacts":[],"resources":[]},
            "policy":{"selected_channels":[{"channel":"lastfm_artist","policy":"bounded_influence","weight":0.5}]},
            "anchors":[{"anchor_id":"seed","candidate_id":"seed","artist":"Seed Artist","artist_mbids":["seed-artist"]}],
            "context":{"scope":"global","context_track_ids":["seed"]},
            "candidates":[{"candidate_id":"candidate","artist":"Related Artist","artist_mbids":["related-artist"]}]
        })).unwrap();
        let response = score(request);
        worker.join().unwrap();
        assert!(response.valid, "{}", response.diagnostic);
        assert_eq!(response.signals.len(), 1);
        assert_eq!(response.signals[0].channel, "lastfm_artist");
        assert!(response.selection_trace.unwrap().candidates[0].guidance[0].contribution > 0.0);
        for attempt in 0..100 {
            match std::fs::remove_dir_all(&dir) {
                Ok(()) => break,
                Err(error) if attempt == 99 => panic!("temporary cleanup failed: {}", error),
                Err(_) => std::thread::sleep(std::time::Duration::from_millis(50)),
            }
        }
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
                resources_v3: None,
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
            response.reader_lifecycle_v1,
            Some(bliss_playlist_guidance_spi::ReaderLifecycleV1::Reaped)
        );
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
    fn provider_nonzero_exit_after_valid_exchange_is_not_success() {
        let (program, mut argv) = fixture_provider_command();
        argv.last_mut().unwrap().push_str("; exit 7");
        let request: GuidanceHostRequestV1 = serde_json::from_value(json!({
            "request_version":"guidance_host_request_v1", "job_id":"mix", "request_id":"dstm-candidate-pool",
            "deadline_ms":5000, "provider":{"provider_id":"library-signals-guidance", "program":program, "argv":argv},
            "policy":{}, "context":{"scope":"global"}, "candidates":[{"candidate_id":"file:///music/example.flac"}]
        })).unwrap();
        let response = score(request);
        assert!(
            !response.valid,
            "a nonzero provider exit must not be reported as success"
        );
        assert_eq!(
            response.reader_lifecycle_v1,
            Some(bliss_playlist_guidance_spi::ReaderLifecycleV1::Reaped)
        );
    }

    #[test]
    fn refuses_v3_resources_in_legacy_or_ambiguous_envelopes() {
        let mut value = json!({"request_version":"guidance_host_request_v1", "job_id":"j", "request_id":"r",
            "deadline_ms":1000, "provider":{"provider_id":"x", "program":"unused",
                "resources_v3":[{"kind":"features","path":"/trusted/features", "access":"read_only",
                    "consistency":{"kind":"snapshot","generation":"sha256:abc"}}]},
            "context":{"scope":"global"},"candidates":[],"policy":{}});
        let response = score(serde_json::from_value(value.clone()).unwrap());
        assert!(!response.valid);
        assert!(response.diagnostic.contains("v3 resources"));
        value["policy"] = json!({"selected_channels":[]});
        value["provider"]["resources"] =
            json!([{"kind":"history","path":"/trusted/history","access":"read_only"}]);
        let response = score(serde_json::from_value(value).unwrap());
        assert!(!response.valid);
        assert!(response.diagnostic.contains("cannot be mixed"));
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
                resources_v3: None,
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
            // This protocol test is not a deadline test. Windows CI can take
            // several seconds to start PowerShell under parallel test load.
            deadline_ms: 20_000,
            provider: GuidanceProviderConfig {
                provider_id: "library-signals-guidance".into(),
                program,
                argv,
                options: json!({}),
                artifacts: vec![],
                resources: vec![],
                resources_v3: None,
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
        assert_eq!(
            response.reader_lifecycle_v1,
            Some(bliss_playlist_guidance_spi::ReaderLifecycleV1::Reaped)
        );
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
                resources_v3: None,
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
