/**
 * BlissMixer: Use Bliss analysis results to create music mixes
 *
 * Copyright (c) 2022-2026 Craig Drummond <craig.p.drummond@gmail.com>
 * GPLv3 license.
 *
 **/
use crate::db;
use crate::forest;
use crate::guidance;
use crate::tree;
use actix_web::{web, HttpRequest, HttpResponse, Responder};
use bliss_audio::playlist::mahalanobis_distance;
use bliss_audio::AnalysisIndex;
use bliss_mixer_core::repeat_identity::{
    artist_repeat_matches, ArtistIdentitySet, ArtistRepeatMode, TrackIdentitySnapshot,
};
use bliss_playlist_guidance_spi::{GuidanceHostRequestV1, GuidanceHostResponseV1};
use chrono::Datelike;
use globset::Glob;
use ndarray::{Array1, Array2};
use rand::seq::SliceRandom;
use rand::thread_rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::{HashMap, HashSet};
use std::io::{BufReader, Read};
use std::num::NonZero;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Instant, SystemTime};
use strum::IntoEnumIterator;

const CHRISTMAS: &str = "christmas";
const VARIOUS: &str = "various";
const VARIOUS_ARTISTS: &str = "various artists";
const MIN_FOR_FOREST: usize = 4;
const MIN_COUNT: usize = 1;
const MAX_COUNT: usize = 50;
const MIN_NUM_SIM: usize = 5000;
const MAX_ARTIST_TRACKS: usize = 5;
// KDTree is returning squared-euc distance. So max diff = sqr(0.1) = 0.01
const MAX_ARTIST_TRACK_SIM_DIFF: f32 = 0.01;

#[derive(Serialize)]
struct AdaptiveWeightsDebug {
    algorithm: String,
    num_seeds: usize,
    blend_ratio: Option<u16>,
    weights: Vec<FeatureWeight>,
    stats: StatsDebug,
    timing_ms: TimingDebug,
}

#[derive(Serialize)]
struct StatsDebug {
    db_total: usize,
    scored: usize,
    discarded_duration: usize,
    discarded_bpm: usize,
    discarded_genre: usize,
    discarded_xmas: usize,
    discarded_album: usize,
    filtered_artist: usize,
    filtered_album: usize,
    filtered_title: usize,
    usable: usize,
}

#[derive(Serialize)]
struct TimingDebug {
    db_load: u64,
    distance_calc: u64,
    sort: u64,
    filter: u64,
    total: u64,
}

#[derive(Serialize)]
struct FeatureWeight {
    feature: String,
    weight: f32,
}

#[derive(Deserialize)]
pub struct MixParams {
    count: Option<u16>,
    filtergenre: Option<u16>,
    filterxmas: Option<u16>,
    min: Option<u32>,
    max: Option<u32>,
    maxbpmdiff: Option<i16>,
    tracks: Vec<String>,
    previous: Option<Vec<String>>,
    shuffle: Option<u16>,
    norepart: Option<u16>,
    norepalb: Option<u16>,
    genregroups: Vec<Vec<String>>,
    allgenres: Option<u16>,
    forest: Option<u16>,
    adaptiveweights: Option<u16>,
    learnedblend: Option<u16>,
    debug: Option<u16>,
    json: Option<u16>,
    artist_identity_snapshot: Option<String>,
    candidate_library_snapshot: Option<String>,
    artist_repeat_mode: Option<ArtistRepeatMode>,
}

#[derive(Deserialize)]
pub struct ListParams {
    count: Option<u16>,
    filtergenre: Option<u16>,
    filterxmas: Option<u16>,
    min: Option<u32>,
    max: Option<u32>,
    maxbpmdiff: Option<i16>,
    track: String,
    genregroups: Vec<Vec<String>>,
    allgenres: Option<u16>,
    byartist: i16,
    adaptiveweights: Option<u16>,
    learnedblend: Option<u16>,
    json: Option<u16>,
}

#[derive(Clone)]
struct Track {
    found: bool,
    id: u64,
    file: String,
    title: String,
    // Original artist, so that can use for api/list
    orig_artist: String,
    artist: String,
    artist_identity: ArtistIdentitySet,
    album_artist: String,
    album: String,
    genres: HashSet<String>,
    duration: u32,
    sim: f32,
    is_various: bool,
    bpm: i16,
}

#[derive(Clone)]
struct ArtistIdentityCacheEntry {
    path: String,
    len: u64,
    modified: Option<SystemTime>,
    snapshot: Option<Arc<TrackIdentitySnapshot>>,
}

static ARTIST_IDENTITY_CACHE: OnceLock<Mutex<Option<ArtistIdentityCacheEntry>>> = OnceLock::new();

#[derive(Clone, Serialize)]
struct TrackFile {
    file: String,
    sim: f32,
}

struct MatchedArtist {
    pos: usize,
    tracks: Vec<TrackFile>,
}

#[derive(Serialize)]
struct CandidateSnapshotTiming {
    snapshot_read_ms: u64,
    resolve_ids_ms: u64,
}

fn read_candidate_snapshot<R: Read>(reader: R) -> Result<HashSet<String>, String> {
    serde_json::from_reader(BufReader::new(reader)).map_err(|e| format!("{e}"))
}

fn candidate_ids_from_snapshot(
    db: &db::Db,
    snapshot: &str,
) -> Result<(HashSet<u64>, CandidateSnapshotTiming), String> {
    let read_start = Instant::now();
    let file = std::fs::File::open(snapshot).map_err(|e| e.to_string())?;
    let files = read_candidate_snapshot(file)?;
    let snapshot_read_ms = read_start.elapsed().as_millis() as u64;
    let resolve_start = Instant::now();
    let mut statement = db
        .conn
        .prepare("SELECT rowid, File FROM TracksV2 WHERE Ignore IS NOT 1")
        .map_err(|e| e.to_string())?;
    let rows = statement
        .query_map([], |row| {
            Ok((row.get::<_, u64>(0)?, row.get::<_, String>(1)?))
        })
        .map_err(|e| e.to_string())?;
    let mut ids = HashSet::new();
    for row in rows {
        let (id, file) = row.map_err(|e| e.to_string())?;
        if files.contains(&file) {
            ids.insert(id);
        }
    }
    Ok((
        ids,
        CandidateSnapshotTiming {
            snapshot_read_ms,
            resolve_ids_ms: resolve_start.elapsed().as_millis() as u64,
        },
    ))
}

fn library_similars(tree: &tree::Tree, metrics: &[f32; tree::DIMENSIONS], wanted: usize, allowed: Option<&HashSet<u64>>, total: usize) -> Vec<tree::Sim> {
    let Some(allowed) = allowed else {
        return tree.get_similars(metrics, NonZero::new(wanted.max(1)).unwrap());
    };
    let target = wanted.min(allowed.len());
    if target == 0 || total == 0 { return Vec::new(); }
    let mut search = wanted.max(1).min(total);
    loop {
        let result: Vec<_> = tree.get_similars(metrics, NonZero::new(search).unwrap())
            .into_iter().filter(|track| allowed.contains(&track.id)).take(target).collect();
        if result.len() >= target || search >= total { return result; }
        search = search.saturating_mul(2).min(total);
    }
}

fn get_track_from_id(db: &db::Db, id: u64) -> Track {
    let mut info = Track {
        found: false,
        id: 0,
        file: String::new(),
        title: String::new(),
        artist: String::new(),
        artist_identity: ArtistIdentitySet::default(),
        orig_artist: String::new(),
        album_artist: String::new(),
        album: String::new(),
        genres: HashSet::new(),
        duration: 0,
        sim: 0.,
        is_various: false,
        bpm: 0,
    };

    match db.get_metadata(id) {
        Ok(m) => {
            info.id = id;
            info.found = true;
            info.file = m.file;
            info.title = m.title.unwrap_or_default().to_lowercase();
            info.orig_artist = m.artist.unwrap_or_default();
            info.artist = info.orig_artist.to_lowercase();
            info.artist_identity = ArtistIdentitySet::legacy(&info.orig_artist);
            info.album_artist = m.album_artist.unwrap_or_default().to_lowercase();
            if info.album_artist.is_empty() {
                info.album = m.album.unwrap_or_default().to_lowercase() + "::" + &info.artist;
            } else {
                info.is_various =
                    info.album_artist == VARIOUS || info.album_artist == VARIOUS_ARTISTS;
                info.album = m.album.unwrap_or_default().to_lowercase() + "::" + &info.album_artist;
            }
            let genre = m.genre.unwrap_or_default();
            let genres: Vec<&str> = genre.split(';').collect();
            for g in genres {
                let trimmed = g.trim();
                if !trimmed.is_empty() {
                    info.genres.insert(String::from(trimmed.to_lowercase()));
                }
            }
            info.duration = m.duration.unwrap_or(0);
            info.bpm = (((m.tempo.unwrap_or(0.0) + 1.0) * 206.0) / 2.0) as i16;
        }
        Err(e) => {
            log::error!("Failed to read metadata. {}", e);
        }
    }
    info
}

fn get_track(db: &db::Db, track: &str) -> Track {
    let mut info = Track {
        found: false,
        id: 0,
        file: String::new(),
        title: String::new(),
        artist: String::new(),
        artist_identity: ArtistIdentitySet::default(),
        orig_artist: String::new(),
        album_artist: String::new(),
        album: String::new(),
        genres: HashSet::new(),
        duration: 0,
        sim: 0.,
        is_various: false,
        bpm: 0,
    };

    let id = db.get_rowid(track);
    if id > 0 {
        info = get_track_from_id(db, id);
        if !info.found {
            log::warn!("Could not find '{}' in DB", track);
        }
    } else {
        log::error!("Track '{}' not found in DB", track);
    }
    info
}

fn load_artist_identity_snapshot(path: Option<&str>) -> Option<Arc<TrackIdentitySnapshot>> {
    let path = path.map(str::trim).filter(|value| !value.is_empty())?;
    let metadata = match std::fs::metadata(path) {
        Ok(metadata) => metadata,
        Err(error) => {
            log::warn!(
                "Could not inspect artist identity snapshot '{}': {}",
                path,
                error
            );
            return None;
        }
    };
    let len = metadata.len();
    let modified = metadata.modified().ok();
    let cache = ARTIST_IDENTITY_CACHE.get_or_init(|| Mutex::new(None));
    {
        let guard = cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(entry) = guard.as_ref() {
            if entry.path == path && entry.len == len && entry.modified == modified {
                return entry.snapshot.clone();
            }
        }
    }

    let snapshot = match TrackIdentitySnapshot::open_read_only(path) {
        Ok(snapshot) => {
            log::debug!("Loaded {} track identities from '{}'", snapshot.len(), path);
            Some(Arc::new(snapshot))
        }
        Err(error) => {
            log::warn!(
                "Could not load artist identity snapshot '{}': {}",
                path,
                error
            );
            None
        }
    };
    let mut guard = cache
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    *guard = Some(ArtistIdentityCacheEntry {
        path: path.to_owned(),
        len,
        modified,
        snapshot: snapshot.clone(),
    });
    snapshot
}

fn get_track_from_id_with_snapshot(
    db: &db::Db,
    id: u64,
    snapshot: Option<&TrackIdentitySnapshot>,
) -> Track {
    let mut track = get_track_from_id(db, id);
    if track.found {
        if let Some(identity) = snapshot.and_then(|snapshot| snapshot.get(&track.file)) {
            track.artist_identity = identity.clone().with_legacy_credit(&track.orig_artist);
        }
    }
    track
}

fn get_track_with_snapshot(
    db: &db::Db,
    file: &str,
    snapshot: Option<&TrackIdentitySnapshot>,
) -> Track {
    let id = db.get_rowid(file);
    if id > 0 {
        let track = get_track_from_id_with_snapshot(db, id, snapshot);
        if !track.found {
            log::warn!("Could not find '{}' in DB", file);
        }
        track
    } else {
        log::error!("Track '{}' not found in DB", file);
        get_track(db, file)
    }
}

fn artist_is_filtered(
    candidate: &ArtistIdentitySet,
    blocked: &[ArtistIdentitySet],
    mode: ArtistRepeatMode,
) -> bool {
    blocked
        .iter()
        .any(|identity| artist_repeat_matches(candidate, identity, mode))
}

fn get_genres(
    genregroups: &Vec<HashSet<String>>,
    track_genres: &HashSet<String>,
    allgenres: u16,
) -> HashSet<String> {
    let mut genres: HashSet<String> = HashSet::new();

    for group in genregroups {
        if (allgenres > 0 && track_genres.is_subset(group))
            || (allgenres == 0 && track_genres.intersection(group).count() > 0)
        {
            for genre in group {
                genres.insert(genre.to_string());
            }
        }
    }
    genres
}

fn filter_genre(
    track_genres: &HashSet<String>,
    acceptable_genres: &HashSet<String>,
    all_genres_from_groups: &HashSet<String>,
) -> bool {
    let mut rv: bool = false;
    if track_genres.is_empty() {
        rv = false;
    } else if acceptable_genres.is_empty() {
        // Seed is not in a genre group...
        if !all_genres_from_groups.is_empty() && !track_genres.is_disjoint(all_genres_from_groups) {
            // ...but candidate track is in a genre group - so filter out track
            rv = true
        }
    } else {
        rv = track_genres.is_disjoint(acceptable_genres)
    }
    rv
}

fn discard_reason(
    trk: &Track,
    min: u32,
    max: u32,
    maxbpmdiff: i16,
    bpm_range: Option<(i16, i16)>,
    seed_bpm: Option<i16>,
    filtergenre: u16,
    acceptable_genres: &HashSet<String>,
    all_genres_from_groups: &HashSet<String>,
    filterxmas: u16,
    chosen_albums: Option<&HashSet<String>>,
) -> Option<&'static str> {
    if (min > 0 && trk.duration < min) || (max > 0 && trk.duration > max) {
        return Some("duration");
    }

    if maxbpmdiff > 0 && trk.bpm > 0 {
        if let Some((minbpm, maxbpm)) = bpm_range {
            if minbpm > 0
                && maxbpm > 0
                && (trk.bpm < (minbpm - maxbpmdiff) || trk.bpm > (maxbpm + maxbpmdiff))
            {
                return Some("bpm");
            }
        } else if let Some(seed_bpm) = seed_bpm {
            if seed_bpm > 0 && (trk.bpm - seed_bpm).abs() > maxbpmdiff {
                return Some("bpm");
            }
        }
    }

    if filtergenre == 1 && filter_genre(&trk.genres, acceptable_genres, all_genres_from_groups) {
        return Some("genre");
    }

    if filterxmas == 1 && trk.genres.contains(CHRISTMAS) {
        return Some("christmas");
    }

    if let Some(albums) = chosen_albums {
        if albums.contains(&trk.album) {
            return Some("album");
        }
    }

    None
}

fn log_discard(reason: &str, trk: &Track) {
    log(&format!("DISCARD({})", reason), trk);
}

impl StatsDebug {
    fn record_discard(&mut self, reason: &str) {
        match reason {
            "duration" => self.discarded_duration += 1,
            "bpm" => self.discarded_bpm += 1,
            "genre" => self.discarded_genre += 1,
            "christmas" => self.discarded_xmas += 1,
            "album" => self.discarded_album += 1,
            _ => {}
        }
    }
}

fn expand_globbed_genres(
    genregroups: &Vec<Vec<String>>,
    all_db_genres: &HashSet<String>,
) -> Vec<HashSet<String>> {
    let mut expanded: Vec<HashSet<String>> = Vec::new();

    for group in genregroups {
        let mut gset: HashSet<String> = HashSet::new();
        for genre in group {
            let lgenre = genre.to_lowercase();
            let glob = Glob::new(&lgenre).unwrap().compile_matcher();
            for item in all_db_genres {
                if glob.is_match(item) {
                    gset.insert(item.to_string());
                }
            }
        }
        expanded.push(gset);
    }
    expanded
}

fn log(reason: &str, trk: &Track) {
    log::debug!(
        "{} File:{}, Title:{}, Album/Artist:{}, Dur:{}, Sim:{:.18}, Genres:{:?}, BPM:{}",
        reason,
        trk.file,
        trk.title,
        trk.album,
        trk.duration,
        trk.sim,
        trk.genres,
        trk.bpm
    );
}

pub async fn mix(req: HttpRequest, payload: web::Json<MixParams>) -> HttpResponse {
    let tree = req.app_data::<web::Data<tree::Tree>>().unwrap();
    let all_db_genres = req.app_data::<web::Data<HashSet<String>>>().unwrap();
    let db_path = req.app_data::<web::Data<String>>().unwrap();
    let db = db::Db::new(db_path);
    let (candidate_ids, candidate_timing) = match payload.candidate_library_snapshot.as_deref() {
        Some(path) => match candidate_ids_from_snapshot(&db, path) {
            Ok((ids, timing)) => (Some(ids), Some(timing)),
            Err(error) => {
                return HttpResponse::BadRequest()
                    .body(format!("Cannot read candidate library snapshot: {error}"))
            }
        },
        None => (None, None),
    };
    let candidate_search_total: usize = if candidate_ids.is_some() {
        db.conn.query_row("SELECT COUNT(*) FROM TracksV2 WHERE Ignore IS NOT 1", [], |row| row.get(0)).unwrap_or(0)
    } else { 0 };
    let mut count = payload.count.unwrap_or(5) as usize;
    let filtergenre = payload.filtergenre.unwrap_or(0);
    let mut filterxmas = payload.filterxmas.unwrap_or(0);
    let min = payload.min.unwrap_or(0);
    let max = payload.max.unwrap_or(0);
    let maxbpmdiff = payload.maxbpmdiff.unwrap_or(0);
    let shuffle = payload.shuffle.unwrap_or(0);
    let norepart = payload.norepart.unwrap_or(0);
    let norepalb = payload.norepalb.unwrap_or(0);
    let artist_repeat_mode = payload.artist_repeat_mode.unwrap_or_default();
    let artist_identity_snapshot =
        load_artist_identity_snapshot(payload.artist_identity_snapshot.as_deref());
    let genregroups = expand_globbed_genres(&payload.genregroups, &all_db_genres);
    let allgenres = payload.allgenres.unwrap_or(0);
    let mut useforest = payload.forest.unwrap_or(0);
    let useadaptiveweights = payload.adaptiveweights.unwrap_or(0);
    let learnedblend = payload.learnedblend.unwrap_or(50).min(100);
    let wantdebug = payload.debug.unwrap_or(0) == 1;
    let mut seeds: Vec<Track> = Vec::new();
    // Tracks filtered out due to title matching seed or chosen track
    let mut filter_out_titles: HashSet<String> = HashSet::new();
    // Tracks filtered out due to artist matching seed or chosen track
    let mut filter_out_artists: Vec<ArtistIdentitySet> = Vec::new();
    // Tracks filtered out due to album matching seed or chosen track
    let mut filter_out_albums: HashSet<String> = HashSet::new();
    // IDs of seeds, previous, and chosen tracks - to prevent duplicates
    let mut filter_out_ids: HashSet<u64> = HashSet::new();
    // All acceptable genres
    let mut acceptable_genres: HashSet<String> = HashSet::new();
    // All genres that are in a group, genres not in a group are in 'other genres'
    let mut all_genres_from_groups: HashSet<String> = HashSet::new();
    // Albums from matching tracks. Don't want same album chosen twice, even if
    // norepalb is 0 or album is a VA album.
    let mut chosen_albums: HashSet<String> = HashSet::new();
    let mut debug_info: Option<AdaptiveWeightsDebug> = None;
    let json_output = payload.json.unwrap_or(0) == 1;

    if count < MIN_COUNT {
        count = MIN_COUNT;
    } else if count > MAX_COUNT {
        count = MAX_COUNT;
    }

    if filterxmas == 1 && chrono::Local::now().month() == 12 {
        filterxmas = 0;
    }

    for group in &genregroups {
        for genre in group {
            all_genres_from_groups.insert(genre.to_string());
        }
    }

    // Find previous in DB
    if let Some(previous) = &payload.previous {
        let mut pcount = 0;
        for track in previous {
            let trk: Track =
                get_track_with_snapshot(&db, track, artist_identity_snapshot.as_deref());
            if !trk.found {
                continue;
            }
            filter_out_ids.insert(trk.id);
            if !trk.title.is_empty() {
                filter_out_titles.insert(trk.title);
            }
            if pcount < norepart && !trk.artist.is_empty() {
                filter_out_artists.push(trk.artist_identity);
            }
            if pcount < norepalb && !trk.album.is_empty() {
                filter_out_albums.insert(trk.album);
            }
            pcount += 1;
            if filtergenre == 1 && !trk.genres.is_empty() {
                let genres = get_genres(&genregroups, &trk.genres, allgenres);
                acceptable_genres.extend(genres);
            }
        }
    }

    let mut minbpm: i16 = 500;
    let mut maxbpm: i16 = 0;

    // Find seeds in DB
    for track in &payload.tracks {
        let trk: Track = get_track_with_snapshot(&db, track, artist_identity_snapshot.as_deref());
        if !trk.found {
            continue;
        }
        if filtergenre == 1 {
            let genres = get_genres(&genregroups, &trk.genres, allgenres);
            acceptable_genres.extend(genres.clone());
        }
        filter_out_ids.insert(trk.id);
        if !trk.title.is_empty() {
            filter_out_titles.insert(trk.title.clone());
        }
        if trk.bpm > maxbpm {
            maxbpm = trk.bpm
        }
        if trk.bpm < minbpm {
            minbpm = trk.bpm
        }
        seeds.push(trk);
    }

    log::debug!(
        "filtergenre:{}, filterxmas:{}, min:{}, max:{}, shuffle:{}, norepart:{}, norepalb:{}",
        filtergenre,
        filterxmas,
        min,
        max,
        shuffle,
        norepart,
        norepalb
    );

    if filtergenre == 1 {
        log::debug!("Acceptable genres: {:?}", acceptable_genres);
    }

    // List of tracks that have passed filtering
    let mut chosen: Vec<TrackFile> = Vec::new();
    // List of tracks that were filtered due to meta-data
    let mut filtered: Vec<TrackFile> = Vec::new();
    // Map of artist name to list of similar tracks. If we are shuffling
    // and an artist has multiple similar tracks we will choose one at random
    let mut matched_artists: HashMap<String, MatchedArtist> = HashMap::new();
    // How many simlar tracks should we locate in total?
    let mut similarity_count: usize = count;
    if shuffle == 1 && count < 20 {
        similarity_count = count * 5;
    }

    let mut fseeds: Vec<forest::Track> = Vec::new();
    if useforest > 0 && useadaptiveweights == 0 && seeds.len() >= MIN_FOR_FOREST {
        for seed in seeds.clone() {
            if let Ok(metrics) = db.get_metrics(seed.id) {
                let track = forest::Track {
                    id: seed.id,
                    metrics: metrics,
                };
                fseeds.push(track)
            }
        }
    }

    if useadaptiveweights == 1 {
        // Adaptive weighting: compute weight matrix from seed variance, then
        // scan and re-rank candidates with adaptive distances.
        let learned_matrix = req.app_data::<web::Data<Option<Array2<f32>>>>().unwrap();

        // Collect raw (unweighted) metrics for all seeds
        let mut seed_raw_metrics: Vec<[f32; tree::DIMENSIONS]> = Vec::new();
        for seed in &seeds {
            if let Ok(raw) = db.get_raw_metrics(seed.id) {
                seed_raw_metrics.push(raw);
            }
        }

        // Determine the weight matrix to use.
        let selection = crate::adaptive::select_matrix(
            &seed_raw_metrics,
            learned_matrix.get_ref().as_ref(),
            learnedblend,
        );
        let weight_matrix = selection.matrix;
        let algorithm_name = selection.algorithm_name;

        if let Some(ref matrix) = weight_matrix {
            log::debug!("Using adaptive weighting algorithm");
            let t_total = Instant::now();

            if wantdebug {
                // Build debug info with the diagonal weights
                let weights_summary: Vec<String> = AnalysisIndex::iter()
                    .enumerate()
                    .filter(|&(i, _)| matrix[[i, i]] > 0.01)
                    .map(|(i, idx)| format!("{:?}={:.3}", idx, matrix[[i, i]]))
                    .collect();
                log::debug!(
                    "Adaptive weights (non-trivial): {}",
                    weights_summary.join(", ")
                );
            }

            // Compute the mean of seed raw metrics (to use as the "ideal" point)
            let mean_raw = crate::adaptive::mean_metrics(&seed_raw_metrics)
                .expect("an adaptive matrix requires at least one seed");

            // Full DB scan: compute Mahalanobis distance for every track
            let t_db = Instant::now();
            let all_raw = db.get_all_raw_metrics();
            let db_load_ms = t_db.elapsed().as_millis() as u64;
            log::debug!("DB load: {} tracks in {}ms", all_raw.len(), db_load_ms);

            // Score all tracks using adaptive Mahalanobis distance
            let t_dist = Instant::now();
            let mean_arr = Array1::from_vec(mean_raw.to_vec());
            let mut scored: Vec<(u64, f32)> = all_raw
                .par_iter()
                .filter_map(|(id, raw)| {
                    if filter_out_ids.contains(id)
                        || candidate_ids
                            .as_ref()
                            .map_or(false, |ids| !ids.contains(id))
                    {
                        None
                    } else {
                        let raw_arr = Array1::from_vec(raw.to_vec());
                        let dist = mahalanobis_distance(&mean_arr, &raw_arr, matrix);
                        Some((*id, dist))
                    }
                })
                .collect();
            let distance_calc_ms = t_dist.elapsed().as_millis() as u64;
            let scored_count = scored.len();
            log::debug!(
                "Distance calculation: {} tracks scored in {}ms",
                scored_count,
                distance_calc_ms
            );

            let t_sort = Instant::now();
            scored.sort_by(|a, b| a.1.total_cmp(&b.1));
            let sort_ms = t_sort.elapsed().as_millis() as u64;
            log::debug!("Sort: {}ms", sort_ms);

            // Apply filters and build chosen list
            let t_filter = Instant::now();
            let mut stats = StatsDebug {
                db_total: all_raw.len(),
                scored: scored_count,
                discarded_duration: 0,
                discarded_bpm: 0,
                discarded_genre: 0,
                discarded_xmas: 0,
                discarded_album: 0,
                filtered_artist: 0,
                filtered_album: 0,
                filtered_title: 0,
                usable: 0,
            };
            for (cid, dist) in scored {
                filter_out_ids.insert(cid);
                let mut trk: Track =
                    get_track_from_id_with_snapshot(&db, cid, artist_identity_snapshot.as_deref());
                trk.sim = dist;
                if let Some(reason) = discard_reason(
                    &trk,
                    min,
                    max,
                    maxbpmdiff,
                    Some((minbpm, maxbpm)),
                    None,
                    filtergenre,
                    &acceptable_genres,
                    &all_genres_from_groups,
                    filterxmas,
                    Some(&chosen_albums),
                ) {
                    log_discard(reason, &trk);
                    stats.record_discard(reason);
                    continue;
                }
                let track_file = TrackFile {
                    file: trk.file.clone(),
                    sim: trk.sim,
                };
                if norepart > 0
                    && artist_is_filtered(
                        &trk.artist_identity,
                        &filter_out_artists,
                        artist_repeat_mode,
                    )
                {
                    log("FILTER(artist)", &trk);
                    stats.filtered_artist += 1;

                    if shuffle == 1 {
                        match matched_artists.get_mut(&trk.artist) {
                            Some(artist) => {
                                if artist.tracks.len() < MAX_ARTIST_TRACKS
                                    && (dist - artist.tracks[0].sim).abs()
                                        < MAX_ARTIST_TRACK_SIM_DIFF
                                {
                                    artist.tracks.push(track_file.clone())
                                }
                            }
                            None => {}
                        }
                    }

                    filtered.push(track_file);
                    continue;
                }
                if !trk.is_various && norepalb > 0 && filter_out_albums.contains(&trk.album) {
                    log("FILTER(album)", &trk);
                    stats.filtered_album += 1;
                    filtered.push(track_file);
                    continue;
                }
                if filter_out_titles.contains(&trk.title) {
                    log("FILTER(title)", &trk);
                    stats.filtered_title += 1;
                    filtered.push(track_file);
                    continue;
                }
                log("USABLE", &trk);
                stats.usable += 1;
                filter_out_titles.insert(trk.title.clone());
                if norepart > 0 {
                    filter_out_artists.push(trk.artist_identity.clone());
                }
                if norepalb > 0 {
                    filter_out_albums.insert(trk.album.clone());
                }
                chosen_albums.insert(trk.album.clone());
                chosen.push(track_file.clone());

                if shuffle == 1 {
                    let mut matched_artist = MatchedArtist {
                        pos: chosen.len() - 1,
                        tracks: Vec::new(),
                    };
                    matched_artist.tracks.push(track_file);
                    matched_artists.insert(trk.artist.clone(), matched_artist);
                }

                if chosen.len() >= similarity_count {
                    break;
                }
            }
            let filter_ms = t_filter.elapsed().as_millis() as u64;
            let total_ms = t_total.elapsed().as_millis() as u64;
            log::debug!(
                "Filter+select: {}ms, Total adaptive weights: {}ms",
                filter_ms,
                total_ms
            );

            // Store debug info only if requested
            if wantdebug {
                let feature_weights: Vec<FeatureWeight> = AnalysisIndex::iter()
                    .enumerate()
                    .map(|(i, idx)| FeatureWeight {
                        feature: format!("{:?}", idx),
                        weight: matrix[[i, i]],
                    })
                    .collect();
                debug_info = Some(AdaptiveWeightsDebug {
                    algorithm: algorithm_name.clone(),
                    num_seeds: seed_raw_metrics.len(),
                    blend_ratio: if algorithm_name.starts_with("blended") {
                        Some(learnedblend)
                    } else {
                        None
                    },
                    weights: feature_weights,
                    stats,
                    timing_ms: TimingDebug {
                        db_load: db_load_ms,
                        distance_calc: distance_calc_ms,
                        sort: sort_ms,
                        filter: filter_ms,
                        total: total_ms,
                    },
                });
            }
        } else {
            // No adaptive matrix available; fall back to the standard algorithm.
            log::debug!("Adaptive weighting requested but no weight matrix available, falling back to standard algorithm");
            useforest = 0;
            // Fall through to standard algorithm below
        }
    }

    // Only run forest/standard if adaptive weighting didn't produce results
    if chosen.is_empty() {
        if fseeds.len() >= MIN_FOR_FOREST {
            log::debug!("Using extended isolation forest algorithm");
            let mut forest: tree::AnalysisDetails = tree::AnalysisDetails::new();
            let mut forest_ids: HashSet<u64> = HashSet::new();
            let num_per_file = ((10000 / fseeds.len()) as usize).min(1000);
            for seed in seeds {
                if let Ok(metrics) = db.get_metrics(seed.id) {
                    log::debug!(
                        "Looking for {} tracks similar to '{}'",
                        num_per_file,
                        seed.file
                    );
                    let sim_tracks = library_similars(tree, &metrics, num_per_file, candidate_ids.as_ref(), candidate_search_total);
                    for sim_track in sim_tracks {
                        if !forest_ids.contains(&sim_track.id)
                            && candidate_ids
                                .as_ref()
                                .map_or(true, |ids| ids.contains(&sim_track.id))
                        {
                            if let Ok(smetrics) = db.get_metrics(sim_track.id) {
                                forest.values.push(smetrics);
                                forest.ids.push(sim_track.id);
                                forest_ids.insert(sim_track.id);
                            }
                        }
                    }
                }
            }

            log::debug!("Forest size: {}", forest.values.len());
            for track in forest::sort_by_closest(&forest, &fseeds) {
                if filter_out_ids.contains(&track.id) {
                    continue;
                }
                filter_out_ids.insert(track.id);
                let trk: Track = get_track_from_id_with_snapshot(
                    &db,
                    track.id,
                    artist_identity_snapshot.as_deref(),
                );
                if let Some(reason) = discard_reason(
                    &trk,
                    min,
                    max,
                    maxbpmdiff,
                    Some((minbpm, maxbpm)),
                    None,
                    filtergenre,
                    &acceptable_genres,
                    &all_genres_from_groups,
                    filterxmas,
                    Some(&chosen_albums),
                ) {
                    log_discard(reason, &trk);
                    continue;
                }
                let track_file = TrackFile {
                    file: trk.file.clone(),
                    sim: 1.0,
                };
                if norepart > 0
                    && artist_is_filtered(
                        &trk.artist_identity,
                        &filter_out_artists,
                        artist_repeat_mode,
                    )
                {
                    log("FILTER(artist)", &trk);
                    filtered.push(track_file);
                    continue;
                }
                if !trk.is_various && norepalb > 0 && filter_out_albums.contains(&trk.album) {
                    log("FILTER(album)", &trk);
                    filtered.push(track_file);
                    continue;
                }
                if filter_out_titles.contains(&trk.title) {
                    log("FILTER(title)", &trk);
                    filtered.push(track_file);
                    continue;
                }
                log("USABLE", &trk);
                filter_out_titles.insert(trk.title.clone());
                if norepart > 0 {
                    filter_out_artists.push(trk.artist_identity.clone());
                }
                if norepalb > 0 {
                    filter_out_albums.insert(trk.album.clone());
                }
                chosen_albums.insert(trk.album.clone());
                chosen.push(track_file.clone());

                if chosen.len() >= similarity_count {
                    break;
                }
            }
        } else {
            log::debug!("Using standard algorithm");
            useforest = 0;

            // Map of id to its position in chosen. This is used incase a track
            // matches multiple seeds. In which case we want the sim value to
            // be the lowest of its matches
            let mut id_to_pos: HashMap<u64, usize> = HashMap::new();

            // How many tracks per seed?
            let mut tracks_per_seed = similarity_count;
            if similarity_count < 15 {
                tracks_per_seed = similarity_count * 3;
            }

            // How many similar tracks should we get from KDTree?
            let mut num_sim = count * seeds.len() * 50;
            if num_sim < MIN_NUM_SIM {
                num_sim = MIN_NUM_SIM;
            }

            for seed in seeds {
                let mut accepted_for_seed = 0;
                if let Ok(metrics) = db.get_metrics(seed.id) {
                    log::debug!("Looking for tracks similar to '{}'", seed.file);
                    let sim_tracks = library_similars(tree, &metrics, num_sim, candidate_ids.as_ref(), candidate_search_total);
                    for sim_track in sim_tracks {
                        if candidate_ids
                            .as_ref()
                            .map_or(false, |ids| !ids.contains(&sim_track.id))
                        {
                            continue;
                        }
                        if filter_out_ids.contains(&sim_track.id) {
                            // Seen from previous seed, so set similarity to lowest value
                            match id_to_pos.get(&sim_track.id) {
                                Some(pos) => {
                                    if chosen[*pos].sim > sim_track.sim {
                                        chosen[*pos].sim = sim_track.sim;
                                    }
                                }
                                None => {}
                            }
                        } else {
                            filter_out_ids.insert(sim_track.id);
                            let mut trk: Track = get_track_from_id_with_snapshot(
                                &db,
                                sim_track.id,
                                artist_identity_snapshot.as_deref(),
                            );
                            trk.sim = sim_track.sim;
                            if let Some(reason) = discard_reason(
                                &trk,
                                min,
                                max,
                                maxbpmdiff,
                                None,
                                Some(seed.bpm),
                                filtergenre,
                                &acceptable_genres,
                                &all_genres_from_groups,
                                filterxmas,
                                Some(&chosen_albums),
                            ) {
                                log_discard(reason, &trk);
                                continue;
                            }
                            let track_file = TrackFile {
                                file: trk.file.clone(),
                                sim: trk.sim,
                            };
                            if norepart > 0
                                && artist_is_filtered(
                                    &trk.artist_identity,
                                    &filter_out_artists,
                                    artist_repeat_mode,
                                )
                            {
                                log("FILTER(artist)", &trk);

                                if shuffle == 1 {
                                    // We have seen this artist before. If this track is close in similarity
                                    // to the first from this artist then store it - we will choose a random
                                    // track later.
                                    match matched_artists.get_mut(&trk.artist) {
                                        Some(artist) => {
                                            if artist.tracks.len() < MAX_ARTIST_TRACKS
                                                && (sim_track.sim - artist.tracks[0].sim).abs()
                                                    < MAX_ARTIST_TRACK_SIM_DIFF
                                            {
                                                artist.tracks.push(track_file.clone())
                                            }
                                        }
                                        None => {}
                                    }
                                }

                                filtered.push(track_file);
                                continue;
                            }
                            if !trk.is_various
                                && norepalb > 0
                                && filter_out_albums.contains(&trk.album)
                            {
                                log("FILTER(album)", &trk);
                                filtered.push(track_file);
                                continue;
                            }
                            if filter_out_titles.contains(&trk.title) {
                                log("FILTER(title)", &trk);
                                filtered.push(track_file);
                                continue;
                            }
                            log("USABLE", &trk);
                            filter_out_titles.insert(trk.title.clone());
                            if norepart > 0 {
                                filter_out_artists.push(trk.artist_identity.clone());
                            }
                            if norepalb > 0 {
                                filter_out_albums.insert(trk.album.clone());
                            }
                            chosen_albums.insert(trk.album.clone());
                            id_to_pos.insert(trk.id, chosen.len());
                            chosen.push(track_file.clone());

                            if shuffle == 1 {
                                // Store this track linked to artist. Next time we see artist we
                                // will extend this list of tracks so that we can choose a random
                                // one later.
                                let mut matched_artist = MatchedArtist {
                                    pos: chosen.len() - 1,
                                    tracks: Vec::new(),
                                };
                                matched_artist.tracks.push(track_file);
                                matched_artists.insert(trk.artist.clone(), matched_artist);
                            }

                            accepted_for_seed += 1;
                            if accepted_for_seed >= tracks_per_seed {
                                break;
                            }
                        }
                    }
                }
            }
        }
    } // end forest/standard fallback

    db.close();

    log::debug!(
        "similar_tracks: {}, filtered_tracks:{}",
        chosen.len(),
        filtered.len()
    );
    if useforest != 1 {
        let mut min_count: usize = 2;
        if min_count > count {
            min_count = count;
        }

        if shuffle == 1 {
            // For each artist that had multiple similar tracks, choose one at random
            for (name, info) in matched_artists {
                if info.tracks.len() > 1 {
                    log::debug!(
                        "Choosing random track for {} ({} tracks)",
                        name,
                        info.tracks.len()
                    );
                    match info.tracks.choose(&mut thread_rng()) {
                        Some(trk) => {
                            chosen[info.pos].file = trk.file.clone();
                        }
                        None => {}
                    }
                }
            }
        }

        // Too few tracks? Choose some from filtered...
        if chosen.len() < min_count && !filtered.is_empty() {
            filtered.sort_by(|a, b| a.sim.total_cmp(&b.sim));
            while chosen.len() < min_count && !filtered.is_empty() {
                chosen.push(filtered.remove(0));
            }
        }
    }

    // Sort by similarity
    chosen.sort_by(|a, b| a.sim.total_cmp(&b.sim));

    if shuffle == 1 {
        // Take top 'similarity_count' tracks
        chosen.truncate(similarity_count);
        // Shuffle
        chosen.shuffle(&mut thread_rng());
    }

    // Take 'count' tracks
    chosen.truncate(count);

    let mut http_resp = HttpResponse::Ok();
    if candidate_ids.is_some() {
        http_resp.set_header("X-Bliss-Candidate-Library", "enforced");
    }
    if let Some(timing) = candidate_timing {
        if let Ok(json) = serde_json::to_string(&timing) {
            http_resp.set_header("X-Bliss-Candidate-Timing", json);
        }
    }
    if let Some(di) = debug_info {
        if let Ok(json) = serde_json::to_string(&di) {
            log::debug!("Adaptive weights debug: {}", json);
            http_resp.set_header("X-Bliss-Debug", json);
        }
    }

    let mut resp = String::new();
    if json_output {
        http_resp.content_type("application/json; charset=utf-8");
        resp = json!(chosen).to_string();
    } else {
        http_resp.content_type("text/plain; charset=utf-8");
        for track in chosen {
            resp += &track.file;
            resp += "\n";
        }
    }

    http_resp.body(resp)
}

pub async fn list(req: HttpRequest, payload: web::Json<ListParams>) -> impl Responder {
    let db_path = req.app_data::<web::Data<String>>().unwrap();
    let all_db_genres = req.app_data::<web::Data<HashSet<String>>>().unwrap();
    let db = db::Db::new(db_path);
    let mut count = payload.count.unwrap_or(5) as usize;
    let filtergenre = payload.filtergenre.unwrap_or(0);
    let mut filterxmas = payload.filterxmas.unwrap_or(0);
    let min = payload.min.unwrap_or(0);
    let max = payload.max.unwrap_or(0);
    let maxbpmdiff = payload.maxbpmdiff.unwrap_or(0);
    let track = &payload.track;
    let byartist = payload.byartist;
    let useadaptiveweights = payload.adaptiveweights.unwrap_or(0);
    let learnedblend = payload.learnedblend.unwrap_or(50).min(100);
    let genregroups = expand_globbed_genres(&payload.genregroups, &all_db_genres);
    let allgenres = payload.allgenres.unwrap_or(0);
    let mut acceptable_genres: HashSet<String> = HashSet::new();
    let mut all_genres_from_groups: HashSet<String> = HashSet::new();
    let mut chosen: Vec<String> = Vec::new();
    let mut filter_out_titles: HashSet<String> = HashSet::new();
    let json_output = payload.json.unwrap_or(0) == 1;

    if filterxmas == 1 && chrono::Local::now().month() == 12 {
        filterxmas = 0;
    }

    if count < MIN_COUNT {
        count = MIN_COUNT;
    } else if count > MAX_COUNT {
        count = MAX_COUNT;
    }

    log::debug!("Looking for tracks similar to '{}'", track);
    let seed: Track = get_track(&db, track);
    if seed.found {
        if filtergenre == 1 {
            for group in &genregroups {
                for genre in group {
                    all_genres_from_groups.insert(genre.to_string());
                }
            }
            if !seed.genres.is_empty() {
                let genres = get_genres(&genregroups, &seed.genres, allgenres);
                acceptable_genres.extend(genres);
            }
        }
        filter_out_titles.insert(seed.title);
        if let Ok(metrics) = db.get_metrics(seed.id) {
            let mut sim_tracks: Vec<tree::Sim> = Vec::new();

            if useadaptiveweights == 1 {
                let learned_matrix = req.app_data::<web::Data<Option<Array2<f32>>>>().unwrap();
                if let Ok(raw_seed) = db.get_raw_metrics(seed.id) {
                    let selection = crate::adaptive::select_matrix(
                        &[raw_seed],
                        learned_matrix.get_ref().as_ref(),
                        learnedblend,
                    );
                    if let Some(matrix) = selection.matrix {
                        let candidates = if byartist == 1 {
                            db.get_raw_metrics_by_artist(&seed.orig_artist)
                        } else {
                            db.get_all_raw_metrics()
                        };
                        sim_tracks =
                            adaptive_list_similarities(seed.id, &raw_seed, &candidates, &matrix);
                        log::debug!(
                            "Using {} for similar-track list (byartist={})",
                            selection.algorithm_name,
                            byartist
                        );
                    }
                }
            }

            if sim_tracks.is_empty() {
                if useadaptiveweights == 1 {
                    log::debug!(
                        "Adaptive list scoring unavailable; falling back to static weights"
                    );
                }
                if byartist == 1 {
                    let vals = db.load_artist_tree(&seed.orig_artist);
                    let tree = tree::Tree::new(&vals);
                    sim_tracks
                        .extend(tree.get_similars(&metrics, NonZero::new(MIN_NUM_SIM).unwrap()));
                } else {
                    let tree = req.app_data::<web::Data<tree::Tree>>().unwrap();
                    sim_tracks
                        .extend(tree.get_similars(&metrics, NonZero::new(MIN_NUM_SIM).unwrap()));
                }
            }

            for sim_track in sim_tracks {
                let mut trk: Track = get_track_from_id(&db, sim_track.id);
                trk.sim = sim_track.sim;
                if let Some(reason) = discard_reason(
                    &trk,
                    min,
                    max,
                    maxbpmdiff,
                    None,
                    Some(seed.bpm),
                    0,
                    &acceptable_genres,
                    &all_genres_from_groups,
                    0,
                    None,
                ) {
                    log_discard(reason, &trk);
                    continue;
                }
                if filter_out_titles.contains(&trk.title) {
                    log("FILTER(title)", &trk);
                    continue;
                }
                if let Some(reason) = discard_reason(
                    &trk,
                    0,
                    0,
                    0,
                    None,
                    None,
                    filtergenre,
                    &acceptable_genres,
                    &all_genres_from_groups,
                    filterxmas,
                    None,
                ) {
                    log_discard(reason, &trk);
                    continue;
                }
                chosen.push(trk.file);
                if chosen.len() >= count {
                    break;
                }
                filter_out_titles.insert(trk.title);
            }
        }
    }

    let mut http_resp = HttpResponse::Ok();
    let mut resp = String::new();
    if json_output {
        http_resp.content_type("application/json; charset=utf-8");
        resp = json!(chosen).to_string();
    } else {
        http_resp.content_type("text/plain; charset=utf-8");
        for track in chosen {
            resp += &track;
            resp += "\n";
        }
    }

    http_resp.body(resp)
}

/// The request contains a full admitted cohort even when native scoring is batched.
/// Bound the endpoint separately rather than increasing other API limits.
pub fn guidance_score_resource() -> actix_web::Resource {
    web::resource("/api/guidance/score")
        .app_data(web::JsonConfig::default().limit(guidance::MAX_HOST_REQUEST_BYTES))
        .route(web::post().to(guidance_score))
}

/// Runs one trusted, bounded provider session for an already Bliss-qualified
/// DSTM candidate batch. The caller falls back to Bliss-only results when the
/// returned `valid` flag is false.
pub async fn guidance_score(payload: web::Json<GuidanceHostRequestV1>) -> HttpResponse {
    let request = payload.into_inner();
    let response: GuidanceHostResponseV1 =
        match web::block(move || Ok::<_, std::io::Error>(guidance::score(request))).await {
            Ok(response) => response,
            Err(error) => GuidanceHostResponseV1 {
                reader_lifecycle_v1: None,
                response_version: "guidance_host_response_v1".into(),
                valid: false,
                signals: vec![],
                v3_signals: vec![],
                diagnostics: bliss_playlist_guidance_spi::Diagnostics::default(),
                selection_trace: None,
                diagnostic: format!("native guidance task failed: {error}"),
            },
        };
    HttpResponse::Ok().json(response)
}

fn adaptive_list_similarities(
    seed_id: u64,
    seed: &[f32; tree::DIMENSIONS],
    candidates: &[(u64, [f32; tree::DIMENSIONS])],
    matrix: &Array2<f32>,
) -> Vec<tree::Sim> {
    let mut similarities: Vec<tree::Sim> = candidates
        .par_iter()
        .filter_map(|(id, metrics)| {
            (*id != seed_id).then(|| tree::Sim {
                id: *id,
                sim: bliss_mixer_core::scoring::adaptive_distance(seed, metrics, matrix),
            })
        })
        .collect();
    similarities.sort_by(|left, right| left.sim.total_cmp(&right.sim));
    similarities.truncate(MIN_NUM_SIM);
    similarities
}

pub async fn guidance_capabilities() -> impl Responder {
    web::Json(guidance::capabilities())
}

pub async fn ready() -> impl Responder {
    "1"
}

#[cfg(test)]
mod list_tests {
    use super::*;

    #[test]
    fn candidate_snapshot_reader_batches_underlying_reads() {
        use std::io::Read;
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountingReader<'a> {
            input: &'a [u8],
            calls: &'a AtomicUsize,
        }
        impl Read for CountingReader<'_> {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                self.calls.fetch_add(1, Ordering::Relaxed);
                self.input.read(buf)
            }
        }
        let calls = AtomicUsize::new(0);
        let input = format!("[{}]", vec!["\"inside.flac\""; 2000].join(","));
        let files = read_candidate_snapshot(CountingReader {
            input: input.as_bytes(),
            calls: &calls,
        }).unwrap();
        assert_eq!(files, ["inside.flac".to_string()].iter().cloned().collect());
        assert!(
            calls.load(Ordering::Relaxed) < 20,
            "snapshot reads must be buffered"
        );
    }

    #[test]
    fn mix_keeps_new_candidates_within_snapshot_in_all_search_modes() {
        actix_web::rt::System::new("library-test").block_on(async {
        use actix_web::test;
        let base = std::env::temp_dir().join(format!("bliss-mix-library-{}", std::process::id()));
        std::fs::create_dir_all(&base).unwrap();
        let db_path = base.join("tracks.sqlite");
        let snapshot = base.join("members.json");
        let database = db::Db::new(&db_path.to_string_lossy().into_owned());
        let mut columns = vec!["Tempo", "Zcr", "MeanSpectralCentroid", "StdDevSpectralCentroid", "MeanSpectralRolloff", "StdDevSpectralRolloff", "MeanSpectralFlatness", "StdDevSpectralFlatness", "MeanLoudness", "StdDevLoudness"];
        let chroma: Vec<String> = (1..=13).map(|i| format!("Chroma{i}")).collect();
        columns.extend(chroma.iter().map(String::as_str));
        let metrics = columns.iter().map(|name| format!("{name} REAL")).collect::<Vec<_>>().join(", ");
        database.conn.execute_batch(&format!("CREATE TABLE TracksV2 (File TEXT, Title TEXT, Artist TEXT, AlbumArtist TEXT, Album TEXT, Genre TEXT, Duration INTEGER, {metrics}, Ignore INTEGER);" )).unwrap();
        for (i, name) in ["seed1", "seed2", "seed3", "seed4", "inside", "outside"].iter().enumerate() {
            let values = (0..23).map(|j| format!("{}", ((i + j) as f32) / 100.0)).collect::<Vec<_>>().join(",");
            database.conn.execute_batch(&format!("INSERT INTO TracksV2 VALUES ('{name}.flac', '{name}', '{name}', '{name}', '{name}', 'rock', 180, {values}, 0);" )).unwrap();
        }
        std::fs::write(&snapshot, "[\"inside.flac\"]").unwrap();
        let details = database.load();
        let mixer_tree = tree::Tree::new(&details);
        database.close();
        for (forest, adaptive) in [(0, 0), (0, 1), (1, 0)] {
            let payload = serde_json::json!({"tracks": ["seed1.flac", "seed2.flac", "seed3.flac", "seed4.flac"], "genregroups": [], "count": 2, "forest": forest, "adaptiveweights": adaptive, "candidate_library_snapshot": snapshot.to_str().unwrap()});
            let req = test::TestRequest::default()
                .app_data(web::Data::new(mixer_tree.clone()))
                .app_data(web::Data::new(HashSet::<String>::new()))
                .app_data(web::Data::new(db_path.to_string_lossy().into_owned()))
                .app_data(web::Data::new(None::<Array2<f32>>))
                .to_http_request();
            let mut response = mix(req, web::Json(serde_json::from_value(payload).unwrap())).await;
            assert_eq!(response.headers().get("X-Bliss-Candidate-Library").unwrap(), "enforced");
            let timing: serde_json::Value = serde_json::from_str(
                response.headers().get("X-Bliss-Candidate-Timing").unwrap().to_str().unwrap(),
            ).unwrap();
            assert!(timing["snapshot_read_ms"].is_u64());
            assert!(timing["resolve_ids_ms"].is_u64());
            let body = match response.take_body() {
                actix_web::body::ResponseBody::Body(actix_web::body::Body::Bytes(bytes))
                | actix_web::body::ResponseBody::Other(actix_web::body::Body::Bytes(bytes)) => bytes,
                _ => panic!("expected a byte response body"),
            };
            assert_eq!(std::str::from_utf8(&body).unwrap(), "inside.flac\n", "forest={forest}, adaptive={adaptive}");
        }
        std::fs::write(&snapshot, "[]").unwrap();
        for (forest, adaptive) in [(0, 0), (0, 1), (1, 0)] {
            let payload = serde_json::json!({"tracks": ["seed1.flac", "seed2.flac", "seed3.flac", "seed4.flac"], "genregroups": [], "count": 2, "forest": forest, "adaptiveweights": adaptive, "candidate_library_snapshot": snapshot.to_str().unwrap()});
            let req = test::TestRequest::default()
                .app_data(web::Data::new(mixer_tree.clone()))
                .app_data(web::Data::new(HashSet::<String>::new()))
                .app_data(web::Data::new(db_path.to_string_lossy().into_owned()))
                .app_data(web::Data::new(None::<Array2<f32>>))
                .to_http_request();
            let mut response = mix(req, web::Json(serde_json::from_value(payload).unwrap())).await;
            assert_eq!(response.headers().get("X-Bliss-Candidate-Library").unwrap(), "enforced");
            match response.take_body() {
                actix_web::body::ResponseBody::Body(actix_web::body::Body::Bytes(bytes))
                | actix_web::body::ResponseBody::Other(actix_web::body::Body::Bytes(bytes)) => assert!(bytes.is_empty()),
                actix_web::body::ResponseBody::Body(actix_web::body::Body::Empty)
                | actix_web::body::ResponseBody::Other(actix_web::body::Body::Empty) => (),
                _ => panic!("expected an empty response body"),
            }
        }
        std::fs::remove_file(snapshot).unwrap();
        std::fs::remove_file(db_path).unwrap();
        std::fs::remove_dir(base).unwrap();
        });
    }

    #[test]
    fn candidate_snapshot_limits_rows_and_rejects_invalid_input() {
        let suffix = format!("{}-{:?}", std::process::id(), std::thread::current().id());
        let base = std::env::temp_dir().join(format!("bliss-library-{suffix}"));
        std::fs::create_dir_all(&base).unwrap();
        let db_path = base.join("bliss.sqlite");
        let snapshot = base.join("members.json");
        let database = db::Db::new(&db_path.to_string_lossy().into_owned());
        database.conn.execute_batch("CREATE TABLE TracksV2 (File TEXT, Ignore INTEGER); INSERT INTO TracksV2 VALUES ('inside.flac', 0), ('outside.flac', 0), ('ignored.flac', 1);").unwrap();
        std::fs::write(&snapshot, "[\"inside.flac\",\"ignored.flac\"]").unwrap();
        let (ids, _) = candidate_ids_from_snapshot(&database, snapshot.to_str().unwrap()).unwrap();
        assert_eq!(ids, [1u64].iter().copied().collect());
        std::fs::write(&snapshot, "[]").unwrap();
        assert!(
            candidate_ids_from_snapshot(&database, snapshot.to_str().unwrap())
                .unwrap()
                .0
                .is_empty()
        );
        std::fs::write(&snapshot, "invalid json").unwrap();
        assert!(candidate_ids_from_snapshot(&database, snapshot.to_str().unwrap()).is_err());
        database.close();
        std::fs::remove_file(snapshot).unwrap();
        std::fs::remove_file(db_path).unwrap();
        std::fs::remove_dir(base).unwrap();
    }

    #[test]
    fn mix_rejects_non_string_candidate_library_snapshot() {
        let payload = serde_json::json!({
            "tracks": ["seed.flac"],
            "genregroups": [],
            "candidate_library_snapshot": 42
        });
        assert!(serde_json::from_value::<MixParams>(payload).is_err());
    }

    #[test]
    fn list_payload_accepts_adaptive_metric_controls() {
        let payload: ListParams = serde_json::from_value(serde_json::json!({
            "track": "seed.flac",
            "genregroups": [],
            "byartist": 1,
            "adaptiveweights": 1,
            "learnedblend": 75
        }))
        .unwrap();

        assert_eq!(payload.adaptiveweights, Some(1));
        assert_eq!(payload.learnedblend, Some(75));
        assert_eq!(payload.byartist, 1);
    }

    #[test]
    fn adaptive_list_scoring_excludes_seed_and_orders_by_learned_distance() {
        let seed = [0.0; tree::DIMENSIONS];
        let near = [1.0; tree::DIMENSIONS];
        let far = [2.0; tree::DIMENSIONS];
        let candidates = vec![(1, seed), (2, far), (3, near)];
        let matrix = Array2::eye(tree::DIMENSIONS);

        let similarities = adaptive_list_similarities(1, &seed, &candidates, &matrix);

        assert_eq!(similarities.len(), 2);
        assert_eq!(similarities[0].id, 3);
        assert_eq!(similarities[1].id, 2);
        assert!(similarities[0].sim < similarities[1].sim);
    }

    #[test]
    fn mix_payload_accepts_repeat_identity_controls() {
        let payload: MixParams = serde_json::from_value(serde_json::json!({
            "tracks": ["queen.flac"],
            "genregroups": [],
            "artist_identity_snapshot": "/cache/identities.sqlite",
            "artist_repeat_mode": "shared_artist"
        }))
        .unwrap();

        assert_eq!(
            payload.artist_identity_snapshot.as_deref(),
            Some("/cache/identities.sqlite")
        );
        assert_eq!(
            payload.artist_repeat_mode,
            Some(bliss_mixer_core::repeat_identity::ArtistRepeatMode::SharedArtist)
        );
    }

    #[test]
    fn shared_artist_filter_blocks_different_credits_with_one_mbid() {
        use bliss_mixer_core::repeat_identity::{ArtistIdentitySet, ArtistRepeatMode};

        let previous = ArtistIdentitySet {
            shared_keys: vec!["artist-mbid:queen".into(), "artist-mbid:bowie".into()],
            primary_key: Some("artist-mbid:queen".into()),
            legacy_credit: "queen & david bowie".into(),
        };
        let candidate = ArtistIdentitySet {
            shared_keys: vec!["artist-mbid:queen".into()],
            primary_key: Some("artist-mbid:queen".into()),
            legacy_credit: "queen".into(),
        };

        assert!(artist_is_filtered(
            &candidate,
            std::slice::from_ref(&previous),
            ArtistRepeatMode::SharedArtist,
        ));
        assert!(artist_is_filtered(
            &candidate,
            std::slice::from_ref(&previous),
            ArtistRepeatMode::PrimaryArtist,
        ));
        assert!(!artist_is_filtered(
            &candidate,
            &[previous],
            ArtistRepeatMode::ExactBlissCredit,
        ));

        let first_selected = ArtistIdentitySet {
            shared_keys: vec!["artist-mbid:queen".into()],
            primary_key: Some("artist-mbid:queen".into()),
            legacy_credit: "queen".into(),
        };
        let later_candidate = ArtistIdentitySet {
            shared_keys: vec!["artist-mbid:queen".into()],
            primary_key: Some("artist-mbid:queen".into()),
            legacy_credit: "queen live".into(),
        };
        let mut selected_batch = Vec::new();
        assert!(!artist_is_filtered(
            &first_selected,
            &selected_batch,
            ArtistRepeatMode::SharedArtist,
        ));
        selected_batch.push(first_selected);
        assert!(artist_is_filtered(
            &later_candidate,
            &selected_batch,
            ArtistRepeatMode::SharedArtist,
        ));
    }

    #[test]
    fn invalid_artist_identity_snapshot_falls_back_to_legacy_filtering() {
        let path = std::env::temp_dir().join(format!(
            "bliss-mixer-invalid-identities-{}.sqlite",
            std::process::id()
        ));
        std::fs::write(&path, b"not a SQLite snapshot").unwrap();
        assert!(load_artist_identity_snapshot(path.to_str()).is_none());
        let _ = std::fs::remove_file(path);
    }
}
