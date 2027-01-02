use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    env,
    net::SocketAddr,
    path::Path,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex,
    },
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use anyhow::{anyhow, Context, Result};
use axum::{
    extract::{DefaultBodyLimit, Query, State},
    http::{header, HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use image::{imageops::FilterType, RgbImage};
use ndarray::Array4;
use ort::{
    session::{builder::GraphOptimizationLevel, Session},
    value::TensorRef,
};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tower_http::cors::{Any, CorsLayer};
use tracing::{error, info, warn};
use tracing_subscriber::EnvFilter;

const VERSION: &str = "1.2.0";
const INPUT_SIZE: u32 = 640;
const MAX_BODY_BYTES: usize = 12 * 1024 * 1024;
const DEFAULT_WATCH_CLASSES: &str = "person,bicycle,car,motorcycle,bus,truck,cat,dog";
const DEFAULT_ESCALATE_CLASSES: &str = "person,motorcycle,car,bicycle,truck";

const COCO_LABELS: [&str; 80] = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
];

fn label_vi(label: &str) -> &str {
    match label {
        "person" => "người",
        "bicycle" => "xe đạp",
        "car" => "ô tô",
        "motorcycle" => "xe máy",
        "bus" => "xe buýt",
        "truck" => "xe tải",
        "cat" => "mèo",
        "dog" => "chó",
        "bird" => "chim",
        "backpack" => "ba lô",
        "handbag" => "túi xách",
        "suitcase" => "vali",
        other => other,
    }
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn parse_env_f32(name: &str, default: f32) -> f32 {
    env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .unwrap_or(default)
}

fn parse_env_usize(name: &str, default: usize) -> usize {
    env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(default)
}

fn parse_env_bool(name: &str, default: bool) -> bool {
    match env::var(name) {
        Ok(v) => matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        ),
        Err(_) => default,
    }
}

fn parse_class_set(raw: &str) -> BTreeSet<String> {
    raw.split([',', ';', ' ', '\n', '\r'])
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect()
}

#[derive(Clone, Debug)]
struct AppConfig {
    model_path: String,
    api_auth_token: Option<String>,
    yolo_conf: f32,
    yolo_iou: f32,
    ort_threads: usize,
    enable_tier2: bool,
    watch_classes: BTreeSet<String>,
    escalate_classes: BTreeSet<String>,
}

impl AppConfig {
    fn from_env() -> Self {
        let model_path = env::var("MODEL_PATH")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "/app/models/yolo11n.onnx".to_string());
        let api_auth_token = env::var("API_AUTH_TOKEN")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let watch_raw = env::var("WATCH_CLASSES")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_WATCH_CLASSES.to_string());
        let escalate_raw = env::var("ESCALATE_CLASSES")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_ESCALATE_CLASSES.to_string());
        Self {
            model_path,
            api_auth_token,
            yolo_conf: parse_env_f32("YOLO_CONF", 0.35).clamp(0.05, 0.95),
            yolo_iou: parse_env_f32("YOLO_IOU", 0.45).clamp(0.10, 0.95),
            ort_threads: parse_env_usize("ORT_THREADS", 2).clamp(1, 8),
            enable_tier2: parse_env_bool("ENABLE_TIER2", true),
            watch_classes: parse_class_set(&watch_raw),
            escalate_classes: parse_class_set(&escalate_raw),
        }
    }
}

#[derive(Default)]
struct Metrics {
    total_requests: AtomicU64,
    tier1_fast_exits: AtomicU64,
    tier1_pet_exits: AtomicU64,
    tier2_success: AtomicU64,
    tier2_fallbacks: AtomicU64,
    detect_requests: AtomicU64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Provider {
    Muse,
    Custom,
    Gemini,
    Groq,
    OpenRouter,
    OpenAI,
}

impl Provider {
    fn from_key(key: &str) -> Self {
        let k = key.trim();
        if k.starts_with("AIza") {
            Self::Gemini
        } else if k.starts_with("gsk_") {
            Self::Groq
        } else if k.starts_with("sk-or-") {
            Self::OpenRouter
        } else {
            Self::OpenAI
        }
    }

    fn from_str_or_key(prov: &str, key: &str) -> Self {
        match prov.trim().to_ascii_lowercase().as_str() {
            "muse" => Self::Muse,
            "custom" => Self::Custom,
            "gemini" => Self::Gemini,
            "groq" => Self::Groq,
            "openrouter" => Self::OpenRouter,
            "openai" => Self::OpenAI,
            _ => Self::from_key(key),
        }
    }

    fn priority(self) -> u8 {
        match self {
            Self::Muse | Self::Custom => 0,
            Self::Gemini => 1,
            Self::Groq => 2,
            Self::OpenRouter => 3,
            Self::OpenAI => 4,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Muse => "muse",
            Self::Custom => "custom",
            Self::Gemini => "gemini",
            Self::Groq => "groq",
            Self::OpenRouter => "openrouter",
            Self::OpenAI => "openai",
        }
    }

    fn base_url(self) -> &'static str {
        match self {
            Self::Muse => "https://api.meta.ai/v1",
            Self::Custom => "https://api.openai.com/openai/v1",
            Self::Gemini => "https://generativelanguage.googleapis.com",
            Self::Groq => "https://api.groq.com/openai/v1",
            Self::OpenRouter => "https://openrouter.ai/api/v1",
            Self::OpenAI => "https://api.openai.com/openai/v1",
        }
    }

    fn models(self) -> &'static [&'static str] {
        match self {
            Self::Muse => &["muse-ember-1.1", "muse-spark"],
            Self::Custom => &["gpt-4o-mini"],
            Self::Gemini => &["gemini-2.5-flash", "gemini-2.0-flash"],
            Self::Groq => &[
                "meta-llama/llama-4-scout-17b-16e-instruct",
                "meta-llama/llama-4-maverick-17b-128e-instruct",
            ],
            Self::OpenRouter => &[
                "google/gemma-4-26b-a4b-it:free",
                "google/gemma-4-31b-it:free",
                "nvidia/nemotron-nano-12b-v2-vl:free",
            ],
            Self::OpenAI => &["gpt-4o-mini"],
        }
    }
}

fn normalize_openai_base(raw: &str) -> String {
    let u = raw.trim().trim_end_matches('/');
    let stripped = u.strip_suffix("/chat/completions").unwrap_or(u);
    stripped.trim_end_matches('/').to_string()
}

fn split_models(raw: &str) -> Vec<String> {
    raw.split([',', ';'])
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

#[derive(Debug, Deserialize, Default, Clone)]
struct HubKeyEntry {
    #[serde(default)]
    key: String,
    #[serde(default)]
    provider: String,
    #[serde(default)]
    base_url: String,
    #[serde(default)]
    model: String,
}

#[derive(Clone, Debug)]
struct ApiKeyEntry {
    id: String,
    key: String,
    provider: Provider,
    base_url: String,
    models: Vec<String>,
}

#[derive(Default, Clone, Debug)]
struct KeyStat {
    ok_count: u64,
    err_count: u64,
    cooldown_until: u64,
    last_error: String,
}

struct KeyPool {
    state: Mutex<KeyPoolState>,
}

struct KeyPoolState {
    env_keys: Vec<ApiKeyEntry>,
    hub_keys: Vec<ApiKeyEntry>,
    rr_idx: usize,
    stats: HashMap<String, KeyStat>,
}

fn merge_keys(env_keys: &[ApiKeyEntry], hub_keys: &[ApiKeyEntry]) -> Vec<ApiKeyEntry> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for k in hub_keys.iter().chain(env_keys.iter()) {
        if seen.insert(k.key.clone()) {
            out.push(k.clone());
        }
    }
    out
}

impl KeyPool {
    fn from_env() -> Self {
        let raw = env::var("AI_KEYS").unwrap_or_default();
        let env_keys = parse_bulk_keys(&raw);
        Self {
            state: Mutex::new(KeyPoolState {
                env_keys,
                hub_keys: Vec::new(),
                rr_idx: 0,
                stats: HashMap::new(),
            }),
        }
    }

    fn set_hub_keys(&self, keys: Vec<String>, entries: Vec<HubKeyEntry>) -> usize {
        let mut seen = BTreeSet::new();
        let mut parsed = Vec::new();
        for (idx, ent) in entries.into_iter().enumerate() {
            let k = ent.key.trim().to_string();
            if k.len() < 16 || k == "homehub-router" || !seen.insert(k.clone()) {
                continue;
            }
            let provider = Provider::from_str_or_key(&ent.provider, &k);
            let tail: String = k.chars().rev().take(6).collect::<String>().chars().rev().collect();
            parsed.push(ApiKeyEntry {
                id: format!("hub-{}-{idx}-{tail}", provider.name()),
                provider,
                key: k,
                base_url: normalize_openai_base(&ent.base_url),
                models: split_models(&ent.model),
            });
        }
        let base_idx = parsed.len();
        for (idx, raw_k) in keys.into_iter().enumerate() {
            let k = raw_k.trim().to_string();
            if k.len() < 16 || k == "homehub-router" || !seen.insert(k.clone()) {
                continue;
            }
            let provider = Provider::from_key(&k);
            // Stable id derived from key suffix so cooldown stats survive re-syncs
            let tail: String = k.chars().rev().take(6).collect::<String>().chars().rev().collect();
            parsed.push(ApiKeyEntry {
                id: format!("hub-{}-{}-{tail}", provider.name(), base_idx + idx),
                provider,
                key: k,
                base_url: String::new(),
                models: Vec::new(),
            });
        }
        let count = parsed.len();
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.hub_keys = parsed;
        count
    }

    fn len(&self) -> usize {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        merge_keys(&st.env_keys, &st.hub_keys).len()
    }

    fn candidates(&self) -> Vec<ApiKeyEntry> {
        let now = now_unix();
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let all = merge_keys(&st.env_keys, &st.hub_keys);
        if all.is_empty() {
            return Vec::new();
        }
        let n = all.len();
        let start = st.rr_idx % n;
        st.rr_idx = (st.rr_idx + 1) % n;

        let mut ready = Vec::new();
        let mut cooling = Vec::new();
        for offset in 0..n {
            let entry = &all[(start + offset) % n];
            let cooldown_until = st
                .stats
                .get(&entry.id)
                .map(|s| s.cooldown_until)
                .unwrap_or(0);
            if cooldown_until > now {
                cooling.push((cooldown_until, entry.provider.priority(), entry.clone()));
            } else {
                ready.push((entry.provider.priority(), offset, entry.clone()));
            }
        }

        if !ready.is_empty() {
            ready.sort_by_key(|(prio, offset, _)| (*prio, *offset));
            ready.into_iter().map(|(_, _, k)| k).collect()
        } else {
            cooling.sort_by_key(|(until, prio, _)| (*until, *prio));
            cooling.into_iter().take(2).map(|(_, _, k)| k).collect()
        }
    }

    fn record_ok(&self, id: &str) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let entry = st.stats.entry(id.to_string()).or_default();
        entry.ok_count += 1;
        entry.cooldown_until = 0;
        entry.last_error.clear();
    }

    fn record_err(&self, id: &str, code: u16, err: &str) {
        let now = now_unix();
        let low = err.to_ascii_lowercase();
        let cooldown_secs = if code == 401 || code == 403 {
            3600
        } else if code == 429 {
            if low.contains("per-day")
                || low.contains("daily")
                || low.contains("quota")
                || low.contains("resource_exhausted")
                || low.contains("free_daily_limit")
            {
                1800
            } else {
                90
            }
        } else {
            60
        };

        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let entry = st.stats.entry(id.to_string()).or_default();
        entry.err_count += 1;
        entry.cooldown_until = now + cooldown_secs;
        entry.last_error = truncate_chars(err, 220);
    }
}

fn parse_bulk_keys(raw: &str) -> Vec<ApiKeyEntry> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }

    let mut seen = BTreeSet::new();
    let mut out = Vec::new();

    if trimmed.starts_with('[') {
        if let Ok(Value::Array(arr)) = serde_json::from_str::<Value>(trimmed) {
            for (idx, v) in arr.iter().enumerate() {
                if let Some(s) = v.as_str() {
                    let key = s.trim().to_string();
                    if key.len() >= 16 && key != "homehub-router" && seen.insert(key.clone()) {
                        let provider = Provider::from_key(&key);
                        out.push(ApiKeyEntry {
                            id: format!("{}-{idx}", provider.name()),
                            provider,
                            key,
                            base_url: String::new(),
                            models: Vec::new(),
                        });
                    }
                } else if let Some(obj) = v.as_object() {
                    let key = obj.get("key").and_then(|x| x.as_str()).unwrap_or("").trim().to_string();
                    if key.len() >= 16 && key != "homehub-router" && seen.insert(key.clone()) {
                        let prov_s = obj.get("provider").and_then(|x| x.as_str()).unwrap_or("");
                        let base_url = normalize_openai_base(obj.get("base_url").and_then(|x| x.as_str()).unwrap_or(""));
                        let models = split_models(obj.get("model").and_then(|x| x.as_str()).unwrap_or(""));
                        let provider = Provider::from_str_or_key(prov_s, &key);
                        out.push(ApiKeyEntry {
                            id: format!("{}-{idx}", provider.name()),
                            provider,
                            key,
                            base_url,
                            models,
                        });
                    }
                }
            }
            if !out.is_empty() {
                return out;
            }
        }
    }

    for (idx, tok) in trimmed
        .split(|c: char| c.is_whitespace() || matches!(c, ',' | ';' | '[' | ']' | '"' | '\''))
        .enumerate()
    {
        let key = tok.trim().to_string();
        if key.len() < 16 || key == "homehub-router" || !seen.insert(key.clone()) {
            continue;
        }
        let provider = Provider::from_key(&key);
        out.push(ApiKeyEntry {
            id: format!("{}-{idx}", provider.name()),
            provider,
            key,
            base_url: String::new(),
            models: Vec::new(),
        });
    }
    out
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    s.chars().take(max_chars).collect()
}

#[derive(Clone, Debug, Serialize)]
struct Detection {
    label: String,
    label_vi: String,
    confidence: f32,
    quadrant: u8,
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
}

#[derive(Clone, Debug, Default)]
struct HubLinkState {
    hub_url: String,
    hub_version: String,
    last_seen_unix: u64,
    synced_keys_count: usize,
    hub_health_ok: Option<bool>,
    hub_latency_ms: Option<u64>,
    hub_last_check_err: String,
}

impl HubLinkState {
    fn from_env() -> Self {
        let hub_url = env::var("HUB_URL")
            .unwrap_or_default()
            .trim()
            .trim_end_matches('/')
            .to_string();
        Self {
            hub_url,
            ..Self::default()
        }
    }

    fn to_json(&self) -> Value {
        let now = now_unix();
        let last_seen_sec_ago = if self.last_seen_unix > 0 {
            Some(now.saturating_sub(self.last_seen_unix))
        } else {
            None
        };
        let connected_recently = last_seen_sec_ago.is_some_and(|s| s <= 300);
        json!({
            "connected_recently": connected_recently,
            "last_seen_sec_ago": last_seen_sec_ago,
            "synced_keys_count": self.synced_keys_count,
            "hub_url": self.hub_url,
            "hub_version": self.hub_version,
            "hub_health_ok": self.hub_health_ok,
            "hub_latency_ms": self.hub_latency_ms,
            "hub_last_check_err": self.hub_last_check_err,
        })
    }
}

#[derive(Clone)]
struct AppState {
    config: AppConfig,
    _env: Arc<ort::environment::Environment>,
    session: Arc<Mutex<Session>>,
    key_pool: Arc<KeyPool>,
    hub_link: Arc<Mutex<HubLinkState>>,
    http: Client,
    metrics: Arc<Metrics>,
}

#[derive(Debug, Deserialize, Default)]
struct HealthQuery {
    #[serde(default)]
    probe_hub: String,
}

#[derive(Debug, Deserialize, Default)]
struct SyncKeysRequest {
    #[serde(default)]
    keys: Vec<String>,
    #[serde(default)]
    key_entries: Vec<HubKeyEntry>,
    #[serde(default)]
    hub_url: String,
    #[serde(default)]
    hub_version: String,
    #[serde(default)]
    probe_hub: bool,
}

fn is_public_http_url(url: &str) -> bool {
    let Ok(parsed) = reqwest::Url::parse(url) else {
        return false;
    };
    if parsed.scheme() != "http" && parsed.scheme() != "https" {
        return false;
    }
    let Some(host) = parsed.host_str() else {
        return false;
    };
    let low = host.to_ascii_lowercase();
    if low == "localhost"
        || low.starts_with("127.")
        || low.starts_with("192.168.")
        || low.starts_with("10.")
        || low.starts_with("172.16.")
    {
        return false;
    }
    true
}

async fn probe_hub_health(state: &AppState) {
    let hub_url = state
        .hub_link
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .hub_url
        .clone();
    if hub_url.is_empty() || !is_public_http_url(&hub_url) {
        return;
    }
    let url = format!("{}/api/health", hub_url.trim_end_matches('/'));
    let t0 = Instant::now();
    match state
        .http
        .get(&url)
        .timeout(std::time::Duration::from_secs(8))
        .send()
        .await
    {
        Ok(r) => {
            let ms = t0.elapsed().as_millis() as u64;
            let status_code = r.status().as_u16();
            let ok = r.status().is_success();
            let ver = if ok {
                r.json::<Value>()
                    .await
                    .ok()
                    .and_then(|v| v.get("version").and_then(|x| x.as_str()).map(str::to_string))
                    .unwrap_or_default()
            } else {
                String::new()
            };
            let mut hl = state.hub_link.lock().unwrap_or_else(|e| e.into_inner());
            hl.hub_health_ok = Some(ok);
            hl.hub_latency_ms = Some(ms);
            if !ver.is_empty() {
                hl.hub_version = ver;
            }
            hl.hub_last_check_err = if ok {
                String::new()
            } else {
                format!("HTTP {status_code}")
            };
        }
        Err(e) => {
            let mut hl = state.hub_link.lock().unwrap_or_else(|e| e.into_inner());
            hl.hub_health_ok = Some(false);
            hl.hub_latency_ms = None;
            hl.hub_last_check_err = truncate_chars(&e.to_string(), 160);
        }
    }
}

#[derive(Debug, Serialize)]
struct CamAiDecision {
    abnormal: bool,
    severity: &'static str,
    behavior_type: &'static str,
    confidence: u32,
    summary_vi: String,
    reason_vi: String,
}

#[derive(Debug, Deserialize)]
struct DetectRequest {
    image_base64: String,
}

struct LetterboxMeta {
    scale: f32,
    pad_x: f32,
    pad_y: f32,
    orig_w: u32,
    orig_h: u32,
}

fn preprocess_letterbox(img_bytes: &[u8]) -> Result<(Array4<f32>, LetterboxMeta)> {
    let dynamic = image::load_from_memory(img_bytes).context("Không giải mã được ảnh đầu vào")?;
    let rgb: RgbImage = dynamic.to_rgb8();
    let orig_w = rgb.width();
    let orig_h = rgb.height();
    if orig_w == 0 || orig_h == 0 {
        return Err(anyhow!("Kích thước ảnh không hợp lệ"));
    }

    let size_f = INPUT_SIZE as f32;
    let scale = (size_f / orig_w as f32).min(size_f / orig_h as f32);
    let new_w = ((orig_w as f32 * scale).round() as u32).clamp(1, INPUT_SIZE);
    let new_h = ((orig_h as f32 * scale).round() as u32).clamp(1, INPUT_SIZE);
    let pad_x = ((INPUT_SIZE - new_w) / 2) as f32;
    let pad_y = ((INPUT_SIZE - new_h) / 2) as f32;

    let resized = image::imageops::resize(&rgb, new_w, new_h, FilterType::Triangle);

    let pad_val = 114.0_f32 / 255.0_f32;
    let mut tensor = Array4::<f32>::from_elem((1, 3, INPUT_SIZE as usize, INPUT_SIZE as usize), pad_val);
    let ox = pad_x as usize;
    let oy = pad_y as usize;

    for (x, y, px) in resized.enumerate_pixels() {
        let tx = ox + x as usize;
        let ty = oy + y as usize;
        if tx < INPUT_SIZE as usize && ty < INPUT_SIZE as usize {
            tensor[[0, 0, ty, tx]] = px[0] as f32 / 255.0;
            tensor[[0, 1, ty, tx]] = px[1] as f32 / 255.0;
            tensor[[0, 2, ty, tx]] = px[2] as f32 / 255.0;
        }
    }

    Ok((
        tensor,
        LetterboxMeta {
            scale,
            pad_x,
            pad_y,
            orig_w,
            orig_h,
        },
    ))
}

fn box_iou(a: &Detection, b: &Detection) -> f32 {
    let ix1 = a.x1.max(b.x1);
    let iy1 = a.y1.max(b.y1);
    let ix2 = a.x2.min(b.x2);
    let iy2 = a.y2.min(b.y2);
    let iw = (ix2 - ix1).max(0.0);
    let ih = (iy2 - iy1).max(0.0);
    let inter = iw * ih;
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a.x2 - a.x1).max(0.0) * (a.y2 - a.y1).max(0.0);
    let area_b = (b.x2 - b.x1).max(0.0) * (b.y2 - b.y1).max(0.0);
    let union = area_a + area_b - inter;
    if union <= 0.0 {
        0.0
    } else {
        inter / union
    }
}

fn nms_class_aware(mut boxes: Vec<Detection>, iou_thresh: f32) -> Vec<Detection> {
    boxes.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
    let mut kept: Vec<Detection> = Vec::new();
    for cand in boxes {
        let suppressed = kept
            .iter()
            .any(|k| k.label == cand.label && box_iou(k, &cand) > iou_thresh);
        if !suppressed {
            kept.push(cand);
        }
    }
    kept
}

fn quadrant_for_center(cx: f32, cy: f32, w: u32, h: u32) -> u8 {
    let right = cx >= (w as f32) * 0.5;
    let bottom = cy >= (h as f32) * 0.5;
    match (bottom, right) {
        (false, false) => 1,
        (false, true) => 2,
        (true, false) => 3,
        (true, true) => 4,
    }
}

fn run_yolo_sync(
    session: &Arc<Mutex<Session>>,
    img_bytes: &[u8],
    cfg: &AppConfig,
) -> Result<(Vec<Detection>, u32, u32, u128)> {
    let started = Instant::now();
    let (input, meta) = preprocess_letterbox(img_bytes)?;

    let mut raw_boxes = Vec::new();
    let ow = meta.orig_w as f32;
    let oh = meta.orig_h as f32;

    {
        let mut guard = session
            .lock()
            .map_err(|_| anyhow!("ONNX session mutex bị lỗi (poisoned)"))?;
        let outputs = guard
            .run(ort::inputs![TensorRef::from_array_view(&input)?])
            .map_err(|e| anyhow!("Lỗi suy luận ONNX Runtime: {e}"))?;
        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow!("Không đọc được tensor output YOLO: {e}"))?;

        let dims: Vec<usize> = shape.iter().map(|&d| d.max(0) as usize).collect();
        let (d1, d2) = match dims.as_slice() {
            [1, a, b] | [a, b] => (*a, *b),
            other => {
                return Err(anyhow!(
                    "Shape output YOLO không được hỗ trợ: {other:?} (cần [1,84,8400] hoặc [1,8400,84])"
                ))
            }
        };

        if d1 == 0 || d2 == 0 || data.len() < d1 * d2 {
            return Err(anyhow!("Dữ liệu output YOLO bị thiếu hoặc rỗng: {dims:?}"));
        }

        // Channel-first: [84, 8400] -> rows = features (4 + num_classes), cols = anchors
        // Anchor-first:  [8400, 84] -> rows = anchors, cols = features (4 + num_classes)
        let channel_first = d1 <= d2 && d1 >= 5 && d1 <= 200;
        let (num_features, num_anchors) = if channel_first { (d1, d2) } else { (d2, d1) };
        if num_features < 5 {
            return Err(anyhow!("Số chiều đặc trưng YOLO quá nhỏ: {num_features}"));
        }
        let num_classes = (num_features - 4).min(COCO_LABELS.len());

        let get_val = |feat: usize, anchor: usize| -> f32 {
            if channel_first {
                data[feat * num_anchors + anchor]
            } else {
                data[anchor * num_features + feat]
            }
        };

        for anchor in 0..num_anchors {
            let mut best_class = 0usize;
            let mut best_score = 0.0_f32;
            for c in 0..num_classes {
                let score = get_val(4 + c, anchor);
                if score > best_score {
                    best_score = score;
                    best_class = c;
                }
            }
            if best_score < cfg.yolo_conf {
                continue;
            }
            let label = COCO_LABELS[best_class];
            if !cfg.watch_classes.contains(label) {
                continue;
            }

            let cx_lb = get_val(0, anchor);
            let cy_lb = get_val(1, anchor);
            let w_lb = get_val(2, anchor);
            let h_lb = get_val(3, anchor);

            // Undo letterbox to original image pixels
            let cx = ((cx_lb - meta.pad_x) / meta.scale).clamp(0.0, ow);
            let cy = ((cy_lb - meta.pad_y) / meta.scale).clamp(0.0, oh);
            let bw = (w_lb / meta.scale).max(0.0);
            let bh = (h_lb / meta.scale).max(0.0);

            let x1 = (cx - bw * 0.5).clamp(0.0, ow);
            let y1 = (cy - bh * 0.5).clamp(0.0, oh);
            let x2 = (cx + bw * 0.5).clamp(0.0, ow);
            let y2 = (cy + bh * 0.5).clamp(0.0, oh);
            if x2 <= x1 || y2 <= y1 {
                continue;
            }

            let quadrant = quadrant_for_center(cx, cy, meta.orig_w, meta.orig_h);
            raw_boxes.push(Detection {
                label: label.to_string(),
                label_vi: label_vi(label).to_string(),
                confidence: (best_score * 1000.0).round() / 1000.0,
                quadrant,
                x1: (x1 / ow * 1000.0).round() / 1000.0,
                y1: (y1 / oh * 1000.0).round() / 1000.0,
                x2: (x2 / ow * 1000.0).round() / 1000.0,
                y2: (y2 / oh * 1000.0).round() / 1000.0,
            });
        }
    }

    let kept = nms_class_aware(raw_boxes, cfg.yolo_iou);
    let elapsed_ms = started.elapsed().as_millis();
    Ok((kept, meta.orig_w, meta.orig_h, elapsed_ms))
}

fn summarize_detections_vi(dets: &[Detection]) -> String {
    if dets.is_empty() {
        return "Không phát hiện người hoặc phương tiện.".to_string();
    }
    let mut grouped: BTreeMap<&str, (usize, BTreeSet<u8>, f32)> = BTreeMap::new();
    for d in dets {
        let entry = grouped
            .entry(d.label_vi.as_str())
            .or_insert((0, BTreeSet::new(), 0.0));
        entry.0 += 1;
        entry.1.insert(d.quadrant);
        if d.confidence > entry.2 {
            entry.2 = d.confidence;
        }
    }
    let parts: Vec<String> = grouped
        .into_iter()
        .map(|(name, (count, quads, max_conf))| {
            let q_list: Vec<String> = quads.into_iter().map(|q| format!("#{q}")).collect();
            format!(
                "{count} {name} (khung {}, {:.0}%)",
                q_list.join(","),
                max_conf * 100.0
            )
        })
        .collect();
    parts.join("; ")
}

fn synthesize_yolo_decision(dets: &[Detection], fallback_reason: &str) -> CamAiDecision {
    let person_dets: Vec<&Detection> = dets.iter().filter(|d| d.label == "person").collect();
    let max_conf_pct = dets
        .iter()
        .map(|d| (d.confidence * 100.0).round() as u32)
        .max()
        .unwrap_or(0)
        .clamp(0, 100);
    let summary_detail = summarize_detections_vi(dets);

    if !person_dets.is_empty() {
        let person_quads: BTreeSet<u8> = person_dets.iter().map(|d| d.quadrant).collect();
        let person_conf = person_dets
            .iter()
            .map(|d| (d.confidence * 100.0).round() as u32)
            .max()
            .unwrap_or(max_conf_pct);
        if person_quads.len() >= 2 {
            return CamAiDecision {
                abnormal: true,
                severity: "warning",
                behavior_type: "loitering",
                confidence: person_conf,
                summary_vi: format!("YOLO11n phát hiện {summary_detail}."),
                reason_vi: format!(
                    "Người xuất hiện qua nhiều khung hình ({} khung). {fallback_reason}",
                    person_quads.len()
                ),
            };
        }
        return CamAiDecision {
            abnormal: true,
            severity: "warning",
            behavior_type: "normal",
            confidence: person_conf,
            summary_vi: format!("YOLO11n phát hiện {summary_detail}."),
            reason_vi: format!("Phát hiện người trong 1 khung hình. {fallback_reason}"),
        };
    }

    CamAiDecision {
        abnormal: false,
        severity: "normal",
        behavior_type: "normal",
        confidence: max_conf_pct,
        summary_vi: format!("YOLO11n ghi nhận {summary_detail}."),
        reason_vi: format!("Không phát hiện người. {fallback_reason}"),
    }
}

fn wrap_openai_response(model: &str, content: &str, meta: Value) -> Value {
    let id = format!("flycam-{}", now_unix());
    json!({
        "id": id,
        "object": "chat.completion",
        "created": now_unix(),
        "model": model,
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": content
            },
            "finish_reason": "stop"
        }],
        "cam_ai_meta": meta
    })
}

fn extract_image_from_payload(payload: &Value) -> Option<(String, Vec<u8>)> {
    let messages = payload.get("messages")?.as_array()?;
    for msg in messages {
        let Some(parts) = msg.get("content").and_then(|c| c.as_array()) else {
            continue;
        };
        for p in parts {
            if p.get("type").and_then(|t| t.as_str()) != Some("image_url") {
                continue;
            }
            let Some(url) = p
                .get("image_url")
                .and_then(|u| u.get("url"))
                .and_then(|s| s.as_str())
            else {
                continue;
            };
            if let Some((mime, bytes)) = decode_data_or_raw_base64(url) {
                return Some((mime, bytes));
            }
        }
    }
    None
}

fn decode_data_or_raw_base64(input: &str) -> Option<(String, Vec<u8>)> {
    let s = input.trim();
    if let Some(rest) = s.strip_prefix("data:") {
        let (header_part, b64_part) = rest.split_once(',')?;
        let mime = header_part
            .split(';')
            .next()
            .filter(|m| !m.is_empty())
            .unwrap_or("image/jpeg")
            .to_string();
        let clean: String = b64_part.chars().filter(|c| !c.is_whitespace()).collect();
        let bytes = BASE64.decode(clean).ok()?;
        Some((mime, bytes))
    } else {
        let clean: String = s.chars().filter(|c| !c.is_whitespace()).collect();
        let bytes = BASE64.decode(clean).ok()?;
        Some(("image/jpeg".to_string(), bytes))
    }
}

fn enrich_messages_with_hint(messages: &Value, hint: &str) -> Value {
    let mut cloned = messages.clone();
    if let Some(arr) = cloned.as_array_mut() {
        for msg in arr.iter_mut().rev() {
            if msg.get("role").and_then(|r| r.as_str()) != Some("user") {
                continue;
            }
            match msg.get_mut("content") {
                Some(Value::String(text)) => {
                    text.push_str(&format!("\n\n[Gợi ý từ YOLO11n Tầng 1]: {hint}"));
                    return cloned;
                }
                Some(Value::Array(parts)) => {
                    parts.push(json!({
                        "type": "text",
                        "text": format!("[Gợi ý từ YOLO11n Tầng 1]: {hint}")
                    }));
                    return cloned;
                }
                _ => {}
            }
        }
        arr.push(json!({
            "role": "user",
            "content": format!("[Gợi ý từ YOLO11n Tầng 1]: {hint}")
        }));
    }
    cloned
}

fn openai_messages_to_gemini(messages: &Value) -> Vec<Value> {
    let mut contents = Vec::new();
    let Some(arr) = messages.as_array() else {
        return contents;
    };
    for msg in arr {
        let role = if msg.get("role").and_then(|r| r.as_str()) == Some("assistant") {
            "model"
        } else {
            "user"
        };
        let mut parts = Vec::new();
        match msg.get("content") {
            Some(Value::String(s)) if !s.is_empty() => {
                parts.push(json!({ "text": s }));
            }
            Some(Value::Array(items)) => {
                for p in items {
                    match p.get("type").and_then(|t| t.as_str()) {
                        Some("text") => {
                            if let Some(t) = p.get("text").and_then(|v| v.as_str()) {
                                if !t.is_empty() {
                                    parts.push(json!({ "text": t }));
                                }
                            }
                        }
                        Some("image_url") => {
                            if let Some(url) = p
                                .get("image_url")
                                .and_then(|u| u.get("url"))
                                .and_then(|s| s.as_str())
                            {
                                if let Some(rest) = url.strip_prefix("data:") {
                                    if let Some((hdr, data)) = rest.split_once(',') {
                                        let mime = hdr
                                            .split(';')
                                            .next()
                                            .filter(|m| !m.is_empty())
                                            .unwrap_or("image/jpeg");
                                        parts.push(json!({
                                            "inline_data": {
                                                "mime_type": mime,
                                                "data": data
                                            }
                                        }));
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
        if !parts.is_empty() {
            contents.push(json!({
                "role": role,
                "parts": parts
            }));
        }
    }
    contents
}

fn sanitize_json_response(text: &str) -> Option<String> {
    let trimmed = text.trim();
    if serde_json::from_str::<Value>(trimmed)
        .ok()
        .is_some_and(|v| v.is_object())
    {
        return Some(trimmed.to_string());
    }
    let start = trimmed.find('{')?;
    let end = trimmed.rfind('}')?;
    if end <= start {
        return None;
    }
    let slice = &trimmed[start..=end];
    serde_json::from_str::<Value>(slice)
        .ok()
        .filter(|v| v.is_object())
        .map(|_| slice.to_string())
}

async fn call_gemini(
    http: &Client,
    api_key: &str,
    messages: &Value,
    temperature: f64,
    max_tokens: u64,
) -> std::result::Result<(String, String), (u16, String)> {
    let body = json!({
        "contents": openai_messages_to_gemini(messages),
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_tokens
        }
    });
    let mut last_code = 500u16;
    let mut last_err = String::new();

    for model in Provider::Gemini.models() {
        let url = format!(
            "{}/v1beta/models/{model}:generateContent",
            Provider::Gemini.base_url()
        );
        let resp = http
            .post(&url)
            .header("x-goog-api-key", api_key)
            .json(&body)
            .send()
            .await;
        match resp {
            Ok(r) => {
                let status = r.status().as_u16();
                last_code = status;
                let text = r.text().await.unwrap_or_default();
                if status >= 400 {
                    last_err = format!("[gemini/{model}] HTTP {status}: {}", truncate_chars(&text, 200));
                    if status == 401 || status == 403 {
                        return Err((status, last_err));
                    }
                    let low = text.to_ascii_lowercase();
                    if status == 429
                        && (low.contains("quota")
                            || low.contains("resource_exhausted")
                            || low.contains("daily"))
                    {
                        return Err((429, last_err));
                    }
                    continue;
                }
                if let Ok(val) = serde_json::from_str::<Value>(&text) {
                    let content = val
                        .pointer("/candidates/0/content/parts")
                        .and_then(|p| p.as_array())
                        .map(|parts| {
                            parts
                                .iter()
                                .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
                                .collect::<Vec<_>>()
                                .join("")
                        })
                        .unwrap_or_default();
                    let trimmed = content.trim();
                    if !trimmed.is_empty() {
                        return Ok((format!("gemini/{model}"), trimmed.to_string()));
                    }
                }
                last_err = format!("[gemini/{model}] Phản hồi rỗng");
            }
            Err(e) => {
                last_code = 502;
                last_err = format!("[gemini/{model}] {e}");
            }
        }
    }
    Err((last_code, last_err))
}

async fn call_openai_compat(
    http: &Client,
    entry: &ApiKeyEntry,
    messages: &Value,
    temperature: f64,
    max_tokens: u64,
) -> std::result::Result<(String, String), (u16, String)> {
    let provider = entry.provider;
    let base = if !entry.base_url.is_empty() {
        normalize_openai_base(&entry.base_url)
    } else {
        provider.base_url().to_string()
    };
    let url = format!("{base}/chat/completions");
    let models: Vec<String> = if !entry.models.is_empty() {
        entry.models.clone()
    } else {
        provider.models().iter().map(|s| s.to_string()).collect()
    };
    let mut last_code = 500u16;
    let mut last_err = String::new();

    for model in models {
        let body = json!({
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens
        });
        let mut req = http
            .post(&url)
            .bearer_auth(&entry.key)
            .header("User-Agent", "fly-cam-ai/1.2")
            .json(&body);
        if provider == Provider::OpenRouter {
            req = req.header("X-Title", "CamAI");
        }
        match req.send().await {
            Ok(r) => {
                let status = r.status().as_u16();
                last_code = status;
                let text = r.text().await.unwrap_or_default();
                if status >= 400 {
                    last_err = format!(
                        "[{}/{model}] HTTP {status}: {}",
                        provider.name(),
                        truncate_chars(&text, 200)
                    );
                    if status == 401 || status == 403 {
                        return Err((status, last_err));
                    }
                    let low = text.to_ascii_lowercase();
                    if status == 429
                        && (low.contains("per-day")
                            || low.contains("daily")
                            || low.contains("free_daily_limit"))
                    {
                        return Err((429, last_err));
                    }
                    continue;
                }
                if let Ok(val) = serde_json::from_str::<Value>(&text) {
                    let content = val
                        .pointer("/choices/0/message/content")
                        .and_then(|c| c.as_str())
                        .unwrap_or("")
                        .trim();
                    if !content.is_empty() {
                        return Ok((
                            format!("{}/{model}", provider.name()),
                            content.to_string(),
                        ));
                    }
                }
                last_err = format!("[{}/{model}] Phản hồi rỗng", provider.name());
            }
            Err(e) => {
                last_code = 502;
                last_err = format!("[{}/{model}] {e}", provider.name());
            }
        }
    }
    Err((last_code, last_err))
}

async fn call_tier2_vlm(
    state: &AppState,
    messages: &Value,
    temperature: f64,
    max_tokens: u64,
    allow_raw_text: bool,
) -> std::result::Result<(String, String), String> {
    let candidates = state.key_pool.candidates();
    if candidates.is_empty() {
        return Err("Chưa cấu hình AI_KEYS trên Fly.io".to_string());
    }
    let mut last_err = String::new();
    for entry in candidates {
        let res = match entry.provider {
            Provider::Gemini => {
                call_gemini(&state.http, &entry.key, messages, temperature, max_tokens).await
            }
            _ => {
                call_openai_compat(
                    &state.http,
                    &entry,
                    messages,
                    temperature,
                    max_tokens,
                )
                .await
            }
        };
        match res {
            Ok((model, content)) => {
                state.key_pool.record_ok(&entry.id);
                if allow_raw_text {
                    return Ok((model, content));
                }
                if let Some(clean_json) = sanitize_json_response(&content) {
                    return Ok((model, clean_json));
                }
                warn!(model = %model, "VLM không trả JSON hợp lệ, thử key kế tiếp");
                last_err = format!("[{model}] Output không phải JSON hợp lệ");
            }
            Err((code, err)) => {
                warn!(key_id = %entry.id, code, error = %err, "Lỗi gọi VLM Tầng 2");
                state.key_pool.record_err(&entry.id, code, &err);
                last_err = err;
            }
        }
    }
    Err(last_err)
}

fn check_auth(headers: &HeaderMap, expected: &Option<String>) -> std::result::Result<(), Response> {
    let Some(token) = expected.as_deref() else {
        return Ok(());
    };
    let supplied = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.strip_prefix("Bearer ").or_else(|| s.strip_prefix("bearer ")))
        .map(str::trim);

    if supplied == Some(token) {
        Ok(())
    } else {
        Err((
            StatusCode::UNAUTHORIZED,
            Json(json!({ "error": { "message": "Unauthorized: invalid or missing Bearer token" } })),
        )
            .into_response())
    }
}

async fn health_handler(
    State(state): State<AppState>,
    Query(q): Query<HealthQuery>,
) -> impl IntoResponse {
    if q.probe_hub == "1" || q.probe_hub.eq_ignore_ascii_case("true") {
        probe_hub_health(&state).await;
    }
    let watch: Vec<&String> = state.config.watch_classes.iter().collect();
    let escalate: Vec<&String> = state.config.escalate_classes.iter().collect();
    let hub_link = state
        .hub_link
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .to_json();
    Json(json!({
        "ok": true,
        "service": "fly-cam-ai",
        "version": VERSION,
        "model": "yolo11n",
        "tier1_ready": true,
        "tier2_enabled": state.config.enable_tier2,
        "tier2_keys_count": state.key_pool.len(),
        "auth_enabled": state.config.api_auth_token.is_some(),
        "hub_link": hub_link,
        "config": {
            "yolo_conf": state.config.yolo_conf,
            "yolo_iou": state.config.yolo_iou,
            "ort_threads": state.config.ort_threads,
            "watch_classes": watch,
            "escalate_classes": escalate,
        },
        "stats": {
            "total_requests": state.metrics.total_requests.load(Ordering::Relaxed),
            "tier1_fast_exits": state.metrics.tier1_fast_exits.load(Ordering::Relaxed),
            "tier1_pet_exits": state.metrics.tier1_pet_exits.load(Ordering::Relaxed),
            "tier2_success": state.metrics.tier2_success.load(Ordering::Relaxed),
            "tier2_fallbacks": state.metrics.tier2_fallbacks.load(Ordering::Relaxed),
            "detect_requests": state.metrics.detect_requests.load(Ordering::Relaxed),
        }
    }))
}

async fn sync_keys_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<SyncKeysRequest>,
) -> Response {
    if let Err(resp) = check_auth(&headers, &state.config.api_auth_token) {
        return resp;
    }
    let synced_count = state.key_pool.set_hub_keys(req.keys, req.key_entries);
    {
        let mut hl = state.hub_link.lock().unwrap_or_else(|e| e.into_inner());
        hl.last_seen_unix = now_unix();
        hl.synced_keys_count = synced_count;
        let hu = req.hub_url.trim().trim_end_matches('/');
        if !hu.is_empty() {
            hl.hub_url = hu.to_string();
        }
        let hv = req.hub_version.trim();
        if !hv.is_empty() {
            hl.hub_version = hv.to_string();
        }
    }
    if req.probe_hub {
        probe_hub_health(&state).await;
    }
    let hub_link = state
        .hub_link
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .to_json();
    (
        StatusCode::OK,
        Json(json!({
            "ok": true,
            "synced_keys_count": synced_count,
            "total_tier2_keys": state.key_pool.len(),
            "fly_version": VERSION,
            "model": "yolo11n",
            "tier1_ready": true,
            "hub_link": hub_link,
        })),
    )
        .into_response()
}

async fn detect_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<DetectRequest>,
) -> Response {
    if let Err(resp) = check_auth(&headers, &state.config.api_auth_token) {
        return resp;
    }
    state.metrics.detect_requests.fetch_add(1, Ordering::Relaxed);

    let Some((_mime, bytes)) = decode_data_or_raw_base64(&req.image_base64) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": "image_base64 không hợp lệ" })),
        )
            .into_response();
    };

    let session = Arc::clone(&state.session);
    let cfg = state.config.clone();
    let res = tokio::task::spawn_blocking(move || run_yolo_sync(&session, &bytes, &cfg)).await;

    match res {
        Ok(Ok((dets, w, h, ms))) => {
            let summary_vi = summarize_detections_vi(&dets);
            (
                StatusCode::OK,
                Json(json!({
                    "ok": true,
                    "inference_ms": ms,
                    "image_width": w,
                    "image_height": h,
                    "detections": dets,
                    "summary_vi": summary_vi
                })),
            )
                .into_response()
        }
        Ok(Err(e)) => (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(json!({ "ok": false, "error": e.to_string() })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "ok": false, "error": format!("Task lỗi: {e}") })),
        )
            .into_response(),
    }
}

async fn chat_completions_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(mut payload): Json<Value>,
) -> Response {
    if let Err(resp) = check_auth(&headers, &state.config.api_auth_token) {
        return resp;
    }
    let req_started = Instant::now();
    state.metrics.total_requests.fetch_add(1, Ordering::Relaxed);

    // Extract & strip Home Hub metadata/synced keys so they are never forwarded to upstream LLMs
    let (hub_keys_opt, hub_entries_opt, hub_url_opt, hub_ver_opt) = if let Some(obj) = payload.as_object_mut() {
        let hk = obj.remove("hub_ai_keys").and_then(|v| {
            v.as_array().map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_str().map(str::to_string))
                    .collect::<Vec<_>>()
            })
        });
        let he = obj.remove("hub_ai_key_entries").and_then(|v| {
            serde_json::from_value::<Vec<HubKeyEntry>>(v).ok()
        });
        let hu = obj
            .remove("hub_url")
            .and_then(|v| v.as_str().map(|s| s.trim().trim_end_matches('/').to_string()));
        let hv = obj
            .remove("hub_version")
            .and_then(|v| v.as_str().map(|s| s.trim().to_string()));
        (hk, he, hu, hv)
    } else {
        (None, None, None, None)
    };
    {
        let synced = if hub_keys_opt.is_some() || hub_entries_opt.is_some() {
            Some(state.key_pool.set_hub_keys(
                hub_keys_opt.unwrap_or_default(),
                hub_entries_opt.unwrap_or_default(),
            ))
        } else {
            None
        };
        let mut hl = state.hub_link.lock().unwrap_or_else(|e| e.into_inner());
        hl.last_seen_unix = now_unix();
        if let Some(cnt) = synced {
            hl.synced_keys_count = cnt;
        }
        if let Some(u) = hub_url_opt.filter(|s| !s.is_empty()) {
            hl.hub_url = u;
        }
        if let Some(v) = hub_ver_opt.filter(|s| !s.is_empty()) {
            hl.hub_version = v;
        }
    }

    let temperature = payload
        .get("temperature")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.1);
    let max_tokens = payload
        .get("max_tokens")
        .and_then(|v| v.as_u64())
        .unwrap_or(900);
    let messages = payload.get("messages").cloned().unwrap_or_else(|| json!([]));

    let Some((_mime, img_bytes)) = extract_image_from_payload(&payload) else {
        // Text-only health/ping request
        if state.config.enable_tier2 && state.key_pool.len() > 0 {
            match call_tier2_vlm(&state, &messages, temperature, max_tokens, true).await {
                Ok((model, content)) => {
                    let meta = json!({
                        "tier_used": "tier2_text_only",
                        "yolo_ms": 0,
                        "total_ms": req_started.elapsed().as_millis(),
                        "detections": []
                    });
                    return (
                        StatusCode::OK,
                        Json(wrap_openai_response(&model, &content, meta)),
                    )
                        .into_response();
                }
                Err(err) => {
                    warn!(error = %err, "Text-only Tier 2 thất bại");
                }
            }
        }
        let msg = json!({
            "abnormal": false,
            "severity": "normal",
            "behavior_type": "normal",
            "confidence": 0,
            "summary_vi": "fly-cam-ai (Rust + YOLO11n) đang hoạt động bình thường.",
            "reason_vi": "Yêu cầu không chứa ảnh để phân tích."
        });
        let meta = json!({
            "tier_used": "health_text",
            "yolo_ms": 0,
            "total_ms": req_started.elapsed().as_millis(),
            "detections": []
        });
        return (
            StatusCode::OK,
            Json(wrap_openai_response("yolo11n", &msg.to_string(), meta)),
        )
            .into_response();
    };

    // Tier 1: YOLO11n ONNX inference
    let session = Arc::clone(&state.session);
    let cfg = state.config.clone();
    let yolo_res =
        tokio::task::spawn_blocking(move || run_yolo_sync(&session, &img_bytes, &cfg)).await;

    let (dets, _w, _h, yolo_ms) = match yolo_res {
        Ok(Ok(out)) => out,
        Ok(Err(e)) => {
            error!(error = %e, "Lỗi Tier 1 YOLO11n");
            return (
                StatusCode::UNPROCESSABLE_ENTITY,
                Json(json!({ "error": { "message": format!("Lỗi YOLO11n: {e}") } })),
            )
                .into_response();
        }
        Err(e) => {
            error!(error = %e, "Lỗi join task YOLO11n");
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": { "message": format!("Task lỗi: {e}") } })),
            )
                .into_response();
        }
    };

    // Fast-exit 1: No watched object detected
    if dets.is_empty() {
        state
            .metrics
            .tier1_fast_exits
            .fetch_add(1, Ordering::Relaxed);
        let decision = CamAiDecision {
            abnormal: false,
            severity: "normal",
            behavior_type: "normal",
            confidence: 0,
            summary_vi: "Không phát hiện người hoặc phương tiện (lọc nhanh YOLO11n).".to_string(),
            reason_vi: "Chỉ là chuyển động nền (lá cây/ánh sáng/mưa gió).".to_string(),
        };
        let content = serde_json::to_string(&decision).unwrap_or_default();
        let meta = json!({
            "tier_used": "tier1_fast_exit",
            "yolo_ms": yolo_ms,
            "total_ms": req_started.elapsed().as_millis(),
            "detections": []
        });
        return (
            StatusCode::OK,
            Json(wrap_openai_response("yolo11n", &content, meta)),
        )
            .into_response();
    }

    // Fast-exit 2: Only non-escalated objects (e.g., cat/dog)
    let needs_escalation = dets
        .iter()
        .any(|d| state.config.escalate_classes.contains(&d.label));
    if !needs_escalation {
        state
            .metrics
            .tier1_pet_exits
            .fetch_add(1, Ordering::Relaxed);
        let summary_detail = summarize_detections_vi(&dets);
        let max_conf = dets
            .iter()
            .map(|d| (d.confidence * 100.0).round() as u32)
            .max()
            .unwrap_or(0);
        let decision = CamAiDecision {
            abnormal: false,
            severity: "normal",
            behavior_type: "normal",
            confidence: max_conf,
            summary_vi: format!("YOLO11n chỉ phát hiện {summary_detail}."),
            reason_vi: "Đối tượng không nằm trong nhóm cần phân tích hành vi Tầng 2.".to_string(),
        };
        let content = serde_json::to_string(&decision).unwrap_or_default();
        let meta = json!({
            "tier_used": "tier1_pet_exit",
            "yolo_ms": yolo_ms,
            "total_ms": req_started.elapsed().as_millis(),
            "detections": dets
        });
        return (
            StatusCode::OK,
            Json(wrap_openai_response("yolo11n", &content, meta)),
        )
            .into_response();
    }

    // Tier 2: Escalate to VLM if enabled and keys are configured
    if state.config.enable_tier2 && state.key_pool.len() > 0 {
        let hint = summarize_detections_vi(&dets);
        let enriched = enrich_messages_with_hint(&messages, &hint);
        match call_tier2_vlm(&state, &enriched, temperature, max_tokens, false).await {
            Ok((model, content)) => {
                state.metrics.tier2_success.fetch_add(1, Ordering::Relaxed);
                let meta = json!({
                    "tier_used": "tier2_vlm",
                    "yolo_ms": yolo_ms,
                    "total_ms": req_started.elapsed().as_millis(),
                    "detections": dets
                });
                return (
                    StatusCode::OK,
                    Json(wrap_openai_response(&model, &content, meta)),
                )
                    .into_response();
            }
            Err(err) => {
                warn!(error = %err, "Tất cả key Tầng 2 đều lỗi, chuyển về dự phòng YOLO11n");
                state
                    .metrics
                    .tier2_fallbacks
                    .fetch_add(1, Ordering::Relaxed);
                let decision = synthesize_yolo_decision(
                    &dets,
                    "Dự phòng YOLO11n do VLM Tầng 2 đang bận hoặc hết quota.",
                );
                let content = serde_json::to_string(&decision).unwrap_or_default();
                let meta = json!({
                    "tier_used": "tier1_fallback_after_vlm_err",
                    "yolo_ms": yolo_ms,
                    "total_ms": req_started.elapsed().as_millis(),
                    "vlm_error": truncate_chars(&err, 220),
                    "detections": dets
                });
                return (
                    StatusCode::OK,
                    Json(wrap_openai_response("yolo11n-fallback", &content, meta)),
                )
                    .into_response();
            }
        }
    }

    // Tier 2 disabled or no keys configured -> graceful YOLO11n synthesis
    state
        .metrics
        .tier2_fallbacks
        .fetch_add(1, Ordering::Relaxed);
    let decision = synthesize_yolo_decision(&dets, "Chế độ thuần YOLO11n Tầng 1.");
    let content = serde_json::to_string(&decision).unwrap_or_default();
    let meta = json!({
        "tier_used": "tier1_only",
        "yolo_ms": yolo_ms,
        "total_ms": req_started.elapsed().as_millis(),
        "detections": dets
    });
    (
        StatusCode::OK,
        Json(wrap_openai_response("yolo11n", &content, meta)),
    )
        .into_response()
}

async fn vision_raw_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(mut payload): Json<Value>,
) -> Response {
    if let Err(resp) = check_auth(&headers, &state.config.api_auth_token) {
        return resp;
    }
    let req_started = Instant::now();
    let (hub_keys_opt, hub_entries_opt, hub_url_opt, hub_ver_opt) = if let Some(obj) = payload.as_object_mut() {
        let hk = obj.remove("hub_ai_keys").and_then(|v| {
            v.as_array().map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_str().map(str::to_string))
                    .collect::<Vec<_>>()
            })
        });
        let he = obj.remove("hub_ai_key_entries").and_then(|v| {
            serde_json::from_value::<Vec<HubKeyEntry>>(v).ok()
        });
        let hu = obj
            .remove("hub_url")
            .and_then(|v| v.as_str().map(|s| s.trim().trim_end_matches('/').to_string()));
        let hv = obj
            .remove("hub_version")
            .and_then(|v| v.as_str().map(|s| s.trim().to_string()));
        (hk, he, hu, hv)
    } else {
        (None, None, None, None)
    };
    {
        let synced = if hub_keys_opt.is_some() || hub_entries_opt.is_some() {
            Some(state.key_pool.set_hub_keys(
                hub_keys_opt.unwrap_or_default(),
                hub_entries_opt.unwrap_or_default(),
            ))
        } else {
            None
        };
        let mut hl = state.hub_link.lock().unwrap_or_else(|e| e.into_inner());
        hl.last_seen_unix = now_unix();
        if let Some(cnt) = synced {
            hl.synced_keys_count = cnt;
        }
        if let Some(u) = hub_url_opt.filter(|s| !s.is_empty()) {
            hl.hub_url = u;
        }
        if let Some(v) = hub_ver_opt.filter(|s| !s.is_empty()) {
            hl.hub_version = v;
        }
    }
    let temperature = payload.get("temperature").and_then(|v| v.as_f64()).unwrap_or(0.2);
    let max_tokens = payload.get("max_tokens").and_then(|v| v.as_u64()).unwrap_or(300);
    let messages = payload.get("messages").cloned().unwrap_or_else(|| json!([]));
    match call_tier2_vlm(&state, &messages, temperature, max_tokens, true).await {
        Ok((model, content)) => {
            let meta = json!({
                "tier_used": "vision_raw",
                "yolo_ms": 0,
                "total_ms": req_started.elapsed().as_millis(),
                "detections": []
            });
            (
                StatusCode::OK,
                Json(wrap_openai_response(&model, &content, meta)),
            )
                .into_response()
        }
        Err(err) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "error": { "message": err } })),
        )
            .into_response(),
    }
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
    info!("Đang tắt fly-cam-ai...");
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let cfg = AppConfig::from_env();
    let port: u16 = env::var("PORT")
        .ok()
        .and_then(|p| p.trim().parse().ok())
        .unwrap_or(8080);

    if !Path::new(&cfg.model_path).exists() {
        return Err(anyhow!(
            "Không tìm thấy file model ONNX tại {}",
            cfg.model_path
        ));
    }

    info!(
        model_path = %cfg.model_path,
        ort_threads = cfg.ort_threads,
        yolo_conf = cfg.yolo_conf,
        yolo_iou = cfg.yolo_iou,
        "Đang nạp YOLO11n ONNX Runtime..."
    );

    let environment = ort::init()
        .build()
        .map_err(|e| anyhow!("Không khởi tạo được ONNX Environment: {e}"))?;

    let session = Session::builder(&environment)
        .map_err(|e| anyhow!("Không tạo được Session::builder(): {e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| anyhow!("Lỗi đặt OptimizationLevel: {e}"))?
        .with_intra_threads(cfg.ort_threads)
        .map_err(|e| anyhow!("Lỗi đặt intra_threads: {e}"))?
        .commit_from_file(&cfg.model_path)
        .map_err(|e| anyhow!("Không nạp được model {}: {e}", cfg.model_path))?;

    let key_pool = Arc::new(KeyPool::from_env());
    let hub_link = Arc::new(Mutex::new(HubLinkState::from_env()));
    let http = Client::builder()
        .timeout(std::time::Duration::from_secs(20))
        .build()
        .context("Không khởi tạo được HTTP client")?;

    info!(
        tier2_enabled = cfg.enable_tier2,
        tier2_keys = key_pool.len(),
        auth_enabled = cfg.api_auth_token.is_some(),
        "fly-cam-ai v{VERSION} sẵn sàng!"
    );

    let state = AppState {
        config: cfg,
        _env: Arc::new(environment),
        session: Arc::new(Mutex::new(session)),
        key_pool,
        hub_link,
        http,
        metrics: Arc::new(Metrics::default()),
    };

    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods(Any)
        .allow_headers(Any);

    let app = Router::new()
        .route("/", get(health_handler))
        .route("/health", get(health_handler))
        .route("/api/sync_keys", post(sync_keys_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        .route("/v1/vision/raw", post(vision_raw_handler))
        .route("/api/detect", post(detect_handler))
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        .layer(cors)
        .with_state(state);

    let addr = SocketAddr::from(([0, 0, 0, 0], port));
    info!("Đang lắng nghe trên http://{addr}");
    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;

    Ok(())
}
