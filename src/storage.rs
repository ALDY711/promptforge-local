//! Penyimpanan lokal atomik berbasis JSON (riwayat optimasi & contoh latih kustom).
//! Zero external database dependencies, aman terhadap penulisan parsial melalui temp+rename.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::json::{parse_json, JsonValue};
use crate::types::{HistoryItem, TrainingSample};

const MAX_HISTORY_ITEMS: usize = 200;

pub struct LocalStorage {
    history_path: PathBuf,
    custom_samples_path: PathBuf,
}

impl LocalStorage {
    pub fn new(history_path: PathBuf, custom_samples_path: PathBuf) -> Self {
        Self {
            history_path,
            custom_samples_path,
        }
    }

    pub fn list_history(&self, limit: usize) -> Vec<HistoryItem> {
        let mut items = self.read_all_history();
        items.reverse(); // Terbaru di urutan pertama.
        items.truncate(limit);
        items
    }

    pub fn append_history(
        &self,
        raw_prompt: &str,
        optimized_prompt: &str,
        domain: &str,
        archetype: &str,
        output_format: &str,
        depth: &str,
        compliance_status: &str,
        score_before: f64,
        score_after: f64,
        profile_id: &str,
    ) -> Result<u64, String> {
        let mut items = self.read_all_history();
        let next_id = items.iter().map(|i| i.id).max().unwrap_or(0) + 1;
        let item = HistoryItem {
            id: next_id,
            created_at: utc_timestamp_iso8601(),
            raw_prompt: raw_prompt.to_string(),
            optimized_prompt: optimized_prompt.to_string(),
            domain: domain.to_string(),
            archetype: archetype.to_string(),
            output_format: output_format.to_string(),
            depth: depth.to_string(),
            compliance_status: compliance_status.to_string(),
            score_before,
            score_after,
            profile_id: profile_id.to_string(),
        };
        items.push(item);
        if items.len() > MAX_HISTORY_ITEMS {
            let drain_count = items.len() - MAX_HISTORY_ITEMS;
            items.drain(0..drain_count);
        }
        let json = JsonValue::Array(items.iter().map(|i| i.to_json()).collect());
        write_atomic(&self.history_path, &json.to_json_string())?;
        Ok(next_id)
    }

    pub fn clear_history(&self) -> Result<(), String> {
        write_atomic(&self.history_path, "[]")
    }

    pub fn add_custom_sample(&self, sample: TrainingSample) -> Result<usize, String> {
        let mut samples = self.read_custom_samples();
        samples.push(sample);
        let json = JsonValue::Array(
            samples
                .iter()
                .map(|s| {
                    JsonValue::obj(vec![
                        ("text", JsonValue::str_val(&s.text)),
                        ("domain", JsonValue::str_val(&s.domain)),
                        ("archetype", JsonValue::str_val(&s.archetype)),
                    ])
                })
                .collect(),
        );
        write_atomic(&self.custom_samples_path, &json.to_json_pretty())?;
        Ok(samples.len())
    }

    pub fn custom_samples_count(&self) -> usize {
        self.read_custom_samples().len()
    }

    fn read_all_history(&self) -> Vec<HistoryItem> {
        if !self.history_path.exists() {
            return Vec::new();
        }
        let Ok(raw) = fs::read_to_string(&self.history_path) else {
            return Vec::new();
        };
        let Ok(JsonValue::Array(arr)) = parse_json(&raw) else {
            return Vec::new();
        };
        arr.iter().filter_map(HistoryItem::from_json).collect()
    }

    fn read_custom_samples(&self) -> Vec<TrainingSample> {
        if !self.custom_samples_path.exists() {
            return Vec::new();
        }
        let Ok(raw) = fs::read_to_string(&self.custom_samples_path) else {
            return Vec::new();
        };
        let Ok(JsonValue::Array(arr)) = parse_json(&raw) else {
            return Vec::new();
        };
        arr.iter()
            .filter_map(|v| {
                Some(TrainingSample {
                    text: v.get("text")?.as_str()?.to_string(),
                    domain: v.get("domain")?.as_str()?.to_string(),
                    archetype: v.get("archetype")?.as_str()?.to_string(),
                })
            })
            .collect()
    }
}

fn write_atomic(path: &Path, content: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Gagal membuat direktori penyimpanan: {}", e))?;
    }
    let tmp = path.with_extension("json.tmp");
    fs::write(&tmp, content).map_err(|e| format!("Gagal menulis file sementara: {}", e))?;
    fs::rename(&tmp, path).map_err(|e| format!("Gagal menyinkronkan file atomik: {}", e))?;
    Ok(())
}

/// Menghasilkan stempel waktu UTC ISO-8601 tanpa dependensi crate eksternal (algoritma Howard Hinnant).
pub fn utc_timestamp_iso8601() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3600;
    let min = (rem % 3600) / 60;
    let sec = rem % 60;

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };

    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z",
        year, m, d, hour, min, sec
    )
}
