//! Mesin AI Lokal Rust Murni v2.1 — 4-Model Deep Ensemble + Deteksi OOD Berbasis Vocab Coverage.
//!
//! Arsitektur Ensemble Dual-Vocabulary:
//! - Stream Domain (20 kelas): kosakata bersih tanpa kata kerja tugas umum agar tajam membedakan bidang.
//! - Stream Arketipe (8 kelas): kosakata penuh mempertahankan verba aksi dan frasa instruksi.
//! - 4 Model dalam Ensemble:
//!   1. 2-Layer Neural MLP (Sparse TF-IDF -> Hidden LeakyReLU -> Softmax) + AdamW + Label Smoothing + Temp Scaling
//!   2. L2-Regularized Multinomial Logistic Regression (Class-Balanced Softmax SGD)
//!   3. Log-Odds Multinomial/Complement Naive Bayes (NBSVM-style, sangat tajam & sparse!)
//!   4. Sparse Cosine k-NN Semantic Memory (k=7) + Vocab-Coverage OOD Gate 4-Sinyal

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::thread;
use std::time::Instant;

use crate::json::{parse_json, JsonValue};
use crate::knowledge::{archetype_label, domain_label};
use crate::normalizer::extract_salient_keyphrases;
use crate::types::{
    ClassificationResult, DomainCvStat, DomainScore, MatchedSkill, ModelVote, NearestPattern,
    TrainMetrics, TrainingSample,
};

const MAX_DOMAIN_VOCAB: usize = 12_500;
const MAX_ARCH_VOCAB: usize = 7_000;
const MAX_SKILL_VOCAB: usize = 5_000;
const DOMAIN_MLP_HIDDEN: usize = 60;
const ARCH_MLP_HIDDEN: usize = 44;
const MLP_EPOCHS: usize = 70;
const LR_EPOCHS: usize = 105;
const NB_ALPHA: f32 = 0.25;
const KNN_K: usize = 7;
const QUANT_SCALE: f32 = 1000.0;
const LABEL_SMOOTHING: f32 = 0.08;
const MLP_TEMPERATURE: f32 = 1.65;

// Stopword netral (penghubung/preposisi) untuk kedua stream.
const NEUTRAL_STOPWORDS: &[&str] = &[
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "pada", "untuk", "dengan",
    "agar", "supaya", "atau", "juga", "saja", "lebih", "sangat", "secara", "dalam",
    "oleh", "serta", "sebagai", "tersebut", "akan", "dapat", "bisa", "telah", "sudah",
    "the", "and", "of", "in", "to", "for", "with", "on", "is", "are", "be", "this",
    "that", "into", "from", "by", "as", "at", "it", "an", "or", "your", "our", "my",
    "a", "using", "menggunakan", "pake", "pakai", "saya", "kami", "kita", "anda",
    "lengkap", "detail", "rapi", "jelas", "mudah", "cepat", "baik", "baru", "lama",
    "beserta", "tanpa", "melalui", "berikut", "tentang", "mengenai",
];

// Kata kerja tugas lintas-domain: DIPERTAHANKAN pada stream Arketipe, DISARING pada stream Domain!
const DOMAIN_TASK_VERBS: &[&str] = &[
    "buat", "buatkan", "buatlah", "bikin", "bikinin", "buatin", "tolong", "bantu",
    "ubah", "rapikan", "perbaiki", "cari", "kenapa", "mengapa", "analisis", "audit",
    "evaluasi", "tinjau", "bandingkan", "optimasi", "optimalkan", "percepat", "kurangi",
    "tingkatkan", "jelaskan", "susun", "rancang", "konversi", "ringkas", "terjemahkan",
    "format", "ekstrak", "cara", "panduan", "teknik", "metode", "langkah", "daftar",
    "create", "build", "make", "design", "write", "draft", "implement", "refactor",
    "migrate", "update", "rewrite", "convert", "fix", "debug", "resolve", "troubleshoot",
    "diagnose", "analyze", "review", "evaluate", "compare", "inspect", "optimize",
    "reduce", "improve", "explain", "plan", "brainstorm", "transform", "summarize",
    "translate", "how", "why", "what", "guide", "step", "complete", "clean", "simple",
];

#[derive(Debug, Clone)]
pub struct NeuralMlp {
    pub hidden: usize,
    pub classes: usize,
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct TaskEnsemble {
    pub classes: Vec<String>,
    pub mlp: NeuralMlp,
    pub lr_weights: Vec<Vec<f32>>,
    pub lr_biases: Vec<f32>,
    /// Log-Odds Naive Bayes sparse weights: ln P(f|c) - ln P(f|~c)
    pub nb_weights: Vec<Vec<f32>>,
    pub nb_priors: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct MemoryEntry {
    pub text: String,
    pub domain_idx: usize,
    pub archetype_idx: usize,
    pub dom_vec: Vec<(usize, f32)>,
    pub arch_vec: Vec<(usize, f32)>,
}

#[derive(Debug, Clone)]
pub struct SkillCard {
    pub id: String,
    pub source: String,
    pub domain: String,
    pub title_id: String,
    pub title_en: String,
    pub principles_id: Vec<String>,
    pub principles_en: Vec<String>,
    pub verification_id: Vec<String>,
    pub verification_en: Vec<String>,
    pub vec: Vec<(usize, f32)>,
}

#[derive(Debug, Clone)]
pub struct LocalMlModel {
    pub version: String,
    pub dom_vocab: HashMap<String, usize>,
    pub dom_vocab_terms: Vec<String>,
    pub dom_idf: Vec<f32>,
    pub arch_vocab: HashMap<String, usize>,
    pub arch_vocab_terms: Vec<String>,
    pub arch_idf: Vec<f32>,
    pub domain_ensemble: TaskEnsemble,
    pub archetype_ensemble: TaskEnsemble,
    pub memory: Vec<MemoryEntry>,
    pub skill_vocab: HashMap<String, usize>,
    pub skill_vocab_terms: Vec<String>,
    pub skill_idf: Vec<f32>,
    pub skill_cards: Vec<SkillCard>,
}

/// Ekstraktor fitur kata (unigram + bigram) + karakter 4-gram; mengembalikan (fitur, jumlah_kata_isi).
pub fn extract_features(text: &str, filter_task_verbs: bool) -> (HashMap<String, usize>, usize) {
    let stop: HashSet<&str> = NEUTRAL_STOPWORDS.iter().copied().collect();
    let verbs: HashSet<&str> = if filter_task_verbs {
        DOMAIN_TASK_VERBS.iter().copied().collect()
    } else {
        HashSet::new()
    };

    let mut counts: HashMap<String, usize> = HashMap::new();
    let lower = text.to_lowercase();

    let mut words: Vec<String> = Vec::new();
    let mut cur = String::new();
    for ch in lower.chars() {
        if ch.is_alphanumeric() || matches!(ch, '+' | '#' | '_' | '-') {
            cur.push(ch);
        } else if !cur.is_empty() {
            let trimmed = cur.trim_matches('-').to_string();
            cur.clear();
            if trimmed.len() >= 2
                && !stop.contains(trimmed.as_str())
                && !verbs.contains(trimmed.as_str())
                && !trimmed.chars().all(|c| c.is_ascii_digit())
            {
                words.push(trimmed);
            }
        }
    }
    if !cur.is_empty() {
        let trimmed = cur.trim_matches('-').to_string();
        if trimmed.len() >= 2
            && !stop.contains(trimmed.as_str())
            && !verbs.contains(trimmed.as_str())
            && !trimmed.chars().all(|c| c.is_ascii_digit())
        {
            words.push(trimmed);
        }
    }

    let content_word_count = words.len();

    for w in &words {
        *counts.entry(format!("w:{}", w)).or_insert(0) += 1;
        let chars: Vec<char> = format!("^{}$", w).chars().collect();
        if chars.len() >= 5 {
            for win in chars.windows(4) {
                let mut gram = String::with_capacity(6);
                gram.push_str("c:");
                for &c in win {
                    gram.push(c);
                }
                *counts.entry(gram).or_insert(0) += 1;
            }
        }
    }

    for pair in words.windows(2) {
        *counts
            .entry(format!("b:{}_{}", pair[0], pair[1]))
            .or_insert(0) += 1;
    }

    (counts, content_word_count)
}

fn build_vocab_and_idf(
    samples: &[TrainingSample],
    filter_task_verbs: bool,
    max_vocab: usize,
) -> (HashMap<String, usize>, Vec<String>, Vec<f32>) {
    let n_docs = samples.len().max(1) as f32;
    let mut df: HashMap<String, usize> = HashMap::new();

    for sample in samples {
        let (feats, _) = extract_features(&sample.text, filter_task_verbs);
        for term in feats.keys() {
            *df.entry(term.clone()).or_insert(0) += 1;
        }
    }

    let mut scored_terms: Vec<(String, usize, f32)> = df
        .into_iter()
        .filter(|(term, doc_freq)| {
            term.starts_with("w:") || (term.starts_with("b:") && *doc_freq >= 2) || *doc_freq >= 3
        })
        .map(|(term, doc_freq)| {
            let priority = if term.starts_with("w:") {
                (doc_freq as f32) * 3.5 + 45.0
            } else if term.starts_with("b:") {
                (doc_freq as f32) * 2.2 + 20.0
            } else {
                doc_freq as f32
            };
            (term, doc_freq, priority)
        })
        .collect();

    scored_terms.sort_by(|a, b| {
        b.2.partial_cmp(&a.2)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    scored_terms.truncate(max_vocab);

    let mut vocab = HashMap::with_capacity(scored_terms.len());
    let mut vocab_terms = Vec::with_capacity(scored_terms.len());
    let mut idf = Vec::with_capacity(scored_terms.len());

    for (idx, (term, doc_freq, _)) in scored_terms.into_iter().enumerate() {
        let base_idf = ((1.0 + n_docs) / (1.0 + doc_freq as f32)).ln() + 1.0;
        let boost = if term.starts_with("w:") {
            2.7
        } else if term.starts_with("b:") {
            2.1
        } else {
            0.35
        };
        vocab.insert(term.clone(), idx);
        vocab_terms.push(term);
        idf.push(base_idf * boost);
    }

    (vocab, vocab_terms, idf)
}

/// Mengubah teks menjadi vektor TF-IDF ternormalisasi + metrik cakupan kosakata (matched_words, total_words).
fn vectorize_with_coverage(
    text: &str,
    vocab: &HashMap<String, usize>,
    idf: &[f32],
    filter_task_verbs: bool,
) -> (Vec<(usize, f32)>, usize, usize) {
    let (counts, total_content_words) = extract_features(text, filter_task_verbs);
    let mut sparse: Vec<(usize, f32)> = Vec::new();
    let mut norm_sq = 0.0_f32;
    let mut matched_words = 0usize;

    for (term, count) in counts {
        if let Some(&idx) = vocab.get(&term) {
            if term.starts_with("w:") {
                matched_words += 1;
            }
            let tf = 1.0 + (count as f32).ln();
            let val = tf * idf[idx];
            norm_sq += val * val;
            sparse.push((idx, val));
        }
    }

    let norm = norm_sq.sqrt();
    if norm > 1e-9 {
        for (_, v) in &mut sparse {
            *v /= norm;
        }
    }
    sparse.sort_unstable_by_key(|&(idx, _)| idx);
    (sparse, matched_words, total_content_words)
}

fn softmax_temp(logits: &[f32], temp: f32) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let inv_t = 1.0 / temp.max(0.1);
    let max_val = logits
        .iter()
        .map(|&x| x * inv_t)
        .fold(f32::NEG_INFINITY, f32::max);
    let mut exps: Vec<f32> = logits.iter().map(|&x| (x * inv_t - max_val).exp()).collect();
    let sum: f32 = exps.iter().sum();
    if sum > 0.0 {
        for e in &mut exps {
            *e /= sum;
        }
    }
    exps
}

fn sparse_cosine(a: &[(usize, f32)], b: &[(usize, f32)]) -> f32 {
    let (mut i, mut j) = (0usize, 0usize);
    let mut dot = 0.0_f32;
    while i < a.len() && j < b.len() {
        if a[i].0 == b[j].0 {
            dot += a[i].1 * b[j].1;
            i += 1;
            j += 1;
        } else if a[i].0 < b[j].0 {
            i += 1;
        } else {
            j += 1;
        }
    }
    dot.clamp(0.0, 1.0)
}

struct FastRng(u64);

impl FastRng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }
}

/// Melatih 2-Layer Neural MLP (AdamW + LeakyReLU + Label Smoothing + Feature Dropout 20%).
fn train_neural_mlp(
    vectors: &[Vec<(usize, f32)>],
    labels: &[usize],
    n_classes: usize,
    vocab_size: usize,
    hidden: usize,
    epochs: usize,
    seed: u64,
) -> NeuralMlp {
    let mut rng = FastRng::new(seed);
    let scale1 = (2.0 / (vocab_size.max(1) as f32)).sqrt().clamp(0.015, 0.10);
    let scale2 = (2.0 / (hidden.max(1) as f32)).sqrt();

    let mut w1 = vec![0.0_f32; vocab_size * hidden];
    for val in &mut w1 {
        *val = (rng.next_f32() * 2.0 - 1.0) * scale1;
    }
    let mut b1 = vec![0.0_f32; hidden];

    let mut w2 = vec![0.0_f32; n_classes * hidden];
    for val in &mut w2 {
        *val = (rng.next_f32() * 2.0 - 1.0) * scale2;
    }
    let mut b2 = vec![0.0_f32; n_classes];

    let mut m1 = vec![0.0_f32; vocab_size * hidden];
    let mut v1 = vec![0.0_f32; vocab_size * hidden];
    let mut step_w1 = vec![0u32; vocab_size];

    let mut mb1 = vec![0.0_f32; hidden];
    let mut vb1 = vec![0.0_f32; hidden];
    let mut mw2 = vec![0.0_f32; n_classes * hidden];
    let mut vw2 = vec![0.0_f32; n_classes * hidden];
    let mut mb2 = vec![0.0_f32; n_classes];
    let mut vb2 = vec![0.0_f32; n_classes];

    let mut class_counts = vec![0usize; n_classes];
    for &y in labels {
        class_counts[y] += 1;
    }
    let avg_count = (labels.len() as f32) / (n_classes.max(1) as f32);
    let class_weights: Vec<f32> = class_counts
        .iter()
        .map(|&c| (avg_count / (c.max(1) as f32)).sqrt().clamp(0.70, 1.45))
        .collect();

    let n = vectors.len();
    let mut indices: Vec<usize> = (0..n).collect();
    let mut h_pre = vec![0.0_f32; hidden];
    let mut h_act = vec![0.0_f32; hidden];
    let mut dh = vec![0.0_f32; hidden];
    let mut logits = vec![0.0_f32; n_classes];

    const BETA1: f32 = 0.9;
    const BETA2: f32 = 0.999;
    const EPS: f32 = 1e-8;
    const BASE_LR: f32 = 0.009;
    const WD: f32 = 1.6e-3;
    const LEAKY: f32 = 0.05;

    let smooth_off = LABEL_SMOOTHING / (n_classes.max(1) as f32);
    let smooth_on = 1.0 - LABEL_SMOOTHING + smooth_off;
    let mut global_step: u32 = 0;

    for epoch in 0..epochs {
        for i in (1..n).rev() {
            let j = ((rng.next_u64() >> 33) as usize) % (i + 1);
            indices.swap(i, j);
        }

        let progress = (epoch as f32) / (epochs.max(1) as f32);
        let lr = BASE_LR * (0.12 + 0.88 * 0.5 * (1.0 + (std::f32::consts::PI * progress).cos()));

        for &sample_idx in &indices {
            let x = &vectors[sample_idx];
            if x.is_empty() {
                continue;
            }
            let y = labels[sample_idx];
            let cw = class_weights[y];
            global_step += 1;

            // Feature dropout 20% untuk memaksa hidden layer mempelajari konsep lintas kata.
            let mut active: Vec<(usize, f32)> = Vec::with_capacity(x.len());
            for &(fi, val) in x {
                if x.len() <= 4 || rng.next_f32() > 0.20 {
                    active.push((fi, val * 1.25));
                }
            }
            if active.is_empty() {
                active.extend_from_slice(x);
            }

            h_pre.copy_from_slice(&b1);
            for &(fi, val) in &active {
                let row = &w1[fi * hidden..(fi + 1) * hidden];
                for j in 0..hidden {
                    h_pre[j] += row[j] * val;
                }
            }
            for j in 0..hidden {
                h_act[j] = if h_pre[j] > 0.0 {
                    h_pre[j]
                } else {
                    h_pre[j] * LEAKY
                };
            }

            for c in 0..n_classes {
                let row = &w2[c * hidden..(c + 1) * hidden];
                let mut sum = b2[c];
                for j in 0..hidden {
                    sum += row[j] * h_act[j];
                }
                logits[c] = sum;
            }
            let probs = softmax_temp(&logits, 1.0);

            let bc1 = 1.0 - BETA1.powi(global_step as i32);
            let bc2 = 1.0 - BETA2.powi(global_step as i32);
            let step_lr = lr * bc2.sqrt() / bc1;

            dh.fill(0.0);
            for c in 0..n_classes {
                let target = if c == y { smooth_on } else { smooth_off };
                let dz = (probs[c] - target) * cw;

                mb2[c] = BETA1 * mb2[c] + (1.0 - BETA1) * dz;
                vb2[c] = BETA2 * vb2[c] + (1.0 - BETA2) * dz * dz;
                b2[c] -= step_lr * mb2[c] / (vb2[c].sqrt() + EPS);

                let base = c * hidden;
                for j in 0..hidden {
                    let w_old = w2[base + j];
                    dh[j] += w_old * dz;

                    let gw = dz * h_act[j];
                    mw2[base + j] = BETA1 * mw2[base + j] + (1.0 - BETA1) * gw;
                    vw2[base + j] = BETA2 * vw2[base + j] + (1.0 - BETA2) * gw * gw;
                    w2[base + j] = w_old * (1.0 - lr * WD)
                        - step_lr * mw2[base + j] / (vw2[base + j].sqrt() + EPS);
                }
            }

            for j in 0..hidden {
                let slope = if h_pre[j] > 0.0 { 1.0 } else { LEAKY };
                dh[j] *= slope;

                mb1[j] = BETA1 * mb1[j] + (1.0 - BETA1) * dh[j];
                vb1[j] = BETA2 * vb1[j] + (1.0 - BETA2) * dh[j] * dh[j];
                b1[j] -= step_lr * mb1[j] / (vb1[j].sqrt() + EPS);
            }

            for &(fi, val) in &active {
                step_w1[fi] += 1;
                let t = step_w1[fi] as i32;
                let f_bc1 = 1.0 - BETA1.powi(t);
                let f_bc2 = 1.0 - BETA2.powi(t);
                let f_lr = lr * f_bc2.sqrt() / f_bc1;

                let base = fi * hidden;
                for j in 0..hidden {
                    let g = dh[j] * val;
                    let idx = base + j;
                    m1[idx] = BETA1 * m1[idx] + (1.0 - BETA1) * g;
                    v1[idx] = BETA2 * v1[idx] + (1.0 - BETA2) * g * g;
                    w1[idx] = w1[idx] * (1.0 - lr * WD)
                        - f_lr * m1[idx] / (v1[idx].sqrt() + EPS);
                }
            }
        }
    }

    NeuralMlp {
        hidden,
        classes: n_classes,
        w1,
        b1,
        w2,
        b2,
    }
}

impl NeuralMlp {
    pub fn predict_proba(&self, x: &[(usize, f32)], coverage_scale: f32) -> Vec<f32> {
        let mut h = self.b1.clone();
        let vocab_rows = self.w1.len() / self.hidden.max(1);
        for &(fi, val) in x {
            if fi < vocab_rows {
                let scaled = val * coverage_scale;
                let row = &self.w1[fi * self.hidden..(fi + 1) * self.hidden];
                for j in 0..self.hidden {
                    h[j] += row[j] * scaled;
                }
            }
        }
        for val in &mut h {
            if *val < 0.0 {
                *val *= 0.05;
            }
        }
        let mut logits = self.b2.clone();
        for c in 0..self.classes {
            let row = &self.w2[c * self.hidden..(c + 1) * self.hidden];
            let mut sum = 0.0_f32;
            for j in 0..self.hidden {
                sum += row[j] * h[j];
            }
            logits[c] += sum;
        }
        softmax_temp(&logits, MLP_TEMPERATURE)
    }

    fn write_bin<W: Write>(&self, w: &mut W) -> Result<(), String> {
        let vocab_rows = self.w1.len() / self.hidden.max(1);
        bin_write_u32(w, self.hidden as u32)?;
        bin_write_u32(w, self.classes as u32)?;
        bin_write_u32(w, vocab_rows as u32)?;

        for fi in 0..vocab_rows {
            let row = &self.w1[fi * self.hidden..(fi + 1) * self.hidden];
            let mut entries: Vec<(u16, i16)> = Vec::new();
            for (j, &v) in row.iter().enumerate() {
                let q = (v * QUANT_SCALE).round().clamp(-32767.0, 32767.0) as i16;
                if q.abs() >= 25 {
                    entries.push((j as u16, q));
                }
            }
            bin_write_u16(w, entries.len() as u16)?;
            for (j, q) in entries {
                bin_write_u16(w, j)?;
                bin_write_i16(w, q)?;
            }
        }
        bin_write_f32_q_slice(w, &self.b1)?;
        bin_write_f32_q_slice(w, &self.w2)?;
        bin_write_f32_q_slice(w, &self.b2)?;
        Ok(())
    }

    fn read_bin<R: Read>(r: &mut R, expected_vocab: usize) -> Result<Self, String> {
        let hidden = bin_read_u32(r)? as usize;
        let classes = bin_read_u32(r)? as usize;
        let vocab_rows = bin_read_u32(r)? as usize;
        if hidden == 0 || hidden > 1024 || classes == 0 || classes > 256 || vocab_rows != expected_vocab {
            return Err("Dimensi NeuralMlp pada artefak biner tidak valid".to_string());
        }
        let mut w1 = vec![0.0_f32; vocab_rows * hidden];
        for fi in 0..vocab_rows {
            let count = bin_read_u16(r)? as usize;
            if count > hidden {
                return Err("Jumlah entri sparse w1 melebihi hidden".to_string());
            }
            for _ in 0..count {
                let j = bin_read_u16(r)? as usize;
                let q = bin_read_i16(r)?;
                if j < hidden {
                    w1[fi * hidden + j] = (q as f32) / QUANT_SCALE;
                }
            }
        }
        let b1 = bin_read_f32_q_vec(r, hidden)?;
        let w2 = bin_read_f32_q_vec(r, classes * hidden)?;
        let b2 = bin_read_f32_q_vec(r, classes)?;
        Ok(Self {
            hidden,
            classes,
            w1,
            b1,
            w2,
            b2,
        })
    }
}

fn train_task_ensemble(
    vectors: &[Vec<(usize, f32)>],
    labels: &[usize],
    classes: Vec<String>,
    vocab_size: usize,
    mlp_hidden: usize,
    seed: u64,
) -> TaskEnsemble {
    let n_classes = classes.len();
    let n = vectors.len().max(1);

    // 1. 2-Layer Neural MLP (AdamW + Label Smoothing + Feature Dropout).
    let mlp = train_neural_mlp(vectors, labels, n_classes, vocab_size, mlp_hidden, MLP_EPOCHS, seed);

    // 2. Log-Odds Multinomial/Complement Naive Bayes (NBSVM-style: tajam & secara alami sparse!).
    let mut total_tf = vec![0.0_f32; vocab_size];
    let mut class_tf = vec![vec![0.0_f32; vocab_size]; n_classes];
    let mut class_counts = vec![0usize; n_classes];

    for (vec_sparse, &y) in vectors.iter().zip(labels.iter()) {
        class_counts[y] += 1;
        for &(fi, val) in vec_sparse {
            total_tf[fi] += val;
            class_tf[y][fi] += val;
        }
    }

    let total_sum: f32 = total_tf.iter().sum();
    let mut nb_weights = vec![vec![0.0_f32; vocab_size]; n_classes];
    let mut nb_priors = vec![0.0_f32; n_classes];
    let v_f32 = vocab_size.max(1) as f32;

    for c in 0..n_classes {
        nb_priors[c] = ((class_counts[c] as f32 + 1.0) / (n as f32 + n_classes as f32)).ln();
        let pos_sum: f32 = class_tf[c].iter().sum();
        let neg_sum = (total_sum - pos_sum).max(0.0);
        let pos_denom = pos_sum + NB_ALPHA * v_f32;
        let neg_denom = neg_sum + NB_ALPHA * v_f32;

        for f in 0..vocab_size {
            let pos_val = class_tf[c][f];
            let neg_val = (total_tf[f] - pos_val).max(0.0);
            // Log-odds ratio: sangat positif bila fitur khas kelas c, ~0 bila netral!
            let log_pos = ((pos_val + NB_ALPHA) / pos_denom).ln();
            let log_neg = ((neg_val + NB_ALPHA) / neg_denom).ln();
            let ratio = log_pos - log_neg;
            nb_weights[c][f] = if ratio.abs() > 0.15 { ratio } else { 0.0 };
        }
    }

    // 3. L2-Regularized Multinomial Logistic Regression (Class-Balanced Softmax SGD).
    let mut lr_weights = vec![vec![0.0_f32; vocab_size]; n_classes];
    let mut lr_biases = vec![0.0_f32; n_classes];
    let avg_count = (n as f32) / (n_classes.max(1) as f32);
    let class_bal: Vec<f32> = class_counts
        .iter()
        .map(|&c| (avg_count / (c.max(1) as f32)).sqrt().clamp(0.70, 1.45))
        .collect();

    let mut indices: Vec<usize> = (0..n).collect();
    let mut rng = FastRng::new(seed ^ 0xA5A5_5A5A_1234_5678);

    for epoch in 0..LR_EPOCHS {
        for i in (1..n).rev() {
            let j = ((rng.next_u64() >> 33) as usize) % (i + 1);
            indices.swap(i, j);
        }
        let lr = 2.1 / (1.0 + 0.025 * (epoch as f32));
        for &si in &indices {
            let x = &vectors[si];
            let y = labels[si];
            let cw = class_bal[y];

            let mut logits = vec![0.0_f32; n_classes];
            for c in 0..n_classes {
                let mut dot = lr_biases[c];
                let wc = &lr_weights[c];
                for &(fi, val) in x {
                    dot += wc[fi] * val;
                }
                logits[c] = dot;
            }
            let probs = softmax_temp(&logits, 1.0);
            for c in 0..n_classes {
                let target = if c == y { 1.0 } else { 0.0 };
                let grad = (probs[c] - target) * cw;
                lr_biases[c] -= lr * grad * 0.2;
                let wc = &mut lr_weights[c];
                for &(fi, val) in x {
                    wc[fi] -= lr * grad * val;
                }
            }
        }
        let decay = 1.0 - (lr * 3.0e-4).min(0.035);
        for row in &mut lr_weights {
            for w in row.iter_mut() {
                *w *= decay;
            }
        }
    }

    TaskEnsemble {
        classes,
        mlp,
        lr_weights,
        lr_biases,
        nb_weights,
        nb_priors,
    }
}

impl TaskEnsemble {
    pub fn predict_with_breakdown(
        &self,
        x: &[(usize, f32)],
        knn_probs: &[f32],
        coverage_scale: f32,
    ) -> (Vec<(String, f32)>, Vec<ModelVote>, f32) {
        let n_classes = self.classes.len();
        if n_classes == 0 {
            return (Vec::new(), Vec::new(), 0.0);
        }

        let mlp_probs = self.mlp.predict_proba(x, coverage_scale);

        let mut lr_logits = vec![0.0_f32; n_classes];
        let mut nb_logits = vec![0.0_f32; n_classes];

        for c in 0..n_classes {
            let mut dot = self.lr_biases[c];
            let mut nb_sum = self.nb_priors[c] * 0.2;
            let wc = &self.lr_weights[c];
            let nbc = &self.nb_weights[c];
            for &(fi, val) in x {
                if fi < wc.len() {
                    let s_val = val * coverage_scale;
                    dot += wc[fi] * s_val;
                    nb_sum += nbc[fi] * s_val * 1.45;
                }
            }
            lr_logits[c] = dot;
            nb_logits[c] = nb_sum;
        }
        let lr_probs = softmax_temp(&lr_logits, 1.0);
        let nb_probs = softmax_temp(&nb_logits, 1.0);
        let lr_top_conf = lr_probs.iter().copied().fold(0.0_f32, f32::max);

        let top_vote = |name: &str, probs: &[f32]| -> ModelVote {
            let mut best_i = 0usize;
            let mut best_p = -1.0_f32;
            for (i, &p) in probs.iter().enumerate() {
                if p > best_p {
                    best_p = p;
                    best_i = i;
                }
            }
            ModelVote {
                model_name: name.to_string(),
                top_domain: self.classes.get(best_i).cloned().unwrap_or_default(),
                confidence: best_p.max(0.0) as f64,
            }
        };

        let votes = vec![
            top_vote("neural_mlp", &mlp_probs),
            top_vote("softmax_lr", &lr_probs),
            top_vote("log_odds_nb", &nb_probs),
            top_vote("knn_semantic", knn_probs),
        ];

        // Ensemble 4-Model terkalibrasi: 28% Neural MLP + 30% Softmax LR + 28% Log-Odds NB + 14% Cosine k-NN
        let mut blended: Vec<(String, f32)> = (0..n_classes)
            .map(|c| {
                let kp = knn_probs.get(c).copied().unwrap_or(0.0);
                let p = 0.28 * mlp_probs[c]
                    + 0.30 * lr_probs[c]
                    + 0.28 * nb_probs[c]
                    + 0.14 * kp;
                (self.classes[c].clone(), p)
            })
            .collect();

        blended.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        (blended, votes, lr_top_conf)
    }

    fn write_bin<W: Write>(&self, w: &mut W) -> Result<(), String> {
        bin_write_u32(w, self.classes.len() as u32)?;
        for c in &self.classes {
            bin_write_str(w, c)?;
        }
        self.mlp.write_bin(w)?;
        bin_write_f32_q_slice(w, &self.lr_biases)?;
        bin_write_f32_q_slice(w, &self.nb_priors)?;
        bin_write_sparse_mat(w, &self.lr_weights, 15)?;
        bin_write_sparse_mat(w, &self.nb_weights, 180)?;
        Ok(())
    }

    fn read_bin<R: Read>(r: &mut R, vocab_size: usize) -> Result<Self, String> {
        let n_classes = bin_read_u32(r)? as usize;
        if n_classes == 0 || n_classes > 256 {
            return Err("Jumlah kelas ensemble tidak valid".to_string());
        }
        let mut classes = Vec::with_capacity(n_classes);
        for _ in 0..n_classes {
            classes.push(bin_read_str(r)?);
        }
        let mlp = NeuralMlp::read_bin(r, vocab_size)?;
        let lr_biases = bin_read_f32_q_vec(r, n_classes)?;
        let nb_priors = bin_read_f32_q_vec(r, n_classes)?;
        let lr_weights = bin_read_sparse_mat(r, n_classes, vocab_size)?;
        let nb_weights = bin_read_sparse_mat(r, n_classes, vocab_size)?;
        Ok(Self {
            classes,
            mlp,
            lr_weights,
            lr_biases,
            nb_weights,
            nb_priors,
        })
    }
}

fn knn_vote_single(
    query: &[(usize, f32)],
    memory: &[MemoryEntry],
    n_classes: usize,
    is_domain: bool,
) -> (Vec<f32>, f32, Vec<(usize, f32)>) {
    let mut scored: Vec<(usize, f32)> = memory
        .iter()
        .enumerate()
        .map(|(idx, entry)| {
            let v = if is_domain { &entry.dom_vec } else { &entry.arch_vec };
            (idx, sparse_cosine(query, v))
        })
        .collect();
    scored.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let max_sim = scored.first().map(|x| x.1).unwrap_or(0.0);
    let mut votes = vec![0.0_f32; n_classes];

    for &(mem_idx, sim) in scored.iter().take(KNN_K) {
        if sim <= 1e-4 {
            continue;
        }
        let weight = sim * sim + 0.04 * sim;
        let cls = if is_domain {
            memory[mem_idx].domain_idx
        } else {
            memory[mem_idx].archetype_idx
        };
        if cls < n_classes {
            votes[cls] += weight;
        }
    }

    let sum: f32 = votes.iter().sum();
    if sum > 1e-6 {
        for x in &mut votes {
            *x /= sum;
        }
    } else if !votes.is_empty() {
        let uniform = 1.0 / (votes.len() as f32);
        votes.fill(uniform);
    }

    let top_matches: Vec<(usize, f32)> = scored.into_iter().take(3).collect();
    (votes, max_sim, top_matches)
}

/// Validasi silang 5-Fold Stratified paralel lintas thread CPU untuk Domain (20) & Arketipe (8).
fn parallel_cross_validate(
    samples: &[TrainingSample],
    k_folds: usize,
) -> (f64, f64, Vec<DomainCvStat>) {
    let n = samples.len();
    if n < k_folds * 2 {
        return (0.0, 0.0, Vec::new());
    }

    let mut by_domain: HashMap<String, Vec<usize>> = HashMap::new();
    for (idx, s) in samples.iter().enumerate() {
        by_domain.entry(s.domain.clone()).or_default().push(idx);
    }
    let mut fold_of = vec![0usize; n];
    for indices in by_domain.values() {
        for (pos, &sample_idx) in indices.iter().enumerate() {
            fold_of[sample_idx] = pos % k_folds;
        }
    }

    let fold_results: Vec<(usize, usize, usize, HashMap<String, (usize, usize)>)> =
        thread::scope(|scope| {
            let mut handles = Vec::with_capacity(k_folds);
            for val_fold in 0..k_folds {
                let fold_ref = &fold_of;
                handles.push(scope.spawn(move || {
                    let mut train_s = Vec::new();
                    let mut val_s = Vec::new();
                    for (idx, s) in samples.iter().enumerate() {
                        if fold_ref[idx] == val_fold {
                            val_s.push(s.clone());
                        } else {
                            train_s.push(s.clone());
                        }
                    }

                    let (dom_vocab, _, dom_idf) =
                        build_vocab_and_idf(&train_s, true, MAX_DOMAIN_VOCAB);
                    let (arch_vocab, _, arch_idf) =
                        build_vocab_and_idf(&train_s, false, MAX_ARCH_VOCAB);

                    let dom_classes: Vec<String> = train_s
                        .iter()
                        .map(|s| s.domain.clone())
                        .collect::<BTreeSet<_>>()
                        .into_iter()
                        .collect();
                    let dom_map: HashMap<&str, usize> = dom_classes
                        .iter()
                        .enumerate()
                        .map(|(i, c)| (c.as_str(), i))
                        .collect();

                    let arch_classes: Vec<String> = train_s
                        .iter()
                        .map(|s| s.archetype.clone())
                        .collect::<BTreeSet<_>>()
                        .into_iter()
                        .collect();
                    let arch_map: HashMap<&str, usize> = arch_classes
                        .iter()
                        .enumerate()
                        .map(|(i, c)| (c.as_str(), i))
                        .collect();

                    let dom_vecs: Vec<Vec<(usize, f32)>> = train_s
                        .iter()
                        .map(|s| vectorize_with_coverage(&s.text, &dom_vocab, &dom_idf, true).0)
                        .collect();
                    let arch_vecs: Vec<Vec<(usize, f32)>> = train_s
                        .iter()
                        .map(|s| vectorize_with_coverage(&s.text, &arch_vocab, &arch_idf, false).0)
                        .collect();

                    let dom_labels: Vec<usize> =
                        train_s.iter().map(|s| dom_map[s.domain.as_str()]).collect();
                    let arch_labels: Vec<usize> = train_s
                        .iter()
                        .map(|s| arch_map[s.archetype.as_str()])
                        .collect();

                    let dom_ens = train_task_ensemble(
                        &dom_vecs,
                        &dom_labels,
                        dom_classes.clone(),
                        dom_vocab.len(),
                        DOMAIN_MLP_HIDDEN,
                        0x1111_2222_3333_4444 ^ (val_fold as u64),
                    );
                    let arch_ens = train_task_ensemble(
                        &arch_vecs,
                        &arch_labels,
                        arch_classes.clone(),
                        arch_vocab.len(),
                        ARCH_MLP_HIDDEN,
                        0x5555_6666_7777_8888 ^ (val_fold as u64),
                    );

                    let mem: Vec<MemoryEntry> = train_s
                        .iter()
                        .zip(dom_vecs.into_iter().zip(arch_vecs.into_iter()))
                        .map(|(s, (dv, av))| MemoryEntry {
                            text: String::new(),
                            domain_idx: dom_map[s.domain.as_str()],
                            archetype_idx: arch_map[s.archetype.as_str()],
                            dom_vec: dv,
                            arch_vec: av,
                        })
                        .collect();

                    let mut dom_ok = 0usize;
                    let mut arch_ok = 0usize;
                    let mut per_dom: HashMap<String, (usize, usize)> = HashMap::new();

                    for s in &val_s {
                        let (qd, _, _) =
                            vectorize_with_coverage(&s.text, &dom_vocab, &dom_idf, true);
                        let (qa, _, _) =
                            vectorize_with_coverage(&s.text, &arch_vocab, &arch_idf, false);

                        let (knn_d, _, _) = knn_vote_single(&qd, &mem, dom_classes.len(), true);
                        let (knn_a, _, _) = knn_vote_single(&qa, &mem, arch_classes.len(), false);

                        let (dp, _, _) = dom_ens.predict_with_breakdown(&qd, &knn_d, 1.0);
                        let (ap, _, _) = arch_ens.predict_with_breakdown(&qa, &knn_a, 1.0);

                        let entry = per_dom.entry(s.domain.clone()).or_insert((0, 0));
                        entry.1 += 1;
                        if dp.first().map(|x| x.0.as_str()) == Some(s.domain.as_str()) {
                            dom_ok += 1;
                            entry.0 += 1;
                        }
                        if ap.first().map(|x| x.0.as_str()) == Some(s.archetype.as_str()) {
                            arch_ok += 1;
                        }
                    }
                    (dom_ok, arch_ok, val_s.len(), per_dom)
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

    let mut total_dom_ok = 0usize;
    let mut total_arch_ok = 0usize;
    let mut total_n = 0usize;
    let mut agg_per_dom: HashMap<String, (usize, usize)> = HashMap::new();

    for (dok, aok, cnt, pd) in fold_results {
        total_dom_ok += dok;
        total_arch_ok += aok;
        total_n += cnt;
        for (dom, (ok, tot)) in pd {
            let e = agg_per_dom.entry(dom).or_insert((0, 0));
            e.0 += ok;
            e.1 += tot;
        }
    }

    let mut per_domain_cv: Vec<DomainCvStat> = agg_per_dom
        .into_iter()
        .map(|(domain, (ok, support))| DomainCvStat {
            domain,
            accuracy: if support == 0 {
                0.0
            } else {
                (ok as f64) / (support as f64)
            },
            support,
        })
        .collect();
    per_domain_cv.sort_by(|a, b| a.domain.cmp(&b.domain));

    let dom_acc = if total_n == 0 {
        0.0
    } else {
        (total_dom_ok as f64) / (total_n as f64)
    };
    let arch_acc = if total_n == 0 {
        0.0
    } else {
        (total_arch_ok as f64) / (total_n as f64)
    };

    (dom_acc, arch_acc, per_domain_cv)
}

pub fn load_corpus(
    corpus_path: &Path,
    custom_samples_path: &Path,
) -> Result<Vec<TrainingSample>, String> {
    let raw = fs::read_to_string(corpus_path)
        .map_err(|e| format!("Gagal membaca korpus '{}': {}", corpus_path.display(), e))?;
    let parsed = parse_json(&raw)?;
    let arr = parsed
        .get("samples")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "Korpus JSON harus memiliki array 'samples'".to_string())?;

    let mut samples = Vec::with_capacity(arr.len());
    for item in arr {
        if let (Some(text), Some(domain), Some(archetype)) = (
            item.get("text").and_then(|v| v.as_str()),
            item.get("domain").and_then(|v| v.as_str()),
            item.get("archetype").and_then(|v| v.as_str()),
        ) {
            samples.push(TrainingSample {
                text: text.to_string(),
                domain: domain.to_string(),
                archetype: archetype.to_string(),
            });
        }
    }

    if custom_samples_path.exists() {
        if let Ok(custom_raw) = fs::read_to_string(custom_samples_path) {
            if let Ok(JsonValue::Array(items)) = parse_json(&custom_raw) {
                for item in items {
                    if let (Some(text), Some(domain), Some(archetype)) = (
                        item.get("text").and_then(|v| v.as_str()),
                        item.get("domain").and_then(|v| v.as_str()),
                        item.get("archetype").and_then(|v| v.as_str()),
                    ) {
                        samples.push(TrainingSample {
                            text: text.to_string(),
                            domain: domain.to_string(),
                            archetype: archetype.to_string(),
                        });
                    }
                }
            }
        }
    }

    if samples.len() < 10 {
        return Err("Korpus latih terlalu sedikit (minimal 10 contoh)".to_string());
    }
    Ok(samples)
}

fn json_str_list(item: &JsonValue, key: &str) -> Vec<String> {
    item.get(key)
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str().map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default()
}

/// Memuat dan mengindeks bank pengetahuan skill (.gemini + GEMINI.md) menjadi vektor TF-IDF sparse.
fn load_and_index_skills(
    skill_knowledge_path: &Path,
) -> (HashMap<String, usize>, Vec<String>, Vec<f32>, Vec<SkillCard>) {
    if !skill_knowledge_path.exists() {
        return (HashMap::new(), Vec::new(), Vec::new(), Vec::new());
    }
    let Ok(raw) = fs::read_to_string(skill_knowledge_path) else {
        return (HashMap::new(), Vec::new(), Vec::new(), Vec::new());
    };
    let Ok(parsed) = parse_json(&raw) else {
        return (HashMap::new(), Vec::new(), Vec::new(), Vec::new());
    };
    let Some(arr) = parsed.get("skills").and_then(|v| v.as_array()) else {
        return (HashMap::new(), Vec::new(), Vec::new(), Vec::new());
    };

    let mut raw_cards: Vec<(SkillCard, String)> = Vec::with_capacity(arr.len());
    for item in arr {
        let Some(id) = item.get("id").and_then(|v| v.as_str()) else {
            continue;
        };
        let source = item.get("source").and_then(|v| v.as_str()).unwrap_or("").to_string();
        let domain = item
            .get("domain")
            .and_then(|v| v.as_str())
            .unwrap_or("software_engineering")
            .to_string();
        let title_id = item.get("title_id").and_then(|v| v.as_str()).unwrap_or(id).to_string();
        let title_en = item.get("title_en").and_then(|v| v.as_str()).unwrap_or(id).to_string();
        let keywords = item.get("keywords").and_then(|v| v.as_str()).unwrap_or("");
        let principles_id = json_str_list(item, "principles_id");
        let principles_en = json_str_list(item, "principles_en");
        let verification_id = json_str_list(item, "verification_id");
        let verification_en = json_str_list(item, "verification_en");

        let index_text = format!(
            "{} {} {} {} {}",
            id,
            id.replace('-', " "),
            title_id,
            title_en,
            keywords
        );
        raw_cards.push((
            SkillCard {
                id: id.to_string(),
                source,
                domain,
                title_id,
                title_en,
                principles_id,
                principles_en,
                verification_id,
                verification_en,
                vec: Vec::new(),
            },
            index_text,
        ));
    }

    if raw_cards.is_empty() {
        return (HashMap::new(), Vec::new(), Vec::new(), Vec::new());
    }

    let n_docs = raw_cards.len() as f32;
    let mut df: HashMap<String, usize> = HashMap::new();
    for (_, text) in &raw_cards {
        let (feats, _) = extract_features(text, true);
        for term in feats.keys() {
            *df.entry(term.clone()).or_insert(0) += 1;
        }
    }

    let mut scored: Vec<(String, usize, f32)> = df
        .into_iter()
        .filter(|(term, doc_freq)| {
            term.starts_with("w:") || term.starts_with("b:") || *doc_freq >= 2
        })
        .map(|(term, doc_freq)| {
            let prio = if term.starts_with("w:") {
                (doc_freq as f32) * 3.2 + 50.0
            } else if term.starts_with("b:") {
                (doc_freq as f32) * 2.0 + 25.0
            } else {
                doc_freq as f32
            };
            (term, doc_freq, prio)
        })
        .collect();
    scored.sort_by(|a, b| {
        b.2.partial_cmp(&a.2)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    scored.truncate(MAX_SKILL_VOCAB);

    let mut skill_vocab = HashMap::with_capacity(scored.len());
    let mut skill_vocab_terms = Vec::with_capacity(scored.len());
    let mut skill_idf = Vec::with_capacity(scored.len());
    for (idx, (term, doc_freq, _)) in scored.into_iter().enumerate() {
        let base_idf = ((1.0 + n_docs) / (1.0 + doc_freq as f32)).ln() + 1.0;
        let boost = if term.starts_with("w:") {
            3.0
        } else if term.starts_with("b:") {
            2.3
        } else {
            0.22
        };
        skill_vocab.insert(term.clone(), idx);
        skill_vocab_terms.push(term);
        skill_idf.push(base_idf * boost);
    }

    let mut cards = Vec::with_capacity(raw_cards.len());
    for (mut card, text) in raw_cards {
        card.vec = vectorize_with_coverage(&text, &skill_vocab, &skill_idf, true).0;
        cards.push(card);
    }

    (skill_vocab, skill_vocab_terms, skill_idf, cards)
}

impl LocalMlModel {
    pub fn train_and_save(
        corpus_path: &Path,
        skill_knowledge_path: &Path,
        custom_samples_path: &Path,
        artifact_path: &Path,
    ) -> Result<(Self, TrainMetrics), String> {
        let start = Instant::now();
        let samples = load_corpus(corpus_path, custom_samples_path)?;

        let (domain_cv, archetype_cv, per_domain_cv) = parallel_cross_validate(&samples, 5);

        let (dom_vocab, dom_vocab_terms, dom_idf) =
            build_vocab_and_idf(&samples, true, MAX_DOMAIN_VOCAB);
        let (arch_vocab, arch_vocab_terms, arch_idf) =
            build_vocab_and_idf(&samples, false, MAX_ARCH_VOCAB);
        let (skill_vocab, skill_vocab_terms, skill_idf, skill_cards) =
            load_and_index_skills(skill_knowledge_path);

        let dom_classes: Vec<String> = samples
            .iter()
            .map(|s| s.domain.clone())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let dom_map: HashMap<&str, usize> = dom_classes
            .iter()
            .enumerate()
            .map(|(i, c)| (c.as_str(), i))
            .collect();

        let arch_classes: Vec<String> = samples
            .iter()
            .map(|s| s.archetype.clone())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let arch_map: HashMap<&str, usize> = arch_classes
            .iter()
            .enumerate()
            .map(|(i, c)| (c.as_str(), i))
            .collect();

        let dom_vecs: Vec<Vec<(usize, f32)>> = samples
            .iter()
            .map(|s| vectorize_with_coverage(&s.text, &dom_vocab, &dom_idf, true).0)
            .collect();
        let arch_vecs: Vec<Vec<(usize, f32)>> = samples
            .iter()
            .map(|s| vectorize_with_coverage(&s.text, &arch_vocab, &arch_idf, false).0)
            .collect();

        let dom_labels: Vec<usize> = samples.iter().map(|s| dom_map[s.domain.as_str()]).collect();
        let arch_labels: Vec<usize> = samples
            .iter()
            .map(|s| arch_map[s.archetype.as_str()])
            .collect();

        let (domain_ensemble, archetype_ensemble) = thread::scope(|scope| {
            let h_dom = scope.spawn(|| {
                train_task_ensemble(
                    &dom_vecs,
                    &dom_labels,
                    dom_classes.clone(),
                    dom_vocab.len(),
                    DOMAIN_MLP_HIDDEN,
                    0xDEAD_BEEF_CAFE_0001,
                )
            });
            let h_arch = scope.spawn(|| {
                train_task_ensemble(
                    &arch_vecs,
                    &arch_labels,
                    arch_classes.clone(),
                    arch_vocab.len(),
                    ARCH_MLP_HIDDEN,
                    0xDEAD_BEEF_CAFE_0002,
                )
            });
            (h_dom.join().unwrap(), h_arch.join().unwrap())
        });

        let memory: Vec<MemoryEntry> = samples
            .iter()
            .zip(dom_vecs.into_iter().zip(arch_vecs.into_iter()))
            .map(|(s, (dv, av))| MemoryEntry {
                text: s.text.clone(),
                domain_idx: dom_map[s.domain.as_str()],
                archetype_idx: arch_map[s.archetype.as_str()],
                dom_vec: dv,
                arch_vec: av,
            })
            .collect();

        let total_vocab_size =
            dom_vocab_terms.len() + arch_vocab_terms.len() + skill_vocab_terms.len();
        let trained_skills_count = skill_cards.len();
        let model = Self {
            version: "2.7.0-rust-4model-dynamic-synthesizer-128skills".to_string(),
            dom_vocab,
            dom_vocab_terms,
            dom_idf,
            arch_vocab,
            arch_vocab_terms,
            arch_idf,
            domain_ensemble,
            archetype_ensemble,
            memory,
            skill_vocab,
            skill_vocab_terms,
            skill_idf,
            skill_cards,
        };

        model.save(artifact_path)?;
        let size_bytes = fs::metadata(artifact_path).map(|m| m.len()).unwrap_or(0);
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;

        let metrics = TrainMetrics {
            samples_total: samples.len(),
            trained_skills_count,
            domains_count: dom_classes.len(),
            archetypes_count: arch_classes.len(),
            vocab_size: total_vocab_size,
            mlp_hidden_units: DOMAIN_MLP_HIDDEN,
            epochs_trained: MLP_EPOCHS + LR_EPOCHS,
            domain_cv_accuracy: domain_cv,
            archetype_cv_accuracy: archetype_cv,
            per_domain_cv,
            artifact_path: artifact_path.display().to_string(),
            artifact_size_kb: (size_bytes as f64) / 1024.0,
            train_time_ms: elapsed_ms,
        };
        Ok((model, metrics))
    }

    /// Menyimpan artefak model dalam format biner streaming `PFM2` v22 (termasuk indeks 124 skill .gemini/GEMINI.md).
    pub fn save(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Gagal membuat direktori model: {}", e))?;
        }
        let tmp = path.with_extension("pfbin.tmp");
        {
            let file = File::create(&tmp)
                .map_err(|e| format!("Gagal membuat file sementara model: {}", e))?;
            let mut w = BufWriter::with_capacity(64 * 1024, file);

            w.write_all(b"PFM2")
                .map_err(|e| format!("Gagal menulis header biner: {}", e))?;
            bin_write_u32(&mut w, 22)?; // Format versi 2.2 (dengan Skill Knowledge Bank)
            bin_write_str(&mut w, &self.version)?;

            bin_write_u32(&mut w, self.dom_vocab_terms.len() as u32)?;
            for t in &self.dom_vocab_terms {
                bin_write_str(&mut w, t)?;
            }
            bin_write_f32_q_slice(&mut w, &self.dom_idf)?;

            bin_write_u32(&mut w, self.arch_vocab_terms.len() as u32)?;
            for t in &self.arch_vocab_terms {
                bin_write_str(&mut w, t)?;
            }
            bin_write_f32_q_slice(&mut w, &self.arch_idf)?;

            self.domain_ensemble.write_bin(&mut w)?;
            self.archetype_ensemble.write_bin(&mut w)?;

            bin_write_u32(&mut w, self.memory.len() as u32)?;
            for m in &self.memory {
                bin_write_str(&mut w, &m.text)?;
                bin_write_u16(&mut w, m.domain_idx as u16)?;
                bin_write_u16(&mut w, m.archetype_idx as u16)?;
                bin_write_sparse_vec(&mut w, &m.dom_vec)?;
                bin_write_sparse_vec(&mut w, &m.arch_vec)?;
            }

            // Bank Pengetahuan Skill Terlatih (.gemini + GEMINI.md)
            bin_write_u32(&mut w, self.skill_vocab_terms.len() as u32)?;
            for t in &self.skill_vocab_terms {
                bin_write_str(&mut w, t)?;
            }
            bin_write_f32_q_slice(&mut w, &self.skill_idf)?;

            bin_write_u32(&mut w, self.skill_cards.len() as u32)?;
            for c in &self.skill_cards {
                bin_write_str(&mut w, &c.id)?;
                bin_write_str(&mut w, &c.source)?;
                bin_write_str(&mut w, &c.domain)?;
                bin_write_str(&mut w, &c.title_id)?;
                bin_write_str(&mut w, &c.title_en)?;
                bin_write_str_vec(&mut w, &c.principles_id)?;
                bin_write_str_vec(&mut w, &c.principles_en)?;
                bin_write_str_vec(&mut w, &c.verification_id)?;
                bin_write_str_vec(&mut w, &c.verification_en)?;
                bin_write_sparse_vec(&mut w, &c.vec)?;
            }
            w.flush().map_err(|e| format!("Gagal flush artefak model: {}", e))?;
        }
        fs::rename(&tmp, path)
            .map_err(|e| format!("Gagal memindahkan artefak model: {}", e))?;
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let file = File::open(path)
            .map_err(|e| format!("Gagal membuka artefak '{}': {}", path.display(), e))?;
        let mut r = BufReader::with_capacity(64 * 1024, file);

        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)
            .map_err(|e| format!("Header artefak terpotong: {}", e))?;
        if &magic != b"PFM2" {
            return Err("Header magic artefak tidak cocok (bukan PFM2)".to_string());
        }
        let fmt_ver = bin_read_u32(&mut r)?;
        if fmt_ver != 22 {
            return Err(format!("Versi biner {} tidak kompatibel (butuh 22)", fmt_ver));
        }
        let version = bin_read_str(&mut r)?;

        let load_vocab = |reader: &mut BufReader<File>,
                          allow_empty: bool|
         -> Result<(HashMap<String, usize>, Vec<String>, Vec<f32>), String> {
            let n = bin_read_u32(reader)? as usize;
            if (!allow_empty && n == 0) || n > 100_000 {
                return Err("Ukuran kosakata biner tidak valid".to_string());
            }
            let mut terms = Vec::with_capacity(n);
            let mut map = HashMap::with_capacity(n);
            for i in 0..n {
                let s = bin_read_str(reader)?;
                map.insert(s.clone(), i);
                terms.push(s);
            }
            let idf = bin_read_f32_q_vec(reader, n)?;
            Ok((map, terms, idf))
        };

        let (dom_vocab, dom_vocab_terms, dom_idf) = load_vocab(&mut r, false)?;
        let (arch_vocab, arch_vocab_terms, arch_idf) = load_vocab(&mut r, false)?;

        let domain_ensemble = TaskEnsemble::read_bin(&mut r, dom_vocab_terms.len())?;
        let archetype_ensemble = TaskEnsemble::read_bin(&mut r, arch_vocab_terms.len())?;

        let mem_len = bin_read_u32(&mut r)? as usize;
        if mem_len > 100_000 {
            return Err("Jumlah entri memori k-NN melebihi batas aman".to_string());
        }
        let mut memory = Vec::with_capacity(mem_len);
        for _ in 0..mem_len {
            let text = bin_read_str(&mut r)?;
            let domain_idx = bin_read_u16(&mut r)? as usize;
            let archetype_idx = bin_read_u16(&mut r)? as usize;
            let dom_vec = bin_read_sparse_vec(&mut r, dom_vocab_terms.len())?;
            let arch_vec = bin_read_sparse_vec(&mut r, arch_vocab_terms.len())?;
            memory.push(MemoryEntry {
                text,
                domain_idx,
                archetype_idx,
                dom_vec,
                arch_vec,
            });
        }

        let (skill_vocab, skill_vocab_terms, skill_idf) = load_vocab(&mut r, true)?;
        let skill_len = bin_read_u32(&mut r)? as usize;
        if skill_len > 10_000 {
            return Err("Jumlah skill card biner melebihi batas aman".to_string());
        }
        let mut skill_cards = Vec::with_capacity(skill_len);
        for _ in 0..skill_len {
            let id = bin_read_str(&mut r)?;
            let source = bin_read_str(&mut r)?;
            let domain = bin_read_str(&mut r)?;
            let title_id = bin_read_str(&mut r)?;
            let title_en = bin_read_str(&mut r)?;
            let principles_id = bin_read_str_vec(&mut r)?;
            let principles_en = bin_read_str_vec(&mut r)?;
            let verification_id = bin_read_str_vec(&mut r)?;
            let verification_en = bin_read_str_vec(&mut r)?;
            let vec = bin_read_sparse_vec(&mut r, skill_vocab_terms.len())?;
            skill_cards.push(SkillCard {
                id,
                source,
                domain,
                title_id,
                title_en,
                principles_id,
                principles_en,
                verification_id,
                verification_en,
                vec,
            });
        }

        Ok(Self {
            version,
            dom_vocab,
            dom_vocab_terms,
            dom_idf,
            arch_vocab,
            arch_vocab_terms,
            arch_idf,
            domain_ensemble,
            archetype_ensemble,
            memory,
            skill_vocab,
            skill_vocab_terms,
            skill_idf,
            skill_cards,
        })
    }

    pub fn load_or_train(
        corpus_path: &Path,
        skill_knowledge_path: &Path,
        custom_samples_path: &Path,
        artifact_path: &Path,
    ) -> Result<Self, String> {
        if artifact_path.exists() {
            if let Ok(model) = Self::load(artifact_path) {
                return Ok(model);
            }
        }
        let (model, _) =
            Self::train_and_save(corpus_path, skill_knowledge_path, custom_samples_path, artifact_path)?;
        Ok(model)
    }

    pub fn vocab_total(&self) -> usize {
        self.dom_vocab_terms.len() + self.arch_vocab_terms.len() + self.skill_vocab_terms.len()
    }

    pub fn trained_skills_count(&self) -> usize {
        self.skill_cards.len()
    }

    fn match_skills(
        &self,
        text: &str,
        predicted_domain: &str,
        lang: &str,
        is_ood: bool,
    ) -> Vec<MatchedSkill> {
        if is_ood || self.skill_cards.is_empty() || self.skill_vocab.is_empty() {
            return Vec::new();
        }

        let (q_vec, q_matched, _) =
            vectorize_with_coverage(text, &self.skill_vocab, &self.skill_idf, true);
        let lower = text.to_lowercase();
        let is_non_skill_domain = matches!(
            predicted_domain,
            "culinary_lifestyle"
                | "business_marketing"
                | "career_productivity"
                | "education_learning"
                | "hardware_iot_embedded"
                | "science_math_research"
        );

        let mut scored: Vec<(usize, f32)> = Vec::new();
        for (idx, card) in self.skill_cards.iter().enumerate() {
            let raw_sim = sparse_cosine(&q_vec, &card.vec);
            let id_space = card.id.replace('-', " ");
            let exact_hit = lower.contains(&card.id)
                || (id_space.len() >= 6 && lower.contains(&id_space))
                || (card.id.starts_with("gemini-md") && lower.contains("gemini.md"));

            if !exact_hit {
                if is_non_skill_domain {
                    if raw_sim < 0.34 || q_matched < 2 {
                        continue;
                    }
                } else if q_matched == 0 {
                    continue;
                } else {
                    let dom_match = card.domain == predicted_domain;
                    if !(raw_sim >= 0.165 || (dom_match && raw_sim >= 0.115)) {
                        continue;
                    }
                }
            }

            let dom_bonus = if card.domain == predicted_domain { 0.045 } else { 0.0 };
            let exact_bonus = if exact_hit { 0.35 } else { 0.0 };
            let final_score = (raw_sim + dom_bonus + exact_bonus).min(0.99);
            scored.push((idx, final_score));
        }

        scored.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let is_en = lang == "en";
        scored
            .into_iter()
            .take(3)
            .map(|(idx, sc)| {
                let c = &self.skill_cards[idx];
                MatchedSkill {
                    id: c.id.clone(),
                    source: c.source.clone(),
                    domain: c.domain.clone(),
                    title: if is_en {
                        c.title_en.clone()
                    } else {
                        c.title_id.clone()
                    },
                    score: sc as f64,
                    principles: if is_en {
                        c.principles_en.clone()
                    } else {
                        c.principles_id.clone()
                    },
                    verification: if is_en {
                        c.verification_en.clone()
                    } else {
                        c.verification_id.clone()
                    },
                }
            })
            .collect()
    }

    pub fn classify(&self, text: &str, lang: &str) -> ClassificationResult {
        let (dom_vec, dom_matched, dom_total) =
            vectorize_with_coverage(text, &self.dom_vocab, &self.dom_idf, true);
        let (arch_vec, arch_matched, arch_total) =
            vectorize_with_coverage(text, &self.arch_vocab, &self.arch_idf, false);

        let dom_coverage = if dom_total == 0 {
            0.0_f32
        } else {
            ((dom_matched as f32) / (dom_total as f32)).clamp(0.0, 1.0)
        };
        let arch_coverage = if arch_total == 0 {
            0.0_f32
        } else {
            ((arch_matched as f32) / (arch_total as f32)).clamp(0.0, 1.0)
        };

        let dom_cov_scale = dom_coverage.sqrt().clamp(0.15, 1.0);
        let arch_cov_scale = arch_coverage.sqrt().clamp(0.30, 1.0);

        let n_dom = self.domain_ensemble.classes.len();
        let n_arch = self.archetype_ensemble.classes.len();

        let (knn_d, raw_dom_sim, top_match_indices) =
            knn_vote_single(&dom_vec, &self.memory, n_dom, true);
        let (knn_a, _, _) = knn_vote_single(&arch_vec, &self.memory, n_arch, false);

        let (dom_probs, votes, lr_dom_top) =
            self.domain_ensemble
                .predict_with_breakdown(&dom_vec, &knn_d, dom_cov_scale);
        let (arch_probs, _, _) =
            self.archetype_ensemble
                .predict_with_breakdown(&arch_vec, &knn_a, arch_cov_scale);

        let mut entropy = 0.0_f64;
        for (_, p) in &dom_probs {
            let pf = *p as f64;
            if pf > 1e-9 {
                entropy -= pf * pf.ln();
            }
        }
        let max_ent = (n_dom.max(2) as f64).ln();
        let norm_entropy = (entropy / max_ent).clamp(0.0, 1.0);

        let (raw_best_dom, raw_dom_conf) = dom_probs
            .first()
            .map(|(d, p)| (d.clone(), *p as f64))
            .unwrap_or_else(|| ("adaptive_general".to_string(), 0.0));
        let second_dom_conf = dom_probs.get(1).map(|x| x.1 as f64).unwrap_or(0.0);
        let margin = raw_dom_conf - second_dom_conf;

        let (mut best_arch, arch_conf) = arch_probs
            .first()
            .map(|(a, p)| (a.clone(), *p as f64))
            .unwrap_or_else(|| ("build_create".to_string(), 0.5));

        // Kemiripan efektif memperhitungkan cakupan kosakata agar 1 kata acak tak menipu OOD!
        let effective_sim = (raw_dom_sim * dom_coverage.sqrt()) as f64;
        let dom_cov_f64 = dom_coverage as f64;
        let lr_top_f64 = lr_dom_top as f64;

        // 4-Sinyal OOD Detector:
        let (is_ood, ood_reason) = if dom_matched == 0 || dom_vec.is_empty() {
            (
                true,
                Some("Tidak ada kata kunci domain latih yang cocok (cakupan 0%); mengaktifkan sintesis peran spesialis Zero-Shot OOD langsung dari topik prompt.".to_string()),
            )
        } else if dom_cov_f64 < 0.34 && effective_sim < 0.22 {
            (
                true,
                Some(format!(
                    "Cakupan kosakata domain rendah ({:.0}%, sim efektif {:.3}); beralih ke mode Zero-Shot OOD Adaptif agar peran AI tetap akurat.",
                    dom_cov_f64 * 100.0,
                    effective_sim
                )),
            )
        } else if effective_sim < 0.115 && lr_top_f64 < 0.45 {
            (
                true,
                Some(format!(
                    "Kemiripan semantik efektif rendah ({:.3}, LR {:.0}%); beralih ke mode Adaptive Generalist.",
                    effective_sim,
                    lr_top_f64 * 100.0
                )),
            )
        } else if (norm_entropy > 0.85 && margin < 0.07 && raw_dom_conf < 0.32)
            || (raw_dom_conf < 0.28 && lr_top_f64 < 0.38)
        {
            (
                true,
                Some(format!(
                    "Keyakinan ensemble rendah ({:.1}%, entropi {:.2}, margin {:.2}); menggunakan peran spesialis dinamis lintas-bidang.",
                    raw_dom_conf * 100.0, norm_entropy, margin
                )),
            )
        } else {
            (false, None)
        };

        let dynamic_topic_focus = extract_salient_keyphrases(text);

        if is_ood && arch_conf < 0.38 {
            best_arch = fallback_archetype_from_verbs(text);
        }

        let (final_domain, final_label, final_conf) = if is_ood {
            (
                "adaptive_general".to_string(),
                domain_label("adaptive_general", lang).to_string(),
                (1.0 - norm_entropy * 0.35).clamp(0.50, 0.88),
            )
        } else {
            (
                raw_best_dom.clone(),
                domain_label(&raw_best_dom, lang).to_string(),
                raw_dom_conf,
            )
        };

        let top_domains: Vec<DomainScore> = dom_probs
            .into_iter()
            .take(3)
            .map(|(dom, conf)| DomainScore {
                label: domain_label(&dom, lang).to_string(),
                domain: dom,
                confidence: conf as f64,
            })
            .collect();

        let nearest_patterns: Vec<NearestPattern> = top_match_indices
            .into_iter()
            .filter(|&(_, sim)| (sim * dom_coverage.sqrt()) > 0.04)
            .filter_map(|(idx, sim)| {
                let entry = self.memory.get(idx)?;
                Some(NearestPattern {
                    text: entry.text.clone(),
                    domain: self
                        .domain_ensemble
                        .classes
                        .get(entry.domain_idx)
                        .cloned()
                        .unwrap_or_default(),
                    archetype: self
                        .archetype_ensemble
                        .classes
                        .get(entry.archetype_idx)
                        .cloned()
                        .unwrap_or_default(),
                    similarity: (sim * dom_coverage.sqrt()) as f64,
                })
            })
            .collect();

        let matched_skills = self.match_skills(text, &final_domain, lang, is_ood);

        ClassificationResult {
            domain: final_domain,
            domain_label: final_label,
            domain_confidence: final_conf,
            top_domains,
            archetype_label: archetype_label(&best_arch, lang).to_string(),
            archetype: best_arch,
            archetype_confidence: arch_conf,
            similarity_score: effective_sim,
            is_ood,
            ood_reason,
            dynamic_topic_focus,
            ensemble_votes: votes,
            nearest_patterns,
            matched_skills,
        }
    }
}

fn fallback_archetype_from_verbs(text: &str) -> String {
    let lower = text.to_lowercase();
    if ["jelaskan", "apa itu", "bagaimana cara", "explain", "how does", "tutorial", "panduan"]
        .iter()
        .any(|k| lower.contains(k))
    {
        return "explain_guide".to_string();
    }
    if ["strategi", "ide", "rencana", "brainstorm", "plan", "roadmap"]
        .iter()
        .any(|k| lower.contains(k))
    {
        return "brainstorm_strategy".to_string();
    }
    if ["perbaiki", "kenapa", "masalah", "gagal", "error", "fix", "troubleshoot"]
        .iter()
        .any(|k| lower.contains(k))
    {
        return "debug_fix".to_string();
    }
    if ["bandingkan", "analisis", "evaluasi", "review", "audit", "compare", "analyze"]
        .iter()
        .any(|k| lower.contains(k))
    {
        return "analyze_audit".to_string();
    }
    if ["ringkas", "terjemahkan", "konversi", "format", "convert", "translate", "summarize"]
        .iter()
        .any(|k| lower.contains(k))
    {
        return "transform_format".to_string();
    }
    if ["optimalkan", "tingkatkan", "percepat", "hemat", "optimize", "improve"]
        .iter()
        .any(|k| lower.contains(k))
    {
        return "optimize_scale".to_string();
    }
    if ["ubah", "rapikan", "revisi", "rewrite", "adapt", "refactor"]
        .iter()
        .any(|k| lower.contains(k))
    {
        return "modify_refactor".to_string();
    }
    "build_create".to_string()
}

// --- Helper I/O biner streaming (little-endian, tervalidasi batas ukuran, zero-allocation AST) ---

fn bin_write_u16<W: Write>(w: &mut W, v: u16) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(|e| format!("IO write u16: {}", e))
}

fn bin_write_i16<W: Write>(w: &mut W, v: i16) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(|e| format!("IO write i16: {}", e))
}

fn bin_write_u32<W: Write>(w: &mut W, v: u32) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(|e| format!("IO write u32: {}", e))
}

fn bin_write_str<W: Write>(w: &mut W, s: &str) -> Result<(), String> {
    let bytes = s.as_bytes();
    bin_write_u32(w, bytes.len() as u32)?;
    w.write_all(bytes).map_err(|e| format!("IO write str: {}", e))
}

fn bin_write_str_vec<W: Write>(w: &mut W, items: &[String]) -> Result<(), String> {
    bin_write_u16(w, items.len().min(1024) as u16)?;
    for s in items.iter().take(1024) {
        bin_write_str(w, s)?;
    }
    Ok(())
}

fn bin_write_f32_q_slice<W: Write>(w: &mut W, vals: &[f32]) -> Result<(), String> {
    bin_write_u32(w, vals.len() as u32)?;
    for &v in vals {
        let q = (v * QUANT_SCALE).round().clamp(-32767.0, 32767.0) as i16;
        bin_write_i16(w, q)?;
    }
    Ok(())
}

fn bin_write_sparse_mat<W: Write>(w: &mut W, mat: &[Vec<f32>], min_q: i16) -> Result<(), String> {
    bin_write_u32(w, mat.len() as u32)?;
    for row in mat {
        let mut pairs: Vec<(u16, i16)> = Vec::new();
        for (col, &v) in row.iter().enumerate() {
            let q = (v * QUANT_SCALE).round().clamp(-32767.0, 32767.0) as i16;
            if q.abs() >= min_q {
                pairs.push((col as u16, q));
            }
        }
        bin_write_u32(w, pairs.len() as u32)?;
        for (col, q) in pairs {
            bin_write_u16(w, col)?;
            bin_write_i16(w, q)?;
        }
    }
    Ok(())
}

fn bin_write_sparse_vec<W: Write>(w: &mut W, vec: &[(usize, f32)]) -> Result<(), String> {
    bin_write_u16(w, vec.len().min(65535) as u16)?;
    for &(fi, v) in vec.iter().take(65535) {
        let q = (v * QUANT_SCALE).round().clamp(-32767.0, 32767.0) as i16;
        bin_write_u16(w, fi as u16)?;
        bin_write_i16(w, q)?;
    }
    Ok(())
}

fn bin_read_u16<R: Read>(r: &mut R) -> Result<u16, String> {
    let mut buf = [0u8; 2];
    r.read_exact(&mut buf).map_err(|e| format!("IO read u16: {}", e))?;
    Ok(u16::from_le_bytes(buf))
}

fn bin_read_i16<R: Read>(r: &mut R) -> Result<i16, String> {
    let mut buf = [0u8; 2];
    r.read_exact(&mut buf).map_err(|e| format!("IO read i16: {}", e))?;
    Ok(i16::from_le_bytes(buf))
}

fn bin_read_u32<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf).map_err(|e| format!("IO read u32: {}", e))?;
    Ok(u32::from_le_bytes(buf))
}

fn bin_read_str<R: Read>(r: &mut R) -> Result<String, String> {
    let len = bin_read_u32(r)? as usize;
    if len > 65_536 {
        return Err("String artefak biner melebihi batas aman 64 KiB".to_string());
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf).map_err(|e| format!("IO read str: {}", e))?;
    String::from_utf8(buf).map_err(|e| format!("UTF-8 tidak valid pada artefak: {}", e))
}

fn bin_read_str_vec<R: Read>(r: &mut R) -> Result<Vec<String>, String> {
    let len = bin_read_u16(r)? as usize;
    if len > 1024 {
        return Err("Jumlah item string vec melebihi batas aman".to_string());
    }
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        out.push(bin_read_str(r)?);
    }
    Ok(out)
}

fn bin_read_f32_q_vec<R: Read>(r: &mut R, expected: usize) -> Result<Vec<f32>, String> {
    let len = bin_read_u32(r)? as usize;
    if len != expected {
        return Err(format!("Panjang vektor {} != ekspektasi {}", len, expected));
    }
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let q = bin_read_i16(r)?;
        out.push((q as f32) / QUANT_SCALE);
    }
    Ok(out)
}

fn bin_read_sparse_mat<R: Read>(
    r: &mut R,
    expected_rows: usize,
    vocab_size: usize,
) -> Result<Vec<Vec<f32>>, String> {
    let n_rows = bin_read_u32(r)? as usize;
    if n_rows != expected_rows {
        return Err("Jumlah baris matriks sparse tidak cocok".to_string());
    }
    let mut mat = Vec::with_capacity(n_rows);
    for _ in 0..n_rows {
        let nnz = bin_read_u32(r)? as usize;
        if nnz > vocab_size {
            return Err("Jumlah entri sparse melebihi ukuran kosakata".to_string());
        }
        let mut row = vec![0.0_f32; vocab_size];
        for _ in 0..nnz {
            let col = bin_read_u16(r)? as usize;
            let q = bin_read_i16(r)?;
            if col < vocab_size {
                row[col] = (q as f32) / QUANT_SCALE;
            }
        }
        mat.push(row);
    }
    Ok(mat)
}

fn bin_read_sparse_vec<R: Read>(r: &mut R, vocab_size: usize) -> Result<Vec<(usize, f32)>, String> {
    let len = bin_read_u16(r)? as usize;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let col = bin_read_u16(r)? as usize;
        let q = bin_read_i16(r)?;
        if col < vocab_size {
            out.push((col, (q as f32) / QUANT_SCALE));
        }
    }
    Ok(out)
}
