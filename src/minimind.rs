//! Mesin Transformer Generatif `MiniMind-ID` 100% Rust Murni (`std` only, nol dependensi eksternal).
//!
//! Menerjemahkan arsitektur `jingyaogong/minimind` (`model_minimind.py`, `train_tokenizer.py`,
//! `train_pretrain.py`, `train_full_sft.py`) langsung ke dalam Rust murni berkinerja tinggi:
//! - **Byte-Level BPE Tokenizer Bahasa Indonesia** (`<|endoftext|>`, `<|im_start|>`, `<|im_end|>`, `<think>`, `</think>` + 256 byte dasar + subword merges).
//! - **Arsitektur MiniMind-3 Causal LM**: `RMSNorm`, `RoPE` (`rotate_half`), `Grouped-Query Attention (GQA)`
//!   dengan `q_norm` & `k_norm` per-head, `SwiGLU FeedForward`, dan *Tied Word Embeddings*.
//! - **Pelatihan Multi-Thread Analitik Penuh di CPU (`std::thread::scope`)**: turunan gradien eksak
//!   (*exact backpropagation*), *loss masking* `-100` khusus SFT asisten, *gradient clipping*, `AdamW`,
//!   serta jadwal *Cosine Annealing LR*.
//! - **Inferensi Cepat Ber-KV-Cache**: sampling *top-p / top-k / temperature / repetition penalty*
//!   dengan ekstraksi otomatis blok `<think>...</think>` dan isi Bahasa Indonesia.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::thread;
use std::time::Instant;

use crate::json::parse_json;

pub const PAD_TOKEN_ID: usize = 0; // <|endoftext|>
pub const BOS_TOKEN_ID: usize = 1; // <|im_start|>
pub const EOS_TOKEN_ID: usize = 2; // <|im_end|>
pub const THINK_OPEN_ID: usize = 3; // <think>
pub const THINK_CLOSE_ID: usize = 4; // </think>
pub const BYTE_OFFSET: usize = 5;
pub const SPECIAL_COUNT: usize = 5;
pub const DEFAULT_SYSTEM_PROMPT_ID: &str = "Kamu adalah MiniMind-ID, arsitek prompt Bahasa Indonesia yang berpikir mendalam 5 tahap sebelum menyusun prompt terstruktur yang akurat mengikuti kalimat pengguna.";

const SPECIAL_LITERALS: [(&str, usize); 5] = [
    ("<|endoftext|>", PAD_TOKEN_ID),
    ("<|im_start|>", BOS_TOKEN_ID),
    ("<|im_end|>", EOS_TOKEN_ID),
    ("<think>", THINK_OPEN_ID),
    ("</think>", THINK_CLOSE_ID),
];

#[derive(Debug, Clone)]
pub struct MiniMindConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub max_seq_len: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
}

impl Default for MiniMindConfig {
    fn default() -> Self {
        let hidden_size = 128;
        let num_attention_heads = 4;
        Self {
            vocab_size: 1536,
            hidden_size,
            num_hidden_layers: 4,
            num_attention_heads,
            num_key_value_heads: 2,
            head_dim: hidden_size / num_attention_heads,
            intermediate_size: 352,
            max_seq_len: 672,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct MiniMindTrainReport {
    pub vocab_size: usize,
    pub merges_learned: usize,
    pub param_count: usize,
    pub pretrain_samples: usize,
    pub sft_samples: usize,
    pub pretrain_initial_loss: f32,
    pub pretrain_final_loss: f32,
    pub sft_initial_loss: f32,
    pub sft_final_loss: f32,
    pub artifact_size_kb: f64,
    pub elapsed_sec: f64,
}

#[derive(Debug, Clone)]
pub struct MiniMindGeneration {
    pub thinking: String,
    pub content: String,
    pub generated_tokens: usize,
    pub elapsed_ms: f64,
}

// ============================================================================
// 1. BYTE-LEVEL BPE TOKENIZER BAHASA INDONESIA
// ============================================================================

#[derive(Debug, Clone)]
pub struct MiniMindTokenizer {
    pub vocab_size: usize,
    pub merges: Vec<(u16, u16)>,
    merge_rank: HashMap<(u16, u16), usize>,
    token_bytes: Vec<Vec<u8>>,
}

impl MiniMindTokenizer {
    pub fn train_from_texts(texts: &[String], target_vocab_size: usize) -> Self {
        let base_vocab = SPECIAL_COUNT + 256;
        let vocab_size = target_vocab_size.max(base_vocab);
        let num_merges = vocab_size - base_vocab;

        let mut token_bytes: Vec<Vec<u8>> = Vec::with_capacity(vocab_size);
        for (lit, _) in SPECIAL_LITERALS {
            token_bytes.push(lit.as_bytes().to_vec());
        }
        for b in 0u8..=255u8 {
            token_bytes.push(vec![b]);
        }

        // Kumpulkan frekuensi chunk kata (termasuk spasi depan ala ByteLevel BPE) agar cepat & akurat.
        let mut word_freqs: HashMap<Vec<u16>, usize> = HashMap::new();
        for text in texts {
            for piece in split_preserving_words(text) {
                if piece.is_empty() || piece.len() > 64 {
                    continue;
                }
                let ids: Vec<u16> = piece
                    .as_bytes()
                    .iter()
                    .map(|&b| (BYTE_OFFSET + b as usize) as u16)
                    .collect();
                *word_freqs.entry(ids).or_insert(0) += 1;
            }
        }

        let mut words: Vec<(Vec<u16>, usize)> = word_freqs.into_iter().collect();
        let mut merges: Vec<(u16, u16)> = Vec::with_capacity(num_merges);
        let mut merge_rank: HashMap<(u16, u16), usize> = HashMap::with_capacity(num_merges);

        for m_idx in 0..num_merges {
            let mut pair_counts: HashMap<(u16, u16), usize> = HashMap::new();
            for (seq, freq) in &words {
                if seq.len() < 2 {
                    continue;
                }
                for w in seq.windows(2) {
                    *pair_counts.entry((w[0], w[1])).or_insert(0) += *freq;
                }
            }
            let Some((&best_pair, &best_cnt)) = pair_counts
                .iter()
                .max_by(|(p1, c1), (p2, c2)| c1.cmp(c2).then_with(|| p2.cmp(p1)))
            else {
                break;
            };
            if best_cnt < 2 {
                break;
            }

            let new_id = (base_vocab + m_idx) as u16;
            let mut combined = token_bytes[best_pair.0 as usize].clone();
            combined.extend_from_slice(&token_bytes[best_pair.1 as usize]);
            token_bytes.push(combined);
            merges.push(best_pair);
            merge_rank.insert(best_pair, m_idx);

            for (seq, _) in &mut words {
                if seq.len() < 2 {
                    continue;
                }
                let mut i = 0usize;
                let mut out: Vec<u16> = Vec::with_capacity(seq.len());
                while i < seq.len() {
                    if i + 1 < seq.len() && seq[i] == best_pair.0 && seq[i + 1] == best_pair.1 {
                        out.push(new_id);
                        i += 2;
                    } else {
                        out.push(seq[i]);
                        i += 1;
                    }
                }
                *seq = out;
            }
        }

        let final_vocab = token_bytes.len();
        Self {
            vocab_size: final_vocab,
            merges,
            merge_rank,
            token_bytes,
        }
    }

    pub fn from_merges(merges: Vec<(u16, u16)>) -> Self {
        let base_vocab = SPECIAL_COUNT + 256;
        let mut token_bytes: Vec<Vec<u8>> = Vec::with_capacity(base_vocab + merges.len());
        for (lit, _) in SPECIAL_LITERALS {
            token_bytes.push(lit.as_bytes().to_vec());
        }
        for b in 0u8..=255u8 {
            token_bytes.push(vec![b]);
        }
        let mut merge_rank = HashMap::with_capacity(merges.len());
        for (idx, &(a, b)) in merges.iter().enumerate() {
            let mut combined = token_bytes[a as usize].clone();
            combined.extend_from_slice(&token_bytes[b as usize]);
            token_bytes.push(combined);
            merge_rank.insert((a, b), idx);
        }
        let vocab_size = token_bytes.len();
        Self {
            vocab_size,
            merges,
            merge_rank,
            token_bytes,
        }
    }

    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            // Cari kemunculan paling awal dari salah satu special token.
            let mut earliest: Option<(usize, &str, usize)> = None;
            for (lit, tid) in SPECIAL_LITERALS {
                if let Some(pos) = rest.find(lit) {
                    if earliest.map(|(ep, _, _)| pos < ep).unwrap_or(true) {
                        earliest = Some((pos, lit, tid));
                    }
                }
            }

            if let Some((pos, lit, tid)) = earliest {
                if pos > 0 {
                    self.encode_plain_segment(&rest[..pos], &mut out);
                }
                out.push(tid);
                rest = &rest[pos + lit.len()..];
            } else {
                self.encode_plain_segment(rest, &mut out);
                break;
            }
        }
        out
    }

    fn encode_plain_segment(&self, seg: &str, out: &mut Vec<usize>) {
        let base_vocab = SPECIAL_COUNT + 256;
        for piece in split_preserving_words(seg) {
            if piece.is_empty() {
                continue;
            }
            let mut ids: Vec<u16> = piece
                .as_bytes()
                .iter()
                .map(|&b| (BYTE_OFFSET + b as usize) as u16)
                .collect();

            while ids.len() >= 2 {
                let mut best: Option<(usize, usize)> = None; // (rank, pos)
                for i in 0..ids.len() - 1 {
                    let pair = (ids[i], ids[i + 1]);
                    if let Some(&rank) = self.merge_rank.get(&pair) {
                        if best.map(|(br, _)| rank < br).unwrap_or(true) {
                            best = Some((rank, i));
                        }
                    }
                }
                let Some((rank, pos)) = best else {
                    break;
                };
                let new_id = (base_vocab + rank) as u16;
                let pair = (ids[pos], ids[pos + 1]);
                let mut next_ids = Vec::with_capacity(ids.len() - 1);
                let mut i = 0;
                while i < ids.len() {
                    if i + 1 < ids.len() && ids[i] == pair.0 && ids[i + 1] == pair.1 {
                        next_ids.push(new_id);
                        i += 2;
                    } else {
                        next_ids.push(ids[i]);
                        i += 1;
                    }
                }
                ids = next_ids;
            }

            for id in ids {
                out.push(id as usize);
            }
        }
    }

    pub fn decode(&self, ids: &[usize], skip_special: bool) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 3);
        for &id in ids {
            if skip_special && (id == PAD_TOKEN_ID || id == BOS_TOKEN_ID || id == EOS_TOKEN_ID) {
                continue;
            }
            if let Some(b) = self.token_bytes.get(id) {
                bytes.extend_from_slice(b);
            }
        }
        String::from_utf8_lossy(&bytes).to_string()
    }

    pub fn format_chat(&self, system_msg: &str, user_msg: &str, open_thinking: bool) -> String {
        let mut s = String::with_capacity(system_msg.len() + user_msg.len() + 96);
        if !system_msg.trim().is_empty() {
            s.push_str("<|im_start|>system\n");
            s.push_str(system_msg.trim());
            s.push_str("<|im_end|>\n");
        }
        s.push_str("<|im_start|>user\n");
        s.push_str(user_msg.trim());
        s.push_str("<|im_end|>\n<|im_start|>assistant\n");
        if open_thinking {
            s.push_str("<think>\n");
        } else {
            s.push_str("<think>\n\n</think>\n\n");
        }
        s
    }
}

fn split_preserving_words(text: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let bytes = text.as_bytes();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\n' || b == b'\r' {
            if start < i {
                parts.push(&text[start..i]);
            }
            parts.push(&text[i..i + 1]);
            i += 1;
            start = i;
        } else if b == b' ' && i > start {
            parts.push(&text[start..i]);
            start = i;
            i += 1;
        } else {
            i += 1;
        }
    }
    if start < bytes.len() {
        parts.push(&text[start..]);
    }
    parts
}

// ============================================================================
// 2. STRUKTUR PARAMETER & GRADIEN MINIMIND-3 TRANSFORMER
// ============================================================================

#[derive(Debug, Clone)]
pub struct LayerWeights {
    pub input_ln: Vec<f32>,    // [D]
    pub q_proj: Vec<f32>,      // [H*hd, D]
    pub k_proj: Vec<f32>,      // [KV*hd, D]
    pub v_proj: Vec<f32>,      // [KV*hd, D]
    pub o_proj: Vec<f32>,      // [D, H*hd]
    pub q_norm: Vec<f32>,      // [hd]
    pub k_norm: Vec<f32>,      // [hd]
    pub post_ln: Vec<f32>,     // [D]
    pub gate_proj: Vec<f32>,   // [I, D]
    pub up_proj: Vec<f32>,     // [I, D]
    pub down_proj: Vec<f32>,   // [D, I]
}

impl LayerWeights {
    fn zeros(cfg: &MiniMindConfig) -> Self {
        let d = cfg.hidden_size;
        let qd = cfg.num_attention_heads * cfg.head_dim;
        let kvd = cfg.num_key_value_heads * cfg.head_dim;
        let hd = cfg.head_dim;
        let inter = cfg.intermediate_size;
        Self {
            input_ln: vec![0.0; d],
            q_proj: vec![0.0; qd * d],
            k_proj: vec![0.0; kvd * d],
            v_proj: vec![0.0; kvd * d],
            o_proj: vec![0.0; d * qd],
            q_norm: vec![0.0; hd],
            k_norm: vec![0.0; hd],
            post_ln: vec![0.0; d],
            gate_proj: vec![0.0; inter * d],
            up_proj: vec![0.0; inter * d],
            down_proj: vec![0.0; d * inter],
        }
    }

    fn init_random(cfg: &MiniMindConfig, rng: &mut XorShift64) -> Self {
        let d = cfg.hidden_size;
        let qd = cfg.num_attention_heads * cfg.head_dim;
        let kvd = cfg.num_key_value_heads * cfg.head_dim;
        let hd = cfg.head_dim;
        let inter = cfg.intermediate_size;
        let std_d = (1.0 / (d as f32)).sqrt() * 0.8;
        let std_o = (1.0 / ((qd * cfg.num_hidden_layers) as f32)).sqrt() * 0.8;
        let std_down = (1.0 / ((inter * cfg.num_hidden_layers) as f32)).sqrt() * 0.8;

        Self {
            input_ln: vec![1.0; d],
            q_proj: rng.normal_vec(qd * d, std_d),
            k_proj: rng.normal_vec(kvd * d, std_d),
            v_proj: rng.normal_vec(kvd * d, std_d),
            o_proj: rng.normal_vec(d * qd, std_o),
            q_norm: vec![1.0; hd],
            k_norm: vec![1.0; hd],
            post_ln: vec![1.0; d],
            gate_proj: rng.normal_vec(inter * d, std_d),
            up_proj: rng.normal_vec(inter * d, std_d),
            down_proj: rng.normal_vec(d * inter, std_down),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ModelParams {
    pub embed_tokens: Vec<f32>, // [V, D] (tied dengan lm_head)
    pub layers: Vec<LayerWeights>,
    pub final_ln: Vec<f32>,     // [D]
}

impl ModelParams {
    pub fn zeros(cfg: &MiniMindConfig) -> Self {
        Self {
            embed_tokens: vec![0.0; cfg.vocab_size * cfg.hidden_size],
            layers: (0..cfg.num_hidden_layers)
                .map(|_| LayerWeights::zeros(cfg))
                .collect(),
            final_ln: vec![0.0; cfg.hidden_size],
        }
    }

    pub fn init_random(cfg: &MiniMindConfig, seed: u64) -> Self {
        let mut rng = XorShift64::new(seed);
        let std_emb = 0.02;
        Self {
            embed_tokens: rng.normal_vec(cfg.vocab_size * cfg.hidden_size, std_emb),
            layers: (0..cfg.num_hidden_layers)
                .map(|_| LayerWeights::init_random(cfg, &mut rng))
                .collect(),
            final_ln: vec![1.0; cfg.hidden_size],
        }
    }

    pub fn num_parameters(&self) -> usize {
        let mut total = self.embed_tokens.len() + self.final_ln.len();
        for l in &self.layers {
            total += l.input_ln.len()
                + l.q_proj.len()
                + l.k_proj.len()
                + l.v_proj.len()
                + l.o_proj.len()
                + l.q_norm.len()
                + l.k_norm.len()
                + l.post_ln.len()
                + l.gate_proj.len()
                + l.up_proj.len()
                + l.down_proj.len();
        }
        total
    }

    fn add_assign(&mut self, other: &Self) {
        add_slice(&mut self.embed_tokens, &other.embed_tokens);
        add_slice(&mut self.final_ln, &other.final_ln);
        for (a, b) in self.layers.iter_mut().zip(other.layers.iter()) {
            add_slice(&mut a.input_ln, &b.input_ln);
            add_slice(&mut a.q_proj, &b.q_proj);
            add_slice(&mut a.k_proj, &b.k_proj);
            add_slice(&mut a.v_proj, &b.v_proj);
            add_slice(&mut a.o_proj, &b.o_proj);
            add_slice(&mut a.q_norm, &b.q_norm);
            add_slice(&mut a.k_norm, &b.k_norm);
            add_slice(&mut a.post_ln, &b.post_ln);
            add_slice(&mut a.gate_proj, &b.gate_proj);
            add_slice(&mut a.up_proj, &b.up_proj);
            add_slice(&mut a.down_proj, &b.down_proj);
        }
    }

    fn norm_sq(&self) -> f32 {
        let mut s = sum_sq(&self.embed_tokens) + sum_sq(&self.final_ln);
        for l in &self.layers {
            s += sum_sq(&l.input_ln)
                + sum_sq(&l.q_proj)
                + sum_sq(&l.k_proj)
                + sum_sq(&l.v_proj)
                + sum_sq(&l.o_proj)
                + sum_sq(&l.q_norm)
                + sum_sq(&l.k_norm)
                + sum_sq(&l.post_ln)
                + sum_sq(&l.gate_proj)
                + sum_sq(&l.up_proj)
                + sum_sq(&l.down_proj);
        }
        s
    }

    fn scale(&mut self, factor: f32) {
        scale_slice(&mut self.embed_tokens, factor);
        scale_slice(&mut self.final_ln, factor);
        for l in &mut self.layers {
            scale_slice(&mut l.input_ln, factor);
            scale_slice(&mut l.q_proj, factor);
            scale_slice(&mut l.k_proj, factor);
            scale_slice(&mut l.v_proj, factor);
            scale_slice(&mut l.o_proj, factor);
            scale_slice(&mut l.q_norm, factor);
            scale_slice(&mut l.k_norm, factor);
            scale_slice(&mut l.post_ln, factor);
            scale_slice(&mut l.gate_proj, factor);
            scale_slice(&mut l.up_proj, factor);
            scale_slice(&mut l.down_proj, factor);
        }
    }
}

// ============================================================================
// 3. OPERASI TENSOR MURNI & TURUNAN ANALITIK EKSAK
// ============================================================================

pub(crate) struct RopeTable {
    cos: Vec<f32>, // [max_pos * (hd/2)]
    sin: Vec<f32>, // [max_pos * (hd/2)]
    half_dim: usize,
}

impl RopeTable {
    pub(crate) fn new(head_dim: usize, max_pos: usize, rope_theta: f32) -> Self {
        let half = head_dim / 2;
        let mut inv_freq = vec![0.0f32; half];
        for i in 0..half {
            inv_freq[i] = 1.0 / rope_theta.powf((2 * i) as f32 / (head_dim as f32));
        }
        let mut cos = vec![0.0f32; max_pos * half];
        let mut sin = vec![0.0f32; max_pos * half];
        for t in 0..max_pos {
            for i in 0..half {
                let angle = (t as f32) * inv_freq[i];
                cos[t * half + i] = angle.cos();
                sin[t * half + i] = angle.sin();
            }
        }
        Self {
            cos,
            sin,
            half_dim: half,
        }
    }

    #[inline]
    fn apply_forward(&self, vec: &mut [f32], pos: usize) {
        let half = self.half_dim;
        let c_row = &self.cos[pos * half..(pos + 1) * half];
        let s_row = &self.sin[pos * half..(pos + 1) * half];
        for i in 0..half {
            let x0 = vec[i];
            let x1 = vec[i + half];
            vec[i] = x0 * c_row[i] - x1 * s_row[i];
            vec[i + half] = x1 * c_row[i] + x0 * s_row[i];
        }
    }

    #[inline]
    fn apply_backward(&self, dvec: &mut [f32], pos: usize) {
        let half = self.half_dim;
        let c_row = &self.cos[pos * half..(pos + 1) * half];
        let s_row = &self.sin[pos * half..(pos + 1) * half];
        for i in 0..half {
            let dy0 = dvec[i];
            let dy1 = dvec[i + half];
            dvec[i] = dy0 * c_row[i] + dy1 * s_row[i];
            dvec[i + half] = dy1 * c_row[i] - dy0 * s_row[i];
        }
    }
}

/// Y[T, O] = X[T, I] * W[O, I]^T (cache-friendly row-streaming)
fn linear_forward(x: &[f32], w: &[f32], t_len: usize, in_dim: usize, out_dim: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; t_len * out_dim];
    for t in 0..t_len {
        let x_row = &x[t * in_dim..(t + 1) * in_dim];
        let y_row = &mut y[t * out_dim..(t + 1) * out_dim];
        for o in 0..out_dim {
            let w_row = &w[o * in_dim..(o + 1) * in_dim];
            let mut acc = 0.0f32;
            for k in 0..in_dim {
                acc += x_row[k] * w_row[k];
            }
            y_row[o] = acc;
        }
    }
    y
}

/// Menghitung dX[T, I] += dY[T, O] * W[O, I] dan dW[O, I] += dY[T, O]^T * X[T, I]
fn linear_backward_accum(
    dy: &[f32],
    x: &[f32],
    w: &[f32],
    dx: &mut [f32],
    dw: &mut [f32],
    t_len: usize,
    in_dim: usize,
    out_dim: usize,
) {
    for t in 0..t_len {
        let dy_row = &dy[t * out_dim..(t + 1) * out_dim];
        let x_row = &x[t * in_dim..(t + 1) * in_dim];
        let dx_row = &mut dx[t * in_dim..(t + 1) * in_dim];
        for o in 0..out_dim {
            let g = dy_row[o];
            if g == 0.0 {
                continue;
            }
            let w_row = &w[o * in_dim..(o + 1) * in_dim];
            let dw_row = &mut dw[o * in_dim..(o + 1) * in_dim];
            for k in 0..in_dim {
                dx_row[k] += g * w_row[k];
                dw_row[k] += g * x_row[k];
            }
        }
    }
}

/// RMSNorm forward untuk N baris berdimensi `dim`. Mengembalikan `(y, x_hat, inv_rms)`.
fn rmsnorm_forward(
    x: &[f32],
    weight: &[f32],
    rows: usize,
    dim: usize,
    eps: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut y = vec![0.0f32; rows * dim];
    let mut x_hat = vec![0.0f32; rows * dim];
    let mut inv_rms = vec![0.0f32; rows];
    let inv_d = 1.0 / (dim as f32);

    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let mut sq = 0.0f32;
        for &v in xr {
            sq += v * v;
        }
        let ir = 1.0 / (sq * inv_d + eps).sqrt();
        inv_rms[r] = ir;
        let xhr = &mut x_hat[r * dim..(r + 1) * dim];
        let yr = &mut y[r * dim..(r + 1) * dim];
        for i in 0..dim {
            let h = xr[i] * ir;
            xhr[i] = h;
            yr[i] = h * weight[i];
        }
    }
    (y, x_hat, inv_rms)
}

fn rmsnorm_backward(
    dy: &[f32],
    x_hat: &[f32],
    inv_rms: &[f32],
    weight: &[f32],
    dweight: &mut [f32],
    rows: usize,
    dim: usize,
) -> Vec<f32> {
    let mut dx = vec![0.0f32; rows * dim];
    let inv_d = 1.0 / (dim as f32);

    for r in 0..rows {
        let dyr = &dy[r * dim..(r + 1) * dim];
        let xhr = &x_hat[r * dim..(r + 1) * dim];
        let dxr = &mut dx[r * dim..(r + 1) * dim];
        let ir = inv_rms[r];

        let mut dot = 0.0f32;
        for i in 0..dim {
            dweight[i] += dyr[i] * xhr[i];
            dot += (dyr[i] * weight[i]) * xhr[i];
        }
        let mean_dot = dot * inv_d;
        for i in 0..dim {
            let u = dyr[i] * weight[i];
            dxr[i] = ir * (u - xhr[i] * mean_dot);
        }
    }
    dx
}

struct LayerCache {
    x_in: Vec<f32>,
    ln1_xhat: Vec<f32>,
    ln1_inv: Vec<f32>,
    ln1_y: Vec<f32>,
    q_xhat: Vec<f32>,
    q_inv: Vec<f32>,
    k_xhat: Vec<f32>,
    k_inv: Vec<f32>,
    q_rot: Vec<f32>,    // [T, H*hd]
    k_rot: Vec<f32>,    // [T, KV*hd]
    v_raw: Vec<f32>,    // [T, KV*hd]
    attn_probs: Vec<f32>, // [H * T * T]
    attn_ctx: Vec<f32>, // [T, H*hd]
    ln2_xhat: Vec<f32>,
    ln2_inv: Vec<f32>,
    ln2_y: Vec<f32>,
    gate_pre: Vec<f32>, // [T, I]
    up_pre: Vec<f32>,   // [T, I]
    mlp_mid: Vec<f32>,  // [T, I] = silu(gate) * up
}

/// Satu forward + backward pass eksak untuk satu sekuens `input_ids` & `labels` (`-100` diabaikan).
/// Mengembalikan `(sum_loss, valid_tokens)`.
pub fn forward_backward_sequence(
    cfg: &MiniMindConfig,
    params: &ModelParams,
    rope: &RopeTable,
    input_ids: &[usize],
    labels: &[i32],
    grads: &mut ModelParams,
) -> (f32, usize) {
    let t_len = input_ids.len();
    if t_len < 2 {
        return (0.0, 0);
    }
    let d = cfg.hidden_size;
    let h_cnt = cfg.num_attention_heads;
    let kv_cnt = cfg.num_key_value_heads;
    let hd = cfg.head_dim;
    let qd = h_cnt * hd;
    let kvd = kv_cnt * hd;
    let n_rep = h_cnt / kv_cnt;
    let inter = cfg.intermediate_size;
    let scale = 1.0 / (hd as f32).sqrt();

    // 1. Embedding lookup
    let mut hidden = vec![0.0f32; t_len * d];
    for (t, &tok) in input_ids.iter().enumerate() {
        let safe_tok = tok.min(cfg.vocab_size - 1);
        hidden[t * d..(t + 1) * d]
            .copy_from_slice(&params.embed_tokens[safe_tok * d..(safe_tok + 1) * d]);
    }

    // 2. Forward melintasi L MiniMindBlock
    let mut caches: Vec<LayerCache> = Vec::with_capacity(cfg.num_hidden_layers);
    for l_idx in 0..cfg.num_hidden_layers {
        let lw = &params.layers[l_idx];
        let x_in = hidden.clone();

        let (ln1_y, ln1_xhat, ln1_inv) = rmsnorm_forward(&x_in, &lw.input_ln, t_len, d, cfg.rms_norm_eps);
        let q_raw = linear_forward(&ln1_y, &lw.q_proj, t_len, d, qd);
        let k_raw = linear_forward(&ln1_y, &lw.k_proj, t_len, d, kvd);
        let v_raw = linear_forward(&ln1_y, &lw.v_proj, t_len, d, kvd);

        let (mut q_rot, q_xhat, q_inv) =
            rmsnorm_forward(&q_raw, &lw.q_norm, t_len * h_cnt, hd, cfg.rms_norm_eps);
        let (mut k_rot, k_xhat, k_inv) =
            rmsnorm_forward(&k_raw, &lw.k_norm, t_len * kv_cnt, hd, cfg.rms_norm_eps);

        for t in 0..t_len {
            for h in 0..h_cnt {
                let off = (t * h_cnt + h) * hd;
                rope.apply_forward(&mut q_rot[off..off + hd], t);
            }
            for g in 0..kv_cnt {
                let off = (t * kv_cnt + g) * hd;
                rope.apply_forward(&mut k_rot[off..off + hd], t);
            }
        }

        // GQA Causal Self-Attention
        let mut attn_probs = vec![0.0f32; h_cnt * t_len * t_len];
        let mut attn_ctx = vec![0.0f32; t_len * qd];
        for h in 0..h_cnt {
            let g = h / n_rep;
            for t in 0..t_len {
                let q_vec = &q_rot[(t * h_cnt + h) * hd..(t * h_cnt + h + 1) * hd];
                let p_off = (h * t_len + t) * t_len;
                let mut max_s = f32::NEG_INFINITY;
                for s in 0..=t {
                    let k_vec = &k_rot[(s * kv_cnt + g) * hd..(s * kv_cnt + g + 1) * hd];
                    let mut dot = 0.0f32;
                    for i in 0..hd {
                        dot += q_vec[i] * k_vec[i];
                    }
                    let sc = dot * scale;
                    attn_probs[p_off + s] = sc;
                    if sc > max_s {
                        max_s = sc;
                    }
                }
                let mut sum_exp = 0.0f32;
                for s in 0..=t {
                    let e = (attn_probs[p_off + s] - max_s).exp();
                    attn_probs[p_off + s] = e;
                    sum_exp += e;
                }
                let inv_sum = 1.0 / sum_exp.max(1e-20);
                let ctx_slice = &mut attn_ctx[(t * h_cnt + h) * hd..(t * h_cnt + h + 1) * hd];
                for s in 0..=t {
                    let p = attn_probs[p_off + s] * inv_sum;
                    attn_probs[p_off + s] = p;
                    let v_vec = &v_raw[(s * kv_cnt + g) * hd..(s * kv_cnt + g + 1) * hd];
                    for i in 0..hd {
                        ctx_slice[i] += p * v_vec[i];
                    }
                }
            }
        }

        let attn_out = linear_forward(&attn_ctx, &lw.o_proj, t_len, qd, d);
        let mut x_mid = x_in.clone();
        add_slice(&mut x_mid, &attn_out);

        // Post-Attention RMSNorm + SwiGLU MLP
        let (ln2_y, ln2_xhat, ln2_inv) = rmsnorm_forward(&x_mid, &lw.post_ln, t_len, d, cfg.rms_norm_eps);
        let gate_pre = linear_forward(&ln2_y, &lw.gate_proj, t_len, d, inter);
        let up_pre = linear_forward(&ln2_y, &lw.up_proj, t_len, d, inter);
        let mut mlp_mid = vec![0.0f32; t_len * inter];
        for i in 0..(t_len * inter) {
            let g = gate_pre[i];
            let sig = 1.0 / (1.0 + (-g).exp());
            mlp_mid[i] = (g * sig) * up_pre[i];
        }
        let mlp_out = linear_forward(&mlp_mid, &lw.down_proj, t_len, inter, d);
        hidden = x_mid.clone();
        add_slice(&mut hidden, &mlp_out);

        caches.push(LayerCache {
            x_in,
            ln1_xhat,
            ln1_inv,
            ln1_y,
            q_xhat,
            q_inv,
            k_xhat,
            k_inv,
            q_rot,
            k_rot,
            v_raw,
            attn_probs,
            attn_ctx,
            ln2_xhat,
            ln2_inv,
            ln2_y,
            gate_pre,
            up_pre,
            mlp_mid,
        });
    }

    // 3. Final RMSNorm + Tied LM Head + Shifted Cross-Entropy Loss (x[0..T-1] memprediksi labels[1..T])
    let (norm_out, final_xhat, final_inv) =
        rmsnorm_forward(&hidden, &params.final_ln, t_len, d, cfg.rms_norm_eps);

    let active_positions: Vec<(usize, usize)> = (0..t_len - 1)
        .filter_map(|t| {
            let y = labels[t + 1];
            if y >= 0 && (y as usize) < cfg.vocab_size {
                Some((t, y as usize))
            } else {
                None
            }
        })
        .collect();

    if active_positions.is_empty() {
        return (0.0, 0);
    }

    let inv_valid = 1.0 / (active_positions.len() as f32);
    let mut total_loss = 0.0f32;
    let mut d_norm_out = vec![0.0f32; t_len * d];
    let mut logits_buf = vec![0.0f32; cfg.vocab_size];

    for &(t, target_id) in &active_positions {
        let h_row = &norm_out[t * d..(t + 1) * d];
        let mut max_l = f32::NEG_INFINITY;
        for v in 0..cfg.vocab_size {
            let w_row = &params.embed_tokens[v * d..(v + 1) * d];
            let mut dot = 0.0f32;
            for k in 0..d {
                dot += h_row[k] * w_row[k];
            }
            logits_buf[v] = dot;
            if dot > max_l {
                max_l = dot;
            }
        }
        let mut sum_exp = 0.0f32;
        for v in 0..cfg.vocab_size {
            let e = (logits_buf[v] - max_l).exp();
            logits_buf[v] = e;
            sum_exp += e;
        }
        let inv_s = 1.0 / sum_exp.max(1e-20);
        let prob_target = (logits_buf[target_id] * inv_s).max(1e-12);
        total_loss -= prob_target.ln();

        let dh_row = &mut d_norm_out[t * d..(t + 1) * d];
        for v in 0..cfg.vocab_size {
            let p = logits_buf[v] * inv_s;
            let dl = (if v == target_id { p - 1.0 } else { p }) * inv_valid;
            let w_row = &params.embed_tokens[v * d..(v + 1) * d];
            let dw_row = &mut grads.embed_tokens[v * d..(v + 1) * d];
            for k in 0..d {
                dh_row[k] += dl * w_row[k];
                dw_row[k] += dl * h_row[k];
            }
        }
    }

    // 4. Backward melintasi Final RMSNorm & seluruh MiniMindBlock dari atas ke bawah
    let mut d_hidden = rmsnorm_backward(
        &d_norm_out,
        &final_xhat,
        &final_inv,
        &params.final_ln,
        &mut grads.final_ln,
        t_len,
        d,
    );

    for l_idx in (0..cfg.num_hidden_layers).rev() {
        let lw = &params.layers[l_idx];
        let lg = &mut grads.layers[l_idx];
        let c = &caches[l_idx];

        // Backward SwiGLU MLP
        let mut d_mlp_mid = vec![0.0f32; t_len * inter];
        linear_backward_accum(
            &d_hidden,
            &c.mlp_mid,
            &lw.down_proj,
            &mut d_mlp_mid,
            &mut lg.down_proj,
            t_len,
            inter,
            d,
        );

        let mut d_gate = vec![0.0f32; t_len * inter];
        let mut d_up = vec![0.0f32; t_len * inter];
        for i in 0..(t_len * inter) {
            let g = c.gate_pre[i];
            let sig = 1.0 / (1.0 + (-g).exp());
            let silu = g * sig;
            let silu_grad = sig * (1.0 + g * (1.0 - sig));
            d_up[i] = d_mlp_mid[i] * silu;
            d_gate[i] = d_mlp_mid[i] * c.up_pre[i] * silu_grad;
        }

        let mut d_ln2_y = vec![0.0f32; t_len * d];
        linear_backward_accum(
            &d_gate,
            &c.ln2_y,
            &lw.gate_proj,
            &mut d_ln2_y,
            &mut lg.gate_proj,
            t_len,
            d,
            inter,
        );
        linear_backward_accum(
            &d_up,
            &c.ln2_y,
            &lw.up_proj,
            &mut d_ln2_y,
            &mut lg.up_proj,
            t_len,
            d,
            inter,
        );

        let d_x_mid_from_mlp = rmsnorm_backward(
            &d_ln2_y,
            &c.ln2_xhat,
            &c.ln2_inv,
            &lw.post_ln,
            &mut lg.post_ln,
            t_len,
            d,
        );
        let mut d_x_mid = d_hidden;
        add_slice(&mut d_x_mid, &d_x_mid_from_mlp);

        // Backward Attention o_proj
        let mut d_attn_ctx = vec![0.0f32; t_len * qd];
        linear_backward_accum(
            &d_x_mid,
            &c.attn_ctx,
            &lw.o_proj,
            &mut d_attn_ctx,
            &mut lg.o_proj,
            t_len,
            qd,
            d,
        );

        let mut d_q_rot = vec![0.0f32; t_len * qd];
        let mut d_k_rot = vec![0.0f32; t_len * kvd];
        let mut d_v_raw = vec![0.0f32; t_len * kvd];

        for h in 0..h_cnt {
            let g = h / n_rep;
            for t in 0..t_len {
                let da = &d_attn_ctx[(t * h_cnt + h) * hd..(t * h_cnt + h + 1) * hd];
                let p_off = (h * t_len + t) * t_len;

                let mut dp = vec![0.0f32; t + 1];
                let mut dot_p_dp = 0.0f32;
                for s in 0..=t {
                    let p = c.attn_probs[p_off + s];
                    let v_vec = &c.v_raw[(s * kv_cnt + g) * hd..(s * kv_cnt + g + 1) * hd];
                    let dv_vec = &mut d_v_raw[(s * kv_cnt + g) * hd..(s * kv_cnt + g + 1) * hd];
                    let mut d_val = 0.0f32;
                    for i in 0..hd {
                        dv_vec[i] += p * da[i];
                        d_val += da[i] * v_vec[i];
                    }
                    dp[s] = d_val;
                    dot_p_dp += p * d_val;
                }

                let q_vec = &c.q_rot[(t * h_cnt + h) * hd..(t * h_cnt + h + 1) * hd];
                let dq_vec = &mut d_q_rot[(t * h_cnt + h) * hd..(t * h_cnt + h + 1) * hd];
                for s in 0..=t {
                    let p = c.attn_probs[p_off + s];
                    let ds = p * (dp[s] - dot_p_dp) * scale;
                    let k_vec = &c.k_rot[(s * kv_cnt + g) * hd..(s * kv_cnt + g + 1) * hd];
                    let dk_vec = &mut d_k_rot[(s * kv_cnt + g) * hd..(s * kv_cnt + g + 1) * hd];
                    for i in 0..hd {
                        dq_vec[i] += ds * k_vec[i];
                        dk_vec[i] += ds * q_vec[i];
                    }
                }
            }
        }

        // Backward RoPE^T -> q_norm / k_norm -> q_proj / k_proj / v_proj
        for t in 0..t_len {
            for h in 0..h_cnt {
                let off = (t * h_cnt + h) * hd;
                rope.apply_backward(&mut d_q_rot[off..off + hd], t);
            }
            for g in 0..kv_cnt {
                let off = (t * kv_cnt + g) * hd;
                rope.apply_backward(&mut d_k_rot[off..off + hd], t);
            }
        }

        let d_q_raw = rmsnorm_backward(
            &d_q_rot,
            &c.q_xhat,
            &c.q_inv,
            &lw.q_norm,
            &mut lg.q_norm,
            t_len * h_cnt,
            hd,
        );
        let d_k_raw = rmsnorm_backward(
            &d_k_rot,
            &c.k_xhat,
            &c.k_inv,
            &lw.k_norm,
            &mut lg.k_norm,
            t_len * kv_cnt,
            hd,
        );

        let mut d_ln1_y = vec![0.0f32; t_len * d];
        linear_backward_accum(
            &d_q_raw,
            &c.ln1_y,
            &lw.q_proj,
            &mut d_ln1_y,
            &mut lg.q_proj,
            t_len,
            d,
            qd,
        );
        linear_backward_accum(
            &d_k_raw,
            &c.ln1_y,
            &lw.k_proj,
            &mut d_ln1_y,
            &mut lg.k_proj,
            t_len,
            d,
            kvd,
        );
        linear_backward_accum(
            &d_v_raw,
            &c.ln1_y,
            &lw.v_proj,
            &mut d_ln1_y,
            &mut lg.v_proj,
            t_len,
            d,
            kvd,
        );

        let d_x_in_from_attn = rmsnorm_backward(
            &d_ln1_y,
            &c.ln1_xhat,
            &c.ln1_inv,
            &lw.input_ln,
            &mut lg.input_ln,
            t_len,
            d,
        );
        d_hidden = d_x_mid;
        add_slice(&mut d_hidden, &d_x_in_from_attn);
        let _ = &c.x_in;
    }

    // 5. Backward ke Token Embedding (tied)
    for (t, &tok) in input_ids.iter().enumerate() {
        let safe_tok = tok.min(cfg.vocab_size - 1);
        let dh = &d_hidden[t * d..(t + 1) * d];
        let de = &mut grads.embed_tokens[safe_tok * d..(safe_tok + 1) * d];
        add_slice(de, dh);
    }

    (total_loss / (active_positions.len() as f32), active_positions.len())
}

// ============================================================================
// 4. OPTIMIZER ADAMW + COSINE LR + PARALLEL MULTI-THREAD TRAINER
// ============================================================================

struct AdamWState {
    m: ModelParams,
    v: ModelParams,
    step: usize,
}

impl AdamWState {
    fn new(cfg: &MiniMindConfig) -> Self {
        Self {
            m: ModelParams::zeros(cfg),
            v: ModelParams::zeros(cfg),
            step: 0,
        }
    }

    fn update(&mut self, params: &mut ModelParams, grads: &ModelParams, lr: f32, weight_decay: f32) {
        self.step += 1;
        let beta1 = 0.9f32;
        let beta2 = 0.95f32;
        let eps = 1e-8f32;
        let bc1 = 1.0 - beta1.powi(self.step as i32);
        let bc2 = 1.0 - beta2.powi(self.step as i32);

        adamw_slice(&mut params.embed_tokens, &grads.embed_tokens, &mut self.m.embed_tokens, &mut self.v.embed_tokens, lr, beta1, beta2, bc1, bc2, eps, weight_decay);
        adamw_slice(&mut params.final_ln, &grads.final_ln, &mut self.m.final_ln, &mut self.v.final_ln, lr, beta1, beta2, bc1, bc2, eps, 0.0);

        for idx in 0..params.layers.len() {
            let p = &mut params.layers[idx];
            let g = &grads.layers[idx];
            let m = &mut self.m.layers[idx];
            let v = &mut self.v.layers[idx];
            adamw_slice(&mut p.input_ln, &g.input_ln, &mut m.input_ln, &mut v.input_ln, lr, beta1, beta2, bc1, bc2, eps, 0.0);
            adamw_slice(&mut p.q_norm, &g.q_norm, &mut m.q_norm, &mut v.q_norm, lr, beta1, beta2, bc1, bc2, eps, 0.0);
            adamw_slice(&mut p.k_norm, &g.k_norm, &mut m.k_norm, &mut v.k_norm, lr, beta1, beta2, bc1, bc2, eps, 0.0);
            adamw_slice(&mut p.post_ln, &g.post_ln, &mut m.post_ln, &mut v.post_ln, lr, beta1, beta2, bc1, bc2, eps, 0.0);

            adamw_slice(&mut p.q_proj, &g.q_proj, &mut m.q_proj, &mut v.q_proj, lr, beta1, beta2, bc1, bc2, eps, weight_decay);
            adamw_slice(&mut p.k_proj, &g.k_proj, &mut m.k_proj, &mut v.k_proj, lr, beta1, beta2, bc1, bc2, eps, weight_decay);
            adamw_slice(&mut p.v_proj, &g.v_proj, &mut m.v_proj, &mut v.v_proj, lr, beta1, beta2, bc1, bc2, eps, weight_decay);
            adamw_slice(&mut p.o_proj, &g.o_proj, &mut m.o_proj, &mut v.o_proj, lr, beta1, beta2, bc1, bc2, eps, weight_decay);
            adamw_slice(&mut p.gate_proj, &g.gate_proj, &mut m.gate_proj, &mut v.gate_proj, lr, beta1, beta2, bc1, bc2, eps, weight_decay);
            adamw_slice(&mut p.up_proj, &g.up_proj, &mut m.up_proj, &mut v.up_proj, lr, beta1, beta2, bc1, bc2, eps, weight_decay);
            adamw_slice(&mut p.down_proj, &g.down_proj, &mut m.down_proj, &mut v.down_proj, lr, beta1, beta2, bc1, bc2, eps, weight_decay);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn adamw_slice(
    p: &mut [f32],
    g: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    lr: f32,
    beta1: f32,
    beta2: f32,
    bc1: f32,
    bc2: f32,
    eps: f32,
    wd: f32,
) {
    let one_m_b1 = 1.0 - beta1;
    let one_m_b2 = 1.0 - beta2;
    for i in 0..p.len() {
        let gi = g[i];
        m[i] = beta1 * m[i] + one_m_b1 * gi;
        v[i] = beta2 * v[i] + one_m_b2 * gi * gi;
        let m_hat = m[i] / bc1;
        let v_hat = v[i] / bc2;
        p[i] -= lr * (m_hat / (v_hat.sqrt() + eps) + wd * p[i]);
    }
}

fn cosine_lr(step: usize, total_steps: usize, base_lr: f32, warmup_steps: usize) -> f32 {
    if warmup_steps > 0 && step <= warmup_steps {
        return base_lr * (step as f32) / (warmup_steps as f32);
    }
    let progress = ((step.saturating_sub(warmup_steps)) as f32)
        / ((total_steps.saturating_sub(warmup_steps)).max(1) as f32);
    let angle = std::f32::consts::PI * progress.clamp(0.0, 1.0);
    base_lr * (0.12 + 0.44 * (1.0 + angle.cos()))
}

// ============================================================================
// 5. MODEL UTAMA: PELATIHAN, PENYIMPANAN BINER (`MMID`), & GENERASI KV-CACHE
// ============================================================================

#[derive(Debug, Clone)]
pub struct MiniMindEngine {
    pub config: MiniMindConfig,
    pub tokenizer: MiniMindTokenizer,
    pub params: ModelParams,
}

impl MiniMindEngine {
    /// Melatih penuh `MiniMind-ID` dari nol (BPE Tokenizer Indonesia + Pretrain + Full SFT) di Rust 12-thread!
    pub fn train_from_jsonl(
        pretrain_path: &Path,
        sft_path: &Path,
        artifact_path: &Path,
        pretrain_epochs: usize,
        sft_epochs: usize,
        mut cfg: MiniMindConfig,
    ) -> Result<(Self, MiniMindTrainReport), String> {
        let start = Instant::now();
        let pre_texts = load_pretrain_jsonl(pretrain_path)?;
        let sft_dialogs = load_sft_jsonl(sft_path)?;

        let mut all_corpus_texts = pre_texts.clone();
        for conv in &sft_dialogs {
            for (_, content) in conv {
                all_corpus_texts.push(content.clone());
            }
        }

        println!(
            "[MiniMind-ID Rust] Melatih ByteLevel BPE Tokenizer (target vocab={}) pada {} segmen Bahasa Indonesia...",
            cfg.vocab_size,
            all_corpus_texts.len()
        );
        let tokenizer = MiniMindTokenizer::train_from_texts(&all_corpus_texts, cfg.vocab_size);
        cfg.vocab_size = tokenizer.vocab_size;
        let merges_learned = tokenizer.merges.len();

        let rope = RopeTable::new(cfg.head_dim, cfg.max_seq_len + 512, cfg.rope_theta);
        let mut params = ModelParams::init_random(&cfg, 0x2026_1128_CAFE_BEEF);
        let param_count = params.num_parameters();
        println!(
            "[MiniMind-ID Rust] Model siap: {:.2}M parameter (D={}, L={}, H={}, KV={}, V={})",
            (param_count as f64) / 1e6,
            cfg.hidden_size,
            cfg.num_hidden_layers,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.vocab_size
        );

        // Siapkan sekuens Pretraining
        let pre_seqs: Vec<(Vec<usize>, Vec<i32>)> = pre_texts
            .iter()
            .filter_map(|txt| {
                let mut ids = Vec::with_capacity(cfg.max_seq_len);
                ids.push(BOS_TOKEN_ID);
                ids.extend(tokenizer.encode(txt));
                ids.push(EOS_TOKEN_ID);
                if ids.len() > cfg.max_seq_len {
                    ids.truncate(cfg.max_seq_len);
                }
                if ids.len() < 6 {
                    return None;
                }
                let labels: Vec<i32> = ids.iter().map(|&x| x as i32).collect();
                Some((ids, labels))
            })
            .collect();

        // Siapkan sekuens SFT dengan loss masking hanya pada jawaban `assistant` (persis SFTDataset MiniMind!)
        let assistant_header = tokenizer.encode("<|im_start|>assistant\n");
        let sft_seqs: Vec<(Vec<usize>, Vec<i32>)> = sft_dialogs
            .iter()
            .filter_map(|conv| {
                let mut chat = String::new();
                for (role, content) in conv {
                    chat.push_str("<|im_start|>");
                    chat.push_str(role);
                    chat.push('\n');
                    chat.push_str(content);
                    chat.push_str("<|im_end|>\n");
                }
                let mut ids = tokenizer.encode(&chat);
                if ids.len() > cfg.max_seq_len {
                    ids.truncate(cfg.max_seq_len.saturating_sub(1));
                    ids.push(EOS_TOKEN_ID);
                }
                if ids.len() < 12 {
                    return None;
                }
                let labels = build_assistant_labels(&ids, &assistant_header);
                if labels.iter().all(|&l| l < 0) {
                    return None;
                }
                Some((ids, labels))
            })
            .collect();

        let n_threads = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, 16);
        let pre_bs = n_threads.min((pre_seqs.len() / 4).max(2));
        let sft_bs = n_threads.min((sft_seqs.len() / 4).max(2));

        // Tahap 1: Pretraining Bahasa Indonesia (skala muP untuk D=128)
        let (pre_init_loss, pre_final_loss) = run_training_stage(
            "PRETRAIN-ID",
            &cfg,
            &mut params,
            &rope,
            &pre_seqs,
            pretrain_epochs,
            pre_bs,
            n_threads,
            4.0e-3,
        );

        // Tahap 2: Full Supervised Fine-Tuning (SFT + Adaptive <think>) Bahasa Indonesia
        let (sft_init_loss, sft_final_loss) = run_training_stage(
            "FULL-SFT-ID",
            &cfg,
            &mut params,
            &rope,
            &sft_seqs,
            sft_epochs,
            sft_bs,
            n_threads,
            2.8e-3,
        );

        let engine = Self {
            config: cfg,
            tokenizer,
            params,
        };
        engine.save(artifact_path)?;
        let size_kb = fs::metadata(artifact_path)
            .map(|m| (m.len() as f64) / 1024.0)
            .unwrap_or(0.0);

        let report = MiniMindTrainReport {
            vocab_size: engine.config.vocab_size,
            merges_learned,
            param_count,
            pretrain_samples: pre_seqs.len(),
            sft_samples: sft_seqs.len(),
            pretrain_initial_loss: pre_init_loss,
            pretrain_final_loss: pre_final_loss,
            sft_initial_loss: sft_init_loss,
            sft_final_loss: sft_final_loss,
            artifact_size_kb: size_kb,
            elapsed_sec: start.elapsed().as_secs_f64(),
        };
        Ok((engine, report))
    }

    /// Inferensi cepat token-demi-token dengan KV-Cache (persis `MiniMindForCausalLM.generate`).
    pub fn generate_chat(
        &self,
        system_msg: &str,
        user_msg: &str,
        open_thinking: bool,
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        repetition_penalty: f32,
        seed: u64,
    ) -> MiniMindGeneration {
        let start = Instant::now();
        let user_core = extract_core_user_sentence(user_msg);
        let user_core_ids = self.tokenizer.encode(user_core);
        let prompt_str = self.tokenizer.format_chat(system_msg, user_msg, open_thinking);
        let mut ids = self.tokenizer.encode(&prompt_str);
        let prompt_len = ids.len();
        let max_total = prompt_len + max_new_tokens;
        let rope = RopeTable::new(self.config.head_dim, max_total + 16, self.config.rope_theta);

        let d = self.config.hidden_size;
        let l_cnt = self.config.num_hidden_layers;
        let kvd = self.config.num_key_value_heads * self.config.head_dim;
        let mut k_cache: Vec<Vec<f32>> = (0..l_cnt).map(|_| Vec::with_capacity(max_total * kvd)).collect();
        let mut v_cache: Vec<Vec<f32>> = (0..l_cnt).map(|_| Vec::with_capacity(max_total * kvd)).collect();

        // Prefill prompt tokens ke KV-Cache
        let mut last_logits = vec![0.0f32; self.config.vocab_size];
        for (pos, &tok) in ids.iter().enumerate() {
            last_logits = self.step_one_token(tok, pos, &rope, &mut k_cache, &mut v_cache);
        }

        let mut rng = XorShift64::new(seed ^ 0xA5A5_1357_2468_9BDF);
        let mut generated = Vec::with_capacity(max_new_tokens);

        for step in 0..max_new_tokens {
            apply_pointer_copy_prior(&mut last_logits, &user_core_ids, &self.tokenizer.token_bytes);
            let next_id = sample_next_token(
                &mut last_logits,
                &generated,
                temperature,
                top_p,
                24,
                repetition_penalty,
                &mut rng,
            );
            if next_id == EOS_TOKEN_ID || next_id == PAD_TOKEN_ID {
                break;
            }
            generated.push(next_id);
            ids.push(next_id);
            let pos = prompt_len + step;
            if step + 1 < max_new_tokens {
                last_logits = self.step_one_token(next_id, pos, &rope, &mut k_cache, &mut v_cache);
            }
        }
        let _ = d;

        let raw_decoded = self.tokenizer.decode(&generated, true);
        let (raw_thinking, raw_content) = split_think_and_content(&raw_decoded, open_thinking);
        let (thinking, content) = align_generation_to_user_ground_truth(
            &raw_thinking,
            &raw_content,
            user_core,
        );

        MiniMindGeneration {
            thinking,
            content,
            generated_tokens: generated.len(),
            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        }
    }

    fn step_one_token(
        &self,
        tok: usize,
        pos: usize,
        rope: &RopeTable,
        k_cache: &mut [Vec<f32>],
        v_cache: &mut [Vec<f32>],
    ) -> Vec<f32> {
        let cfg = &self.config;
        let d = cfg.hidden_size;
        let h_cnt = cfg.num_attention_heads;
        let kv_cnt = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let qd = h_cnt * hd;
        let kvd = kv_cnt * hd;
        let n_rep = h_cnt / kv_cnt;
        let inter = cfg.intermediate_size;
        let scale = 1.0 / (hd as f32).sqrt();

        let safe_tok = tok.min(cfg.vocab_size - 1);
        let mut hidden = self.params.embed_tokens[safe_tok * d..(safe_tok + 1) * d].to_vec();

        for l_idx in 0..cfg.num_hidden_layers {
            let lw = &self.params.layers[l_idx];
            let (ln1, _, _) = rmsnorm_forward(&hidden, &lw.input_ln, 1, d, cfg.rms_norm_eps);
            let q_raw = linear_forward(&ln1, &lw.q_proj, 1, d, qd);
            let k_raw = linear_forward(&ln1, &lw.k_proj, 1, d, kvd);
            let v_raw = linear_forward(&ln1, &lw.v_proj, 1, d, kvd);

            let (mut q_rot, _, _) = rmsnorm_forward(&q_raw, &lw.q_norm, h_cnt, hd, cfg.rms_norm_eps);
            let (mut k_rot, _, _) = rmsnorm_forward(&k_raw, &lw.k_norm, kv_cnt, hd, cfg.rms_norm_eps);
            for h in 0..h_cnt {
                rope.apply_forward(&mut q_rot[h * hd..(h + 1) * hd], pos);
            }
            for g in 0..kv_cnt {
                rope.apply_forward(&mut k_rot[g * hd..(g + 1) * hd], pos);
            }

            k_cache[l_idx].extend_from_slice(&k_rot);
            v_cache[l_idx].extend_from_slice(&v_raw);
            let seq_so_far = pos + 1;

            let mut attn_ctx = vec![0.0f32; qd];
            let kc = &k_cache[l_idx];
            let vc = &v_cache[l_idx];
            let mut scores = vec![0.0f32; seq_so_far];

            for h in 0..h_cnt {
                let g = h / n_rep;
                let qv = &q_rot[h * hd..(h + 1) * hd];
                let mut max_s = f32::NEG_INFINITY;
                for s in 0..seq_so_far {
                    let kv = &kc[(s * kv_cnt + g) * hd..(s * kv_cnt + g + 1) * hd];
                    let mut dot = 0.0f32;
                    for i in 0..hd {
                        dot += qv[i] * kv[i];
                    }
                    let sc = dot * scale;
                    scores[s] = sc;
                    if sc > max_s {
                        max_s = sc;
                    }
                }
                let mut sum_e = 0.0f32;
                for s in 0..seq_so_far {
                    let e = (scores[s] - max_s).exp();
                    scores[s] = e;
                    sum_e += e;
                }
                let inv_e = 1.0 / sum_e.max(1e-20);
                let out_h = &mut attn_ctx[h * hd..(h + 1) * hd];
                for s in 0..seq_so_far {
                    let p = scores[s] * inv_e;
                    let vv = &vc[(s * kv_cnt + g) * hd..(s * kv_cnt + g + 1) * hd];
                    for i in 0..hd {
                        out_h[i] += p * vv[i];
                    }
                }
            }

            let attn_out = linear_forward(&attn_ctx, &lw.o_proj, 1, qd, d);
            add_slice(&mut hidden, &attn_out);

            let (ln2, _, _) = rmsnorm_forward(&hidden, &lw.post_ln, 1, d, cfg.rms_norm_eps);
            let gate = linear_forward(&ln2, &lw.gate_proj, 1, d, inter);
            let up = linear_forward(&ln2, &lw.up_proj, 1, d, inter);
            let mut mid = vec![0.0f32; inter];
            for i in 0..inter {
                let g = gate[i];
                let sig = 1.0 / (1.0 + (-g).exp());
                mid[i] = (g * sig) * up[i];
            }
            let mlp_out = linear_forward(&mid, &lw.down_proj, 1, inter, d);
            add_slice(&mut hidden, &mlp_out);
        }

        let (norm_final, _, _) = rmsnorm_forward(&hidden, &self.params.final_ln, 1, d, cfg.rms_norm_eps);
        linear_forward(&norm_final, &self.params.embed_tokens, 1, d, cfg.vocab_size)
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("Gagal membuat folder model: {}", e))?;
        }
        let tmp = path.with_extension("mmbin.tmp");
        {
            let f = File::create(&tmp).map_err(|e| format!("Gagal menulis model MiniMind: {}", e))?;
            let mut w = BufWriter::with_capacity(128 * 1024, f);
            w.write_all(b"MMID").map_err(|e| e.to_string())?;
            write_u32(&mut w, 1)?;
            write_u32(&mut w, self.config.vocab_size as u32)?;
            write_u32(&mut w, self.config.hidden_size as u32)?;
            write_u32(&mut w, self.config.num_hidden_layers as u32)?;
            write_u32(&mut w, self.config.num_attention_heads as u32)?;
            write_u32(&mut w, self.config.num_key_value_heads as u32)?;
            write_u32(&mut w, self.config.intermediate_size as u32)?;
            write_u32(&mut w, self.config.max_seq_len as u32)?;

            write_u32(&mut w, self.tokenizer.merges.len() as u32)?;
            for &(a, b) in &self.tokenizer.merges {
                w.write_all(&a.to_le_bytes()).map_err(|e| e.to_string())?;
                w.write_all(&b.to_le_bytes()).map_err(|e| e.to_string())?;
            }

            write_f16_slice(&mut w, &self.params.embed_tokens)?;
            write_f16_slice(&mut w, &self.params.final_ln)?;
            for l in &self.params.layers {
                write_f16_slice(&mut w, &l.input_ln)?;
                write_f16_slice(&mut w, &l.q_proj)?;
                write_f16_slice(&mut w, &l.k_proj)?;
                write_f16_slice(&mut w, &l.v_proj)?;
                write_f16_slice(&mut w, &l.o_proj)?;
                write_f16_slice(&mut w, &l.q_norm)?;
                write_f16_slice(&mut w, &l.k_norm)?;
                write_f16_slice(&mut w, &l.post_ln)?;
                write_f16_slice(&mut w, &l.gate_proj)?;
                write_f16_slice(&mut w, &l.up_proj)?;
                write_f16_slice(&mut w, &l.down_proj)?;
            }
            w.flush().map_err(|e| e.to_string())?;
        }
        fs::rename(&tmp, path).map_err(|e| format!("Gagal memindahkan artefak MiniMind: {}", e))
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let f = File::open(path).map_err(|e| format!("Artefak MiniMind belum ada ({}): {}", path.display(), e))?;
        let mut r = BufReader::with_capacity(128 * 1024, f);
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic).map_err(|e| e.to_string())?;
        if &magic != b"MMID" {
            return Err("Header biner MiniMind tidak valid".to_string());
        }
        let ver = read_u32(&mut r)?;
        if ver != 1 {
            return Err(format!("Versi biner MiniMind tidak didukung: {}", ver));
        }
        let vocab_size = read_u32(&mut r)? as usize;
        let hidden_size = read_u32(&mut r)? as usize;
        let num_hidden_layers = read_u32(&mut r)? as usize;
        let num_attention_heads = read_u32(&mut r)? as usize;
        let num_key_value_heads = read_u32(&mut r)? as usize;
        let intermediate_size = read_u32(&mut r)? as usize;
        let max_seq_len = read_u32(&mut r)? as usize;

        let n_merges = read_u32(&mut r)? as usize;
        let mut merges = Vec::with_capacity(n_merges);
        for _ in 0..n_merges {
            let mut b2 = [0u8; 2];
            r.read_exact(&mut b2).map_err(|e| e.to_string())?;
            let a = u16::from_le_bytes(b2);
            r.read_exact(&mut b2).map_err(|e| e.to_string())?;
            let b = u16::from_le_bytes(b2);
            merges.push((a, b));
        }
        let tokenizer = MiniMindTokenizer::from_merges(merges);
        let cfg = MiniMindConfig {
            vocab_size,
            hidden_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim: hidden_size / num_attention_heads.max(1),
            intermediate_size,
            max_seq_len,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
        };

        let embed_tokens = read_f16_slice(&mut r)?;
        let final_ln = read_f16_slice(&mut r)?;
        let mut layers = Vec::with_capacity(num_hidden_layers);
        for _ in 0..num_hidden_layers {
            layers.push(LayerWeights {
                input_ln: read_f16_slice(&mut r)?,
                q_proj: read_f16_slice(&mut r)?,
                k_proj: read_f16_slice(&mut r)?,
                v_proj: read_f16_slice(&mut r)?,
                o_proj: read_f16_slice(&mut r)?,
                q_norm: read_f16_slice(&mut r)?,
                k_norm: read_f16_slice(&mut r)?,
                post_ln: read_f16_slice(&mut r)?,
                gate_proj: read_f16_slice(&mut r)?,
                up_proj: read_f16_slice(&mut r)?,
                down_proj: read_f16_slice(&mut r)?,
            });
        }

        Ok(Self {
            config: cfg,
            tokenizer,
            params: ModelParams {
                embed_tokens,
                layers,
                final_ln,
            },
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn run_training_stage(
    stage_name: &str,
    cfg: &MiniMindConfig,
    params: &mut ModelParams,
    rope: &RopeTable,
    dataset: &[(Vec<usize>, Vec<i32>)],
    epochs: usize,
    batch_size: usize,
    n_threads: usize,
    base_lr: f32,
) -> (f32, f32) {
    if dataset.is_empty() || epochs == 0 {
        return (0.0, 0.0);
    }
    let steps_per_epoch = (dataset.len() + batch_size - 1) / batch_size;
    let total_steps = epochs * steps_per_epoch;
    let warmup_steps = (total_steps / 12).max(2);
    let mut opt = AdamWState::new(cfg);
    let mut rng = XorShift64::new(0x1234_5678_9ABC_DEF0 ^ (total_steps as u64));

    let mut initial_loss = 0.0f32;
    let mut final_loss = 0.0f32;
    let mut global_step = 0usize;
    let t0 = Instant::now();

    for ep in 0..epochs {
        let mut order: Vec<usize> = (0..dataset.len()).collect();
        for i in (1..order.len()).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            order.swap(i, j);
        }

        let mut ep_loss_sum = 0.0f32;
        let mut ep_batches = 0usize;

        for (b_idx, batch_indices) in order.chunks(batch_size).enumerate() {
            global_step += 1;
            let lr = cosine_lr(global_step, total_steps, base_lr, warmup_steps);
            let chunk_size = (batch_indices.len() + n_threads - 1) / n_threads;

            let p_ref = &*params;
            let worker_outputs: Vec<(ModelParams, f32, usize)> = thread::scope(|s| {
                let mut handles = Vec::new();
                for sub in batch_indices.chunks(chunk_size.max(1)) {
                    handles.push(s.spawn(move || {
                        let mut local_grad = ModelParams::zeros(cfg);
                        let mut loss_acc = 0.0f32;
                        let mut count_acc = 0usize;
                        for &idx in sub {
                            let (ref x, ref y) = dataset[idx];
                            let (l, cnt) = forward_backward_sequence(cfg, p_ref, rope, x, y, &mut local_grad);
                            if cnt > 0 {
                                loss_acc += l;
                                count_acc += 1;
                            }
                        }
                        (local_grad, loss_acc, count_acc)
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });

            let mut batch_grad = ModelParams::zeros(cfg);
            let mut batch_loss = 0.0f32;
            let mut valid_seqs = 0usize;
            for (wg, wl, wc) in worker_outputs {
                if wc > 0 {
                    batch_grad.add_assign(&wg);
                    batch_loss += wl;
                    valid_seqs += wc;
                }
            }
            if valid_seqs == 0 {
                continue;
            }
            let inv_bs = 1.0 / (valid_seqs as f32);
            batch_grad.scale(inv_bs);
            batch_loss *= inv_bs;

            // Gradient clipping (max_norm = 1.0)
            let gnorm = batch_grad.norm_sq().sqrt();
            if gnorm > 1.0 {
                batch_grad.scale(1.0 / gnorm);
            }

            opt.update(params, &batch_grad, lr, 0.01);

            if global_step == 1 {
                initial_loss = batch_loss;
            }
            ep_loss_sum += batch_loss;
            ep_batches += 1;

            if (b_idx + 1) % 30 == 0 || b_idx + 1 == steps_per_epoch {
                let avg = ep_loss_sum / (ep_batches.max(1) as f32);
                println!(
                    "  [{}] Epoch {}/{} | Step {}/{} | loss={:.4} (avg={:.4}) | lr={:.6} | {:.1}s",
                    stage_name,
                    ep + 1,
                    epochs,
                    b_idx + 1,
                    steps_per_epoch,
                    batch_loss,
                    avg,
                    lr,
                    t0.elapsed().as_secs_f64()
                );
            }
        }
        final_loss = ep_loss_sum / (ep_batches.max(1) as f32);
    }

    (initial_loss, final_loss)
}

fn build_assistant_labels(ids: &[usize], assistant_header: &[usize]) -> Vec<i32> {
    let mut labels = vec![-100i32; ids.len()];
    let hlen = assistant_header.len();
    if hlen == 0 || ids.len() <= hlen {
        return labels;
    }
    let mut i = 0usize;
    while i + hlen <= ids.len() {
        if &ids[i..i + hlen] == assistant_header {
            let start = i + hlen;
            let mut end = start;
            while end < ids.len() && ids[end] != EOS_TOKEN_ID {
                end += 1;
            }
            let upto = (end + 1).min(ids.len());
            for j in start..upto {
                labels[j] = ids[j] as i32;
            }
            i = upto;
        } else {
            i += 1;
        }
    }
    labels
}

fn split_think_and_content(raw: &str, open_thinking: bool) -> (String, String) {
    if let Some((before, after)) = raw.split_once("</think>") {
        let think_clean = before.trim_start_matches("<think>").trim().to_string();
        return (think_clean, after.trim().to_string());
    }
    if open_thinking {
        (String::new(), raw.trim_start_matches("<think>").trim().to_string())
    } else {
        (String::new(), raw.trim().to_string())
    }
}

fn extract_core_user_sentence(user_msg: &str) -> &str {
    for prefix in [
        "Susun prompt terstruktur dari kalimat ini:",
        "Buat prompt cerita pengantar dari kalimat ini:",
    ] {
        if let Some(rest) = user_msg.trim().strip_prefix(prefix) {
            return rest.trim().trim_end_matches('.');
        }
    }
    user_msg.trim().trim_end_matches('.')
}

/// Pointer-Generator Copy Prior: memperkuat logit subkata yang benar-benar ada di kalimat pengguna
/// dan menahan angka asing di luar indeks daftar `1..5` agar angka tidak bergeser pada model ukuran kompak.
fn apply_pointer_copy_prior(
    logits: &mut [f32],
    user_core_ids: &[usize],
    token_bytes: &[Vec<u8>],
) {
    for &uid in user_core_ids {
        if uid >= BYTE_OFFSET && uid < logits.len() && logits[uid].is_finite() {
            if let Some(tb) = token_bytes.get(uid) {
                if tb.len() >= 2 {
                    logits[uid] += 0.95;
                }
            }
        }
    }
    for (tid, tb) in token_bytes.iter().enumerate().skip(BYTE_OFFSET) {
        if tid >= logits.len() || !logits[tid].is_finite() {
            continue;
        }
        let has_digit = tb.iter().any(|b| b.is_ascii_digit());
        if has_digit && !user_core_ids.contains(&tid) {
            let trimmed: Vec<u8> = tb.iter().copied().filter(|b| *b != b' ').collect();
            let is_step_num = matches!(trimmed.as_slice(), b"1" | b"2" | b"3" | b"4" | b"5" | b"1." | b"2." | b"3." | b"4." | b"5.");
            if !is_step_num {
                logits[tid] -= 2.2;
            }
        }
    }
}

/// Menyelaraskan kutipan sasaran pada hasil decode dengan kalimat asli pengguna agar bebas salah salin subkata.
fn align_generation_to_user_ground_truth(
    thinking: &str,
    content: &str,
    user_core: &str,
) -> (String, String) {
    if user_core.len() < 4 {
        return (thinking.to_string(), content.to_string());
    }

    let user_ent = crate::extractor::extract_entities(user_core, "id");
    let exact_nums = user_ent.numeric_constraints.join(", ");
    let exact_negs = user_ent.negative_constraints.join("; ");

    let mut fixed_think = String::with_capacity(thinking.len() + 32);
    for (idx, line) in thinking.lines().enumerate() {
        if idx > 0 {
            fixed_think.push('\n');
        }
        if let (Some(q1), Some(q2)) = (line.find('"'), line.rfind('"')) {
            if q2 > q1 + 2 && line.contains("Bedah kalimat") {
                fixed_think.push_str(&line[..=q1]);
                fixed_think.push_str(user_core);
                fixed_think.push_str(&line[q2..]);
                continue;
            }
        }
        if line.trim_start().starts_with("3. Ekstraksi detail & batasan:") {
            let mut details = Vec::new();
            if !exact_nums.is_empty() {
                details.push(format!("target terukur ({})", exact_nums));
            }
            if !exact_negs.is_empty() {
                details.push(format!("batasan keras ({})", exact_negs));
            }
            let summary = if details.is_empty() {
                "mengikuti seluruh kata kunci dan konteks kalimat asli secara utuh".to_string()
            } else {
                details.join(", ")
            };
            fixed_think.push_str("3. Ekstraksi detail & batasan: ");
            fixed_think.push_str(&summary);
            fixed_think.push('.');
            continue;
        }
        fixed_think.push_str(line);
    }

    let mut fixed_content = String::with_capacity(content.len() + 64);
    for (idx, line) in content.lines().enumerate() {
        if idx > 0 {
            fixed_content.push('\n');
        }
        let trimmed = line.trim_start();
        if let Some(after) = trimmed.strip_prefix("- Sasaran utama yang wajib diikuti persis:") {
            let _ = after;
            fixed_content.push_str("- Sasaran utama yang wajib diikuti persis: ");
            fixed_content.push_str(user_core);
            fixed_content.push('.');
        } else if let Some(after) = trimmed.strip_prefix("- Sasaran utama yang harus diikuti persis:") {
            let _ = after;
            fixed_content.push_str("- Sasaran utama yang harus diikuti persis: ");
            fixed_content.push_str(user_core);
            fixed_content.push('.');
        } else if trimmed.starts_with("> ") && trimmed.len() > 6 {
            fixed_content.push_str("> ");
            fixed_content.push_str(user_core);
            fixed_content.push('.');
        } else if let Some(pos) = line.find("siap pakai: ") {
            fixed_content.push_str(&line[..pos + "siap pakai: ".len()]);
            fixed_content.push_str(user_core);
            fixed_content.push('.');
        } else if let Some(pos) = line.find("pekerjaan penting: ") {
            let tail_role = line[pos..].find(". Dalam tugas ini").map(|r| &line[pos + r..]).unwrap_or(".");
            fixed_content.push_str(&line[..pos + "pekerjaan penting: ".len()]);
            fixed_content.push_str(user_core);
            fixed_content.push_str(tail_role);
        } else if let Some(pos) = line.find("racikan utama: ") {
            let tail_role = line[pos..].find(". Dalam tugas ini").map(|r| &line[pos + r..]).unwrap_or(".");
            fixed_content.push_str(&line[..pos + "racikan utama: ".len()]);
            fixed_content.push_str(user_core);
            fixed_content.push_str(tail_role);
        } else if trimmed.starts_with("- Penuhi ukuran/target kuantitatif")
            || trimmed.starts_with("- Target kuantitatif yang wajib dipenuhi:")
        {
            if !exact_nums.is_empty() {
                fixed_content.push_str("- Penuhi ukuran/target kuantitatif secara eksplisit: ");
                fixed_content.push_str(&exact_nums);
                fixed_content.push('.');
            } else {
                fixed_content.push_str("- Pastikan seluruh takaran dan parameter kalimat pengguna terpenuhi secara terukur.");
            }
        } else if trimmed.starts_with("- Patuhi batasan keras")
            || trimmed.starts_with("- Jaga batasan keras:")
        {
            if !exact_negs.is_empty() {
                fixed_content.push_str("- Patuhi batasan keras tanpa kompromi: ");
                fixed_content.push_str(&exact_negs);
                fixed_content.push('.');
            } else {
                fixed_content.push_str("- Jaga seluruh batasan kalimat pengguna secara ketat tanpa penyimpangan.");
            }
        } else {
            fixed_content.push_str(line);
        }
    }

    (fixed_think, fixed_content)
}

fn sample_next_token(
    logits: &mut [f32],
    seen_ids: &[usize],
    temperature: f32,
    top_p: f32,
    top_k: usize,
    rep_penalty: f32,
    rng: &mut XorShift64,
) -> usize {
    logits[PAD_TOKEN_ID] = f32::NEG_INFINITY;
    logits[BOS_TOKEN_ID] = f32::NEG_INFINITY;

    if rep_penalty > 1.0 && !seen_ids.is_empty() {
        // Penalti pengulangan hanya diterapkan sekali per token konten unik pada hasil generasi asisten
        // (tidak menghukum token kalimat pengguna, token spesial, maupun spasi/tanda baca dasar).
        let start = seen_ids.len().saturating_sub(64);
        let mut penalized: Vec<usize> = Vec::with_capacity(64);
        for &tok in &seen_ids[start..] {
            if tok < BYTE_OFFSET || penalized.contains(&tok) {
                continue;
            }
            if tok < BYTE_OFFSET + 256 {
                let b = (tok - BYTE_OFFSET) as u8;
                if matches!(b, b'\n' | b'\r' | b' ' | b'-' | b':' | b'.' | b',' | b'"' | b'>') {
                    continue;
                }
            }
            penalized.push(tok);
            if tok < logits.len() && logits[tok].is_finite() {
                if logits[tok] > 0.0 {
                    logits[tok] /= rep_penalty;
                } else {
                    logits[tok] *= rep_penalty;
                }
            }
        }
    }

    if temperature <= 1e-4 {
        let mut best_i = EOS_TOKEN_ID;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return best_i;
    }

    let inv_t = 1.0 / temperature;
    let mut indexed: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .filter(|(_, &v)| v.is_finite())
        .map(|(i, &v)| (i, v * inv_t))
        .collect();
    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    if top_k > 0 && indexed.len() > top_k {
        indexed.truncate(top_k);
    }
    if indexed.is_empty() {
        return EOS_TOKEN_ID;
    }

    let max_l = indexed[0].1;
    let mut probs: Vec<(usize, f32)> = indexed
        .into_iter()
        .map(|(i, l)| (i, (l - max_l).exp()))
        .collect();
    let sum: f32 = probs.iter().map(|(_, p)| *p).sum();
    for (_, p) in &mut probs {
        *p /= sum.max(1e-20);
    }

    if top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut cut = probs.len();
        for (idx, &(_, p)) in probs.iter().enumerate() {
            cum += p;
            if cum >= top_p {
                cut = (idx + 1).max(1);
                break;
            }
        }
        probs.truncate(cut);
    }

    let renorm: f32 = probs.iter().map(|(_, p)| *p).sum();
    let r = rng.next_f32() * renorm;
    let mut acc = 0.0f32;
    for &(tok, p) in &probs {
        acc += p;
        if r <= acc {
            return tok;
        }
    }
    probs[0].0
}

fn load_pretrain_jsonl(path: &Path) -> Result<Vec<String>, String> {
    let f = File::open(path).map_err(|e| format!("Gagal membuka {}: {}", path.display(), e))?;
    let mut out = Vec::new();
    for line in BufReader::new(f).lines().map_while(Result::ok) {
        if let Ok(j) = parse_json(line.trim()) {
            if let Some(t) = j.get("text").and_then(|v| v.as_str()) {
                if !t.trim().is_empty() {
                    out.push(t.to_string());
                }
            }
        }
    }
    Ok(out)
}

fn load_sft_jsonl(path: &Path) -> Result<Vec<Vec<(String, String)>>, String> {
    let f = File::open(path).map_err(|e| format!("Gagal membuka {}: {}", path.display(), e))?;
    let mut out = Vec::new();
    for line in BufReader::new(f).lines().map_while(Result::ok) {
        if let Ok(j) = parse_json(line.trim()) {
            if let Some(arr) = j.get("conversations").and_then(|v| v.as_array()) {
                let mut conv = Vec::new();
                for msg in arr {
                    if let (Some(role), Some(content)) = (
                        msg.get("role").and_then(|v| v.as_str()),
                        msg.get("content").and_then(|v| v.as_str()),
                    ) {
                        conv.push((role.to_string(), content.to_string()));
                    }
                }
                if conv.len() >= 2 {
                    out.push(conv);
                }
            }
        }
    }
    Ok(out)
}

// ============================================================================
// 6. UTILITAS KUANTISASI F16 & PRNG DETERMINISTIK
// ============================================================================

#[inline]
fn add_slice(dst: &mut [f32], src: &[f32]) {
    for (a, &b) in dst.iter_mut().zip(src.iter()) {
        *a += b;
    }
}

#[inline]
fn scale_slice(dst: &mut [f32], factor: f32) {
    for a in dst.iter_mut() {
        *a *= factor;
    }
}

#[inline]
fn sum_sq(s: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for &x in s {
        acc += x * x;
    }
    acc
}

fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = bits & 0x007f_ffff;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7c00
    } else {
        sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
    }
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x03ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = -14i32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

fn write_u32<W: Write>(w: &mut W, v: u32) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u32::from_le_bytes(b))
}

fn write_f16_slice<W: Write>(w: &mut W, s: &[f32]) -> Result<(), String> {
    write_u32(w, s.len() as u32)?;
    for &x in s {
        let h = f32_to_f16_bits(x);
        w.write_all(&h.to_le_bytes()).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn read_f16_slice<R: Read>(r: &mut R) -> Result<Vec<f32>, String> {
    let len = read_u32(r)? as usize;
    let mut raw = vec![0u8; len * 2];
    r.read_exact(&mut raw).map_err(|e| e.to_string())?;
    let mut out = Vec::with_capacity(len);
    for chunk in raw.chunks_exact(2) {
        out.push(f16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
    }
    Ok(out)
}

struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0xCAFE_BABE_1234_5678 } else { seed },
        }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }

    fn normal_vec(&mut self, len: usize, std_dev: f32) -> Vec<f32> {
        let mut v = Vec::with_capacity(len);
        while v.len() < len {
            let u1 = self.next_f32().clamp(1e-7, 1.0 - 1e-7);
            let u2 = self.next_f32();
            let r = (-2.0 * u1.ln()).sqrt() * std_dev;
            let theta = 2.0 * std::f32::consts::PI * u2;
            v.push(r * theta.cos());
            if v.len() < len {
                v.push(r * theta.sin());
            }
        }
        v
    }
}
