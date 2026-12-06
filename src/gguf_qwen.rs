//! Mesin Inferensi `Qwen3` GGUF v3 100% Rust Murni (`std` + `mmap` + `AVX2/FMA`, nol crate eksternal).
//!
//! Memuat langsung berkas model *reasoning* `.gguf` (seperti `Qwen3-0.6B-Q8_0.gguf` atau `Qwen3-1.7B`)
//! menggunakan pemetaan memori zero-copy (`mmap`), BPE Tokenizer `GPT-2/Qwen2` asli dari metadata GGUF,
//! kumpulan thread pekerja persisten (*persistent worker pool*), *batched prompt prefill*, dan kernel
//! perkalian matriks integer `Q8_0 x Q8_0` berakselerasi SIMD `AVX2 + FMA`.

use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::File;
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

// Konstanta tipe tensor GGML
const GGML_TYPE_F32: u32 = 0;
const GGML_TYPE_F16: u32 = 1;
const GGML_TYPE_Q4_0: u32 = 2;
const GGML_TYPE_Q4_1: u32 = 3;
const GGML_TYPE_Q8_0: u32 = 8;
const GGML_TYPE_Q6_K: u32 = 14;

const Q8_0_BLOCK_BYTES: usize = 34; // 2B f16 scale + 32B i8 quants
const Q4_0_BLOCK_BYTES: usize = 18; // 2B f16 scale + 16B nibbles
const Q4_1_BLOCK_BYTES: usize = 20; // 2B f16 d + 2B f16 m + 16B nibbles
const Q6_K_BLOCK_BYTES: usize = 210; // 128B ql + 64B qh + 16B scales + 2B f16 d (per 256 elems)

// Binding minimal POSIX mmap/munmap dari libc bawaan sistem Linux (nol crate eksternal)
extern "C" {
    fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, length: usize) -> i32;
}

const PROT_READ: i32 = 1;
const MAP_PRIVATE: i32 = 2;

struct MmapBuffer {
    ptr: *mut c_void,
    len: usize,
}

unsafe impl Send for MmapBuffer {}
unsafe impl Sync for MmapBuffer {}

impl MmapBuffer {
    fn open(path: &Path) -> Result<Self, String> {
        let file = File::open(path)
            .map_err(|e| format!("Gagal membuka berkas GGUF '{}': {}", path.display(), e))?;
        let len = file
            .metadata()
            .map_err(|e| format!("Gagal membaca metadata GGUF: {}", e))?
            .len() as usize;
        if len < 64 {
            return Err("Ukuran berkas GGUF terlalu kecil / tidak valid".to_string());
        }
        let ptr = unsafe {
            mmap(
                std::ptr::null_mut(),
                len,
                PROT_READ,
                MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr as usize == usize::MAX || ptr.is_null() {
            return Err("Gagal memetakan berkas GGUF ke memori (mmap gagal)".to_string());
        }
        Ok(Self { ptr, len })
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
    }
}

impl Drop for MmapBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                let _ = munmap(self.ptr, self.len);
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct QwenGeneration {
    pub thinking: String,
    pub content: String,
    pub prompt_tokens: usize,
    pub thinking_tokens: usize,
    pub content_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub total_ms: f64,
}

#[derive(Debug, Clone)]
pub struct QwenArchConfig {
    pub model_name: String,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub eos_token_id: usize,
    pub pad_token_id: usize,
    pub im_start_id: usize,
    pub im_end_id: usize,
    pub think_close_id: usize,
}

#[derive(Clone, Copy)]
struct TensorSlice {
    ggml_type: u32,
    in_dim: usize,
    out_dim: usize,
    offset: usize,
    byte_len: usize,
}

struct QwenLayer {
    attn_norm: Vec<f32>,   // [hidden]
    attn_q: TensorSlice,   // [hidden -> q_dim]
    attn_k: TensorSlice,   // [hidden -> kv_dim]
    attn_v: TensorSlice,   // [hidden -> kv_dim]
    attn_q_norm: Vec<f32>, // [head_dim]
    attn_k_norm: Vec<f32>, // [head_dim]
    attn_out: TensorSlice, // [q_dim -> hidden]
    ffn_norm: Vec<f32>,    // [hidden]
    ffn_gate: TensorSlice, // [hidden -> inter]
    ffn_up: TensorSlice,   // [hidden -> inter]
    ffn_down: TensorSlice, // [inter -> hidden]
}

// ============================================================================
// 1. PERSISTENT WORKER THREAD POOL (NOL OVERHEAD SPAWN PER TOKEN)
// ============================================================================

type JobFn = Box<dyn Fn(usize, usize) + Send + Sync>;

struct PoolState {
    epoch: u64,
    active_job: Option<Arc<JobFn>>,
    completed_workers: usize,
    shutdown: bool,
}

struct WorkerPool {
    n_workers: usize,
    state: Arc<(Mutex<PoolState>, Condvar, Condvar)>,
    handles: Vec<JoinHandle<()>>,
}

impl WorkerPool {
    fn new(n_workers: usize) -> Self {
        let n_workers = n_workers.max(1);
        let state = Arc::new((
            Mutex::new(PoolState {
                epoch: 0,
                active_job: None,
                completed_workers: 0,
                shutdown: false,
            }),
            Condvar::new(),
            Condvar::new(),
        ));

        let mut handles = Vec::with_capacity(n_workers);
        for worker_id in 0..n_workers {
            let st = Arc::clone(&state);
            handles.push(thread::spawn(move || {
                let (lock, cv_work, cv_done) = &*st;
                let mut seen_epoch = 0u64;
                loop {
                    let job = {
                        let mut guard = lock.lock().unwrap();
                        while !guard.shutdown && guard.epoch == seen_epoch {
                            guard = cv_work.wait(guard).unwrap();
                        }
                        if guard.shutdown {
                            return;
                        }
                        seen_epoch = guard.epoch;
                        guard.active_job.clone()
                    };
                    if let Some(j) = job {
                        j(worker_id, n_workers);
                    }
                    let mut guard = lock.lock().unwrap();
                    guard.completed_workers += 1;
                    if guard.completed_workers == n_workers {
                        cv_done.notify_one();
                    }
                }
            }));
        }

        Self {
            n_workers,
            state,
            handles,
        }
    }

    fn execute<F>(&self, f: F)
    where
        F: Fn(usize, usize) + Send + Sync,
    {
        if self.n_workers <= 1 {
            f(0, 1);
            return;
        }
        // Transmute lifetime karena kita menunggu seluruh worker selesai (`cv_done.wait`) sebelum fungsi ini kembali!
        let boxed: Box<dyn Fn(usize, usize) + Send + Sync + '_> = Box::new(f);
        let static_box: JobFn = unsafe { std::mem::transmute(boxed) };
        let arc_job = Arc::new(static_box);

        let (lock, cv_work, cv_done) = &*self.state;
        {
            let mut guard = lock.lock().unwrap();
            guard.completed_workers = 0;
            guard.active_job = Some(arc_job);
            guard.epoch = guard.epoch.wrapping_add(1);
            cv_work.notify_all();
            while guard.completed_workers < self.n_workers {
                guard = cv_done.wait(guard).unwrap();
            }
            guard.active_job = None;
        }
    }
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        let (lock, cv_work, _) = &*self.state;
        if let Ok(mut g) = lock.lock() {
            g.shutdown = true;
            cv_work.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

// ============================================================================
// 2. GPT-2 / QWEN3 BYTE-LEVEL BPE TOKENIZER ASLI DARI METADATA GGUF
// ============================================================================

pub struct QwenBpeTokenizer {
    tokens: Vec<String>,
    token_types: Vec<i32>,
    vocab_map: HashMap<String, usize>,
    merge_ranks: HashMap<(String, String), usize>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    special_tokens: Vec<(String, usize)>,
}

impl QwenBpeTokenizer {
    fn new(tokens: Vec<String>, token_types: Vec<i32>, merges: Vec<String>) -> Self {
        let (byte_to_char, char_to_byte) = build_gpt2_byte_unicode_maps();
        let mut vocab_map = HashMap::with_capacity(tokens.len());
        let mut special_tokens = Vec::new();
        for (idx, tok) in tokens.iter().enumerate() {
            vocab_map.insert(tok.clone(), idx);
            let ttype = token_types.get(idx).copied().unwrap_or(1);
            if ttype == 3 && tok.starts_with('<') && tok.ends_with('>') {
                special_tokens.push((tok.clone(), idx));
            }
        }
        // Urutkan token spesial dari terpanjang agar pencocokan prefix tidak tumpang tindih
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let mut merge_ranks = HashMap::with_capacity(merges.len());
        for (rank, m) in merges.into_iter().enumerate() {
            if let Some((a, b)) = m.split_once(' ') {
                merge_ranks.insert((a.to_string(), b.to_string()), rank);
            }
        }

        Self {
            tokens,
            token_types,
            vocab_map,
            merge_ranks,
            byte_to_char,
            char_to_byte,
            special_tokens,
        }
    }

    pub fn token_id(&self, s: &str) -> Option<usize> {
        self.vocab_map.get(s).copied()
    }

    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            let mut earliest: Option<(usize, &str, usize)> = None;
            for (lit, tid) in &self.special_tokens {
                if lit == "<|im_start|>"
                    || lit == "<|im_end|>"
                    || lit == "<|endoftext|>"
                    || lit == "<think>"
                    || lit == "</think>"
                {
                    if let Some(pos) = rest.find(lit.as_str()) {
                        if earliest.map(|(ep, _, _)| pos < ep).unwrap_or(true) {
                            earliest = Some((pos, lit.as_str(), *tid));
                        }
                    }
                }
            }

            if let Some((pos, lit, tid)) = earliest {
                if pos > 0 {
                    self.encode_ordinary(&rest[..pos], &mut out);
                }
                out.push(tid);
                rest = &rest[pos + lit.len()..];
            } else {
                self.encode_ordinary(rest, &mut out);
                break;
            }
        }
        out
    }

    fn encode_ordinary(&self, seg: &str, out: &mut Vec<usize>) {
        for piece in pretokenize_qwen2(seg) {
            if piece.is_empty() {
                continue;
            }
            let mut word: Vec<String> = piece
                .as_bytes()
                .iter()
                .map(|&b| self.byte_to_char[b as usize].to_string())
                .collect();

            while word.len() >= 2 {
                let mut best: Option<(usize, usize)> = None;
                for i in 0..word.len() - 1 {
                    if let Some(&rank) = self.merge_ranks.get(&(word[i].clone(), word[i + 1].clone())) {
                        if best.map(|(br, _)| rank < br).unwrap_or(true) {
                            best = Some((rank, i));
                        }
                    }
                }
                let Some((_, pos)) = best else {
                    break;
                };
                let left = word[pos].clone();
                let right = word[pos + 1].clone();
                let merged = format!("{}{}", left, right);
                let mut next_w = Vec::with_capacity(word.len() - 1);
                let mut i = 0;
                while i < word.len() {
                    if i + 1 < word.len() && word[i] == left && word[i + 1] == right {
                        next_w.push(merged.clone());
                        i += 2;
                    } else {
                        next_w.push(word[i].clone());
                        i += 1;
                    }
                }
                word = next_w;
            }

            for sym in word {
                if let Some(&id) = self.vocab_map.get(&sym) {
                    out.push(id);
                }
            }
        }
    }

    pub fn decode(&self, ids: &[usize], skip_control: bool) -> String {
        let mut raw_bytes: Vec<u8> = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            let Some(tok_str) = self.tokens.get(id) else {
                continue;
            };
            let ttype = self.token_types.get(id).copied().unwrap_or(1);
            if ttype == 3 {
                if skip_control
                    && (tok_str == "<|im_start|>"
                        || tok_str == "<|im_end|>"
                        || tok_str == "<|endoftext|>")
                {
                    continue;
                }
                raw_bytes.extend_from_slice(tok_str.as_bytes());
                continue;
            }
            for ch in tok_str.chars() {
                if let Some(&b) = self.char_to_byte.get(&ch) {
                    raw_bytes.push(b);
                } else {
                    let mut buf = [0u8; 4];
                    raw_bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
        String::from_utf8_lossy(&raw_bytes).to_string()
    }
}

fn build_gpt2_byte_unicode_maps() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    for b in b'!'..=b'~' {
        bs.push(b);
    }
    for b in 0xA1u8..=0xACu8 {
        bs.push(b);
    }
    for b in 0xAEu8..=0xFFu8 {
        bs.push(b);
    }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut byte_to_char = ['\0'; 256];
    let mut char_to_byte = HashMap::with_capacity(256);
    for (&b, &c) in bs.iter().zip(cs.iter()) {
        let ch = char::from_u32(c).unwrap_or('\0');
        byte_to_char[b as usize] = ch;
        char_to_byte.insert(ch, b);
    }
    (byte_to_char, char_to_byte)
}

/// Pretokenizer setara regex resmi `Qwen2`/`Qwen3`:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
fn pretokenize_qwen2(text: &str) -> Vec<&str> {
    #[inline]
    fn is_punct_sym(c: char) -> bool {
        c != '\0' && !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric()
    }

    let mut pieces = Vec::new();
    if text.is_empty() {
        return pieces;
    }
    let mut indices: Vec<(usize, char)> = text.char_indices().collect();
    let real_len = indices.len();
    indices.push((text.len(), '\0'));

    let mut i = 0usize;
    while i < real_len {
        let (start, ch) = indices[i];

        // 1. Kontraksi Bahasa Inggris: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if ch == '\'' && i + 1 < real_len {
            let c1 = indices[i + 1].1.to_ascii_lowercase();
            if i + 2 < real_len {
                let c2 = indices[i + 2].1.to_ascii_lowercase();
                if (c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')
                {
                    pieces.push(&text[start..indices[i + 3].0]);
                    i += 3;
                    continue;
                }
            }
            if matches!(c1, 's' | 't' | 'm' | 'd') {
                pieces.push(&text[start..indices[i + 2].0]);
                i += 2;
                continue;
            }
        }

        // 2. [^\r\n\p{L}\p{N}]?\p{L}+
        if ch.is_alphabetic() {
            let mut j = i + 1;
            while j < real_len && indices[j].1.is_alphabetic() {
                j += 1;
            }
            pieces.push(&text[start..indices[j].0]);
            i = j;
            continue;
        }
        if ch != '\r'
            && ch != '\n'
            && !ch.is_numeric()
            && i + 1 < real_len
            && indices[i + 1].1.is_alphabetic()
        {
            let mut j = i + 2;
            while j < real_len && indices[j].1.is_alphabetic() {
                j += 1;
            }
            pieces.push(&text[start..indices[j].0]);
            i = j;
            continue;
        }

        // 3. \p{N} (Qwen2/Qwen3 memecah angka per 1 digit)
        if ch.is_numeric() {
            pieces.push(&text[start..indices[i + 1].0]);
            i += 1;
            continue;
        }

        // 4.  ?[^\s\p{L}\p{N}]+[\r\n]* (mengelompokkan simbol berurutan seperti `##`, `**`, `===`, `</`)
        if is_punct_sym(ch) || (ch == ' ' && i + 1 < real_len && is_punct_sym(indices[i + 1].1)) {
            let mut j = if ch == ' ' { i + 2 } else { i + 1 };
            while j < real_len && is_punct_sym(indices[j].1) {
                j += 1;
            }
            while j < real_len && (indices[j].1 == '\r' || indices[j].1 == '\n') {
                j += 1;
            }
            pieces.push(&text[start..indices[j].0]);
            i = j;
            continue;
        }

        // 5. \s*[\r\n]+ | \s+(?!\S) | \s+
        if ch.is_whitespace() {
            if ch == '\r' || ch == '\n' {
                let mut j = i + 1;
                while j < real_len && (indices[j].1 == '\r' || indices[j].1 == '\n') {
                    j += 1;
                }
                pieces.push(&text[start..indices[j].0]);
                i = j;
                continue;
            }
            let mut k = i + 1;
            while k < real_len
                && indices[k].1.is_whitespace()
                && indices[k].1 != '\r'
                && indices[k].1 != '\n'
            {
                k += 1;
            }
            if k < real_len && (indices[k].1 == '\r' || indices[k].1 == '\n') {
                while k < real_len && (indices[k].1 == '\r' || indices[k].1 == '\n') {
                    k += 1;
                }
                pieces.push(&text[start..indices[k].0]);
                i = k;
                continue;
            }
            if k < real_len && k - i > 1 {
                pieces.push(&text[start..indices[k - 1].0]);
                i = k - 1;
                continue;
            }
            pieces.push(&text[start..indices[k].0]);
            i = k;
            continue;
        }

        pieces.push(&text[start..indices[i + 1].0]);
        i += 1;
    }
    pieces
}

// ============================================================================
// 3. MESIN UTAMA QWEN3 GGUF + SIMD AVX2 MATMUL + BATCHED PREFILL
// ============================================================================

pub struct QwenGgufEngine {
    pub config: QwenArchConfig,
    pub tokenizer: QwenBpeTokenizer,
    mmap: MmapBuffer,
    data_base: usize,
    token_embd: TensorSlice,
    layers: Vec<QwenLayer>,
    output_norm: Vec<f32>,
    lm_head: TensorSlice,
    f16_lut: Box<[f32; 65536]>,
    pool: WorkerPool,
}

impl QwenGgufEngine {
    pub fn load(path: &Path) -> Result<Self, String> {
        let mmap = MmapBuffer::open(path)?;
        let buf = mmap.as_slice();
        if &buf[0..4] != b"GGUF" {
            return Err("Header berkas bukan GGUF valid".to_string());
        }

        let mut cur = 4usize;
        let version = rd_u32(buf, &mut cur)?;
        if !(2..=3).contains(&version) {
            return Err(format!("Versi GGUF {} belum didukung", version));
        }
        let n_tensors = rd_u64(buf, &mut cur)? as usize;
        let n_kv = rd_u64(buf, &mut cur)? as usize;

        let mut model_name = "Qwen3-GGUF".to_string();
        let mut num_layers = 28usize;
        let mut hidden_size = 1024usize;
        let mut inter_size = 3072usize;
        let mut num_heads = 16usize;
        let mut num_kv_heads = 8usize;
        let mut head_dim = 128usize;
        let mut rms_eps = 1e-6f32;
        let mut rope_theta = 1_000_000.0f32;
        let mut alignment = 32usize;
        let mut eos_id = 151645usize;
        let mut pad_id = 151643usize;
        let mut tokens: Vec<String> = Vec::new();
        let mut token_types: Vec<i32> = Vec::new();
        let mut merges: Vec<String> = Vec::new();

        for _ in 0..n_kv {
            let key = rd_gguf_str(buf, &mut cur)?;
            let vtype = rd_u32(buf, &mut cur)?;
            match key.as_str() {
                "general.name" => {
                    model_name = rd_gguf_str_val(buf, &mut cur, vtype)?;
                }
                "general.alignment" => {
                    alignment = rd_gguf_usize_val(buf, &mut cur, vtype)?;
                }
                k if k.ends_with(".block_count") => {
                    num_layers = rd_gguf_usize_val(buf, &mut cur, vtype)?;
                }
                k if k.ends_with(".embedding_length") => {
                    hidden_size = rd_gguf_usize_val(buf, &mut cur, vtype)?;
                }
                k if k.ends_with(".feed_forward_length") => {
                    inter_size = rd_gguf_usize_val(buf, &mut cur, vtype)?;
                }
                k if k.ends_with(".attention.head_count") => {
                    num_heads = rd_gguf_usize_val(buf, &mut cur, vtype)?;
                }
                k if k.ends_with(".attention.head_count_kv") => {
                    num_kv_heads = rd_gguf_usize_val(buf, &mut cur, vtype)?;
                }
                k if k.ends_with(".attention.key_length") => {
                    head_dim = rd_gguf_usize_val(buf, &mut cur, vtype)?;
                }
                k if k.ends_with(".rope.freq_base") => {
                    rope_theta = rd_gguf_f32_val(buf, &mut cur, vtype)?;
                }
                k if k.ends_with(".attention.layer_norm_rms_epsilon") => {
                    rms_eps = rd_gguf_f32_val(buf, &mut cur, vtype)?;
                }
                "tokenizer.ggml.eos_token_id" => {
                    eos_id = rd_gguf_usize_val(buf, &mut cur, vtype)?;
                }
                "tokenizer.ggml.padding_token_id" => {
                    pad_id = rd_gguf_usize_val(buf, &mut cur, vtype)?;
                }
                "tokenizer.ggml.tokens" => {
                    tokens = rd_gguf_str_array(buf, &mut cur, vtype)?;
                }
                "tokenizer.ggml.token_type" => {
                    token_types = rd_gguf_i32_array(buf, &mut cur, vtype)?;
                }
                "tokenizer.ggml.merges" => {
                    merges = rd_gguf_str_array(buf, &mut cur, vtype)?;
                }
                _ => {
                    skip_gguf_val(buf, &mut cur, vtype)?;
                }
            }
        }

        let mut tensor_map: HashMap<String, TensorSlice> = HashMap::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = rd_gguf_str(buf, &mut cur)?;
            let n_dims = rd_u32(buf, &mut cur)? as usize;
            let mut dims = [1usize; 4];
            for d in 0..n_dims {
                let val = rd_u64(buf, &mut cur)? as usize;
                if d < 4 {
                    dims[d] = val;
                }
            }
            let ggml_type = rd_u32(buf, &mut cur)?;
            let rel_off = rd_u64(buf, &mut cur)? as usize;
            let in_dim = dims[0];
            let out_dim = dims[1] * dims[2] * dims[3];
            let byte_len = compute_tensor_bytes(ggml_type, in_dim * out_dim)?;
            tensor_map.insert(
                name,
                TensorSlice {
                    ggml_type,
                    in_dim,
                    out_dim,
                    offset: rel_off,
                    byte_len,
                },
            );
        }

        let align = alignment.max(1);
        let data_base = (cur + align - 1) & !(align - 1);

        let mut f16_lut = Box::new([0.0f32; 65536]);
        for bits in 0u32..65536u32 {
            f16_lut[bits as usize] = f16_to_f32(bits as u16);
        }

        let read_1d_f32 = |t_name: &str| -> Result<Vec<f32>, String> {
            let ts = tensor_map
                .get(t_name)
                .ok_or_else(|| format!("Tensor '{}' tidak ditemukan di GGUF", t_name))?;
            let raw = &buf[data_base + ts.offset..data_base + ts.offset + ts.byte_len];
            decode_1d_weights(raw, ts.ggml_type, ts.in_dim * ts.out_dim, &f16_lut)
        };
        let get_2d = |t_name: &str| -> Result<TensorSlice, String> {
            tensor_map
                .get(t_name)
                .copied()
                .ok_or_else(|| format!("Tensor matriks '{}' tidak ditemukan di GGUF", t_name))
        };

        let token_embd = get_2d("token_embd.weight")?;
        let lm_head = tensor_map.get("output.weight").copied().unwrap_or(token_embd);
        let output_norm = read_1d_f32("output_norm.weight")?;

        let mut layers = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            layers.push(QwenLayer {
                attn_norm: read_1d_f32(&format!("blk.{}.attn_norm.weight", l))?,
                attn_q: get_2d(&format!("blk.{}.attn_q.weight", l))?,
                attn_k: get_2d(&format!("blk.{}.attn_k.weight", l))?,
                attn_v: get_2d(&format!("blk.{}.attn_v.weight", l))?,
                attn_q_norm: read_1d_f32(&format!("blk.{}.attn_q_norm.weight", l))?,
                attn_k_norm: read_1d_f32(&format!("blk.{}.attn_k_norm.weight", l))?,
                attn_out: get_2d(&format!("blk.{}.attn_output.weight", l))?,
                ffn_norm: read_1d_f32(&format!("blk.{}.ffn_norm.weight", l))?,
                ffn_gate: get_2d(&format!("blk.{}.ffn_gate.weight", l))?,
                ffn_up: get_2d(&format!("blk.{}.ffn_up.weight", l))?,
                ffn_down: get_2d(&format!("blk.{}.ffn_down.weight", l))?,
            });
        }

        let vocab_size = tokens.len();
        let tokenizer = QwenBpeTokenizer::new(tokens, token_types, merges);
        let im_start_id = tokenizer.token_id("<|im_start|>").unwrap_or(151644);
        let im_end_id = tokenizer.token_id("<|im_end|>").unwrap_or(eos_id);
        let think_close_id = tokenizer.token_id("</think>").unwrap_or(151668);

        let n_workers = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, 12);

        Ok(Self {
            config: QwenArchConfig {
                model_name,
                num_layers,
                hidden_size,
                intermediate_size: inter_size,
                num_heads,
                num_kv_heads,
                head_dim,
                vocab_size,
                rms_norm_eps: rms_eps,
                rope_theta,
                eos_token_id: eos_id,
                pad_token_id: pad_id,
                im_start_id,
                im_end_id,
                think_close_id,
            },
            tokenizer,
            mmap,
            data_base,
            token_embd,
            layers,
            output_norm,
            lm_head,
            f16_lut,
            pool: WorkerPool::new(n_workers),
        })
    }

    /// Menjalankan inferensi penuh `Qwen3` dengan *batched prefill*, anggaran token `<think>` terukur,
    /// dan generasi teks orisinal bebas templat.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_chat(
        &self,
        system_msg: &str,
        user_msg: &str,
        enable_thinking: bool,
        max_think_tokens: usize,
        max_answer_tokens: usize,
        temperature: f32,
        top_p: f32,
        repetition_penalty: f32,
        seed: u64,
    ) -> QwenGeneration {
        let t_total = Instant::now();
        let mut prompt = String::with_capacity(system_msg.len() + user_msg.len() + 96);
        if !system_msg.trim().is_empty() {
            prompt.push_str("<|im_start|>system\n");
            prompt.push_str(system_msg.trim());
            prompt.push_str("<|im_end|>\n");
        }
        prompt.push_str("<|im_start|>user\n");
        prompt.push_str(user_msg.trim());
        prompt.push_str("<|im_end|>\n<|im_start|>assistant\n");
        if enable_thinking {
            prompt.push_str("<think>\n");
        } else {
            prompt.push_str("<think>\n\n</think>\n\n");
        }

        let prompt_ids = self.tokenizer.encode(&prompt);
        let prompt_len = prompt_ids.len();
        let max_new = if enable_thinking {
            max_think_tokens + max_answer_tokens + 8
        } else {
            max_answer_tokens
        };
        let max_ctx = prompt_len + max_new + 8;

        let kv_dim = self.config.num_kv_heads * self.config.head_dim;
        let mut k_cache: Vec<Vec<f32>> = (0..self.config.num_layers)
            .map(|_| vec![0.0f32; max_ctx * kv_dim])
            .collect();
        let mut v_cache: Vec<Vec<f32>> = (0..self.config.num_layers)
            .map(|_| vec![0.0f32; max_ctx * kv_dim])
            .collect();

        let rope = build_rope_cache(self.config.head_dim, max_ctx, self.config.rope_theta);

        // 1. BATCHED PROMPT PREFILL (membaca matriks bobot hanya 1x untuk seluruh token prompt!)
        let t_prefill = Instant::now();
        let mut logits = self.prefill_batch(&prompt_ids, &rope, &mut k_cache, &mut v_cache);
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        // 2. AUTOREGRESSIVE DECODING DENGAN PENGENDALI ANGGARAN `<think>`
        let t_decode = Instant::now();
        let mut rng = XorShift64::new(seed ^ 0x9E37_79B9_7F4A_7C15);
        let mut generated: Vec<usize> = Vec::with_capacity(max_new);
        let mut answer_only_ids: Vec<usize> = Vec::with_capacity(max_answer_tokens);
        let mut think_window_ids: Vec<usize> = Vec::with_capacity(max_think_tokens.min(256));
        let mut in_thinking = enable_thinking;
        let mut think_tok_count = 0usize;
        let mut answer_tok_count = 0usize;
        let mut forced_close_queue: Vec<usize> = Vec::new();
        let nl_ids = self.tokenizer.encode("\n\n");

        let think_open_id = self.tokenizer.vocab_map.get("<think>").copied();
        let mut cur_pos = prompt_len;
        while answer_tok_count < max_answer_tokens && (generated.len() < max_new) {
            let think_looping = in_thinking
                && ((think_tok_count >= 48 && has_recent_ngram_loop(&think_window_ids, 20, 180))
                    || (think_tok_count >= 18 && has_triple_short_loop(&think_window_ids)));
            let next_id = if !forced_close_queue.is_empty() {
                forced_close_queue.remove(0)
            } else if in_thinking && (think_tok_count >= max_think_tokens || think_looping) {
                in_thinking = false;
                for &nid in &nl_ids {
                    forced_close_queue.push(nid);
                }
                self.config.think_close_id
            } else {
                // Setelah keluar dari <think>, larang model memunculkan token <think> atau </think> lagi di jawaban!
                if !in_thinking {
                    if self.config.think_close_id < logits.len() {
                        logits[self.config.think_close_id] = f32::NEG_INFINITY;
                    }
                    if let Some(oid) = think_open_id {
                        if oid < logits.len() {
                            logits[oid] = f32::NEG_INFINITY;
                        }
                    }
                }
                // PENTING: Pisahkan jendela penalti <think> dari jendela jawaban akhir agar kata normal
                // yang sudah dipikirkan di <think> TIDAK terkena penalti saat menulis prompt Bahasa Indonesia!
                // Di dalam <think>, pakai penalti sedikit lebih tegas (>= 1.09) untuk mencegah loop paragraf.
                let (full_ctx, eff_rep_pen): (&[usize], f32) = if in_thinking {
                    (&think_window_ids, repetition_penalty.max(1.09))
                } else {
                    (&answer_only_ids, repetition_penalty)
                };
                let win_start = full_ctx.len().saturating_sub(128);
                let penalty_ctx = &full_ctx[win_start..];
                sample_qwen_token(
                    &mut logits,
                    penalty_ctx,
                    self.config.eos_token_id,
                    self.config.im_end_id,
                    self.config.pad_token_id,
                    self.config.im_start_id,
                    temperature,
                    top_p,
                    20,
                    eff_rep_pen,
                    &mut rng,
                )
            };

            if next_id == self.config.eos_token_id
                || next_id == self.config.im_end_id
                || next_id == self.config.pad_token_id
            {
                break;
            }

            if next_id == self.config.think_close_id {
                in_thinking = false;
            } else if in_thinking {
                think_tok_count += 1;
                think_window_ids.push(next_id);
            } else {
                answer_tok_count += 1;
                answer_only_ids.push(next_id);
                if (answer_tok_count >= 80 && has_recent_ngram_loop(&answer_only_ids, 28, 220))
                    || (answer_tok_count >= 24 && has_triple_short_loop(&answer_only_ids))
                {
                    let trim_to = generated.len().saturating_sub(16);
                    generated.truncate(trim_to);
                    break;
                }
            }

            generated.push(next_id);
            if answer_tok_count < max_answer_tokens && generated.len() < max_new {
                logits = self.decode_one_token(next_id, cur_pos, &rope, &mut k_cache, &mut v_cache);
                cur_pos += 1;
            }
        }

        let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
        let decoded = self.tokenizer.decode(&generated, true);
        let (thinking, content) = if enable_thinking {
            if let Some((th, ans)) = decoded.rsplit_once("</think>") {
                let clean_th = th
                    .replace("<think>", "")
                    .replace("</think>", "")
                    .trim()
                    .to_string();
                (clean_th, ans.trim().to_string())
            } else {
                (String::new(), decoded.trim().to_string())
            }
        } else {
            (String::new(), decoded.trim().to_string())
        };

        QwenGeneration {
            thinking,
            content,
            prompt_tokens: prompt_len,
            thinking_tokens: think_tok_count,
            content_tokens: answer_tok_count,
            prefill_ms,
            decode_ms,
            total_ms: t_total.elapsed().as_secs_f64() * 1000.0,
        }
    }

    fn prefill_batch(
        &self,
        prompt_ids: &[usize],
        rope: &RopeCache,
        k_cache: &mut [Vec<f32>],
        v_cache: &mut [Vec<f32>],
    ) -> Vec<f32> {
        let t_len = prompt_ids.len();
        let d = self.config.hidden_size;
        let q_dim = self.config.num_heads * self.config.head_dim;
        let kv_dim = self.config.num_kv_heads * self.config.head_dim;
        let hd = self.config.head_dim;
        let inter = self.config.intermediate_size;
        let n_rep = self.config.num_heads / self.config.num_kv_heads;
        let scale = 1.0 / (hd as f32).sqrt();

        // 1. Embedding lookup untuk seluruh T token prompt
        let mut hidden = vec![0.0f32; t_len * d];
        for (t, &tok) in prompt_ids.iter().enumerate() {
            self.dequantize_embedding_row(tok, &mut hidden[t * d..(t + 1) * d]);
        }

        let mut ln_buf = vec![0.0f32; t_len * d];
        let mut q_buf = vec![0.0f32; t_len * q_dim];
        let mut attn_ctx = vec![0.0f32; t_len * q_dim];
        let mut proj_out = vec![0.0f32; t_len * d];
        let mut gate_buf = vec![0.0f32; t_len * inter];
        let mut up_buf = vec![0.0f32; t_len * inter];

        for l_idx in 0..self.config.num_layers {
            let lw = &self.layers[l_idx];
            rmsnorm_rows(&hidden, &lw.attn_norm, &mut ln_buf, t_len, d, self.config.rms_norm_eps);

            let x_q8 = QuantizedRows::from_f32(&ln_buf, t_len, d);
            self.matmul_batched(&lw.attn_q, &x_q8, &mut q_buf);
            self.matmul_batched(&lw.attn_k, &x_q8, &mut k_cache[l_idx][0..t_len * kv_dim]);
            self.matmul_batched(&lw.attn_v, &x_q8, &mut v_cache[l_idx][0..t_len * kv_dim]);

            // Per-head QK RMSNorm + NeoX RoPE
            rmsnorm_inplace(&mut q_buf, &lw.attn_q_norm, t_len * self.config.num_heads, hd, self.config.rms_norm_eps);
            rmsnorm_inplace(
                &mut k_cache[l_idx][0..t_len * kv_dim],
                &lw.attn_k_norm,
                t_len * self.config.num_kv_heads,
                hd,
                self.config.rms_norm_eps,
            );
            for t in 0..t_len {
                for h in 0..self.config.num_heads {
                    let off = (t * self.config.num_heads + h) * hd;
                    rope.apply(&mut q_buf[off..off + hd], t);
                }
                for g in 0..self.config.num_kv_heads {
                    let off = (t * self.config.num_kv_heads + g) * hd;
                    rope.apply(&mut k_cache[l_idx][off..off + hd], t);
                }
            }

            // Causal GQA Attention untuk seluruh T posisi
            attn_ctx.fill(0.0);
            let kc = &k_cache[l_idx][0..t_len * kv_dim];
            let vc = &v_cache[l_idx][0..t_len * kv_dim];
            let h_cnt = self.config.num_heads;
            let kv_cnt = self.config.num_kv_heads;
            let attn_ptr = SyncMutPtr(attn_ctx.as_mut_ptr());
            let q_ref = &q_buf;

            self.pool.execute(|w_id, n_w| {
                let mut scores = vec![0.0f32; t_len];
                for t in (w_id..t_len).step_by(n_w) {
                    for h in 0..h_cnt {
                        let g = h / n_rep;
                        let qv = &q_ref[(t * h_cnt + h) * hd..(t * h_cnt + h + 1) * hd];
                        let mut max_s = f32::NEG_INFINITY;
                        for s in 0..=t {
                            let kv = &kc[(s * kv_cnt + g) * hd..(s * kv_cnt + g + 1) * hd];
                            let sc = dot_f32_fast(qv, kv) * scale;
                            scores[s] = sc;
                            if sc > max_s {
                                max_s = sc;
                            }
                        }
                        let mut sum_e = 0.0f32;
                        for s in 0..=t {
                            let e = (scores[s] - max_s).exp();
                            scores[s] = e;
                            sum_e += e;
                        }
                        let inv = 1.0 / sum_e.max(1e-20);
                        let out_slice = unsafe {
                            std::slice::from_raw_parts_mut(attn_ptr.get().add((t * h_cnt + h) * hd), hd)
                        };
                        for s in 0..=t {
                            let p = scores[s] * inv;
                            let vv = &vc[(s * kv_cnt + g) * hd..(s * kv_cnt + g + 1) * hd];
                            for i in 0..hd {
                                out_slice[i] += p * vv[i];
                            }
                        }
                    }
                }
            });

            let ctx_q8 = QuantizedRows::from_f32(&attn_ctx, t_len, q_dim);
            self.matmul_batched(&lw.attn_out, &ctx_q8, &mut proj_out);
            add_inplace(&mut hidden, &proj_out);

            // SwiGLU FFN
            rmsnorm_rows(&hidden, &lw.ffn_norm, &mut ln_buf, t_len, d, self.config.rms_norm_eps);
            let ffn_q8 = QuantizedRows::from_f32(&ln_buf, t_len, d);
            self.matmul_batched(&lw.ffn_gate, &ffn_q8, &mut gate_buf);
            self.matmul_batched(&lw.ffn_up, &ffn_q8, &mut up_buf);
            for i in 0..(t_len * inter) {
                let g = gate_buf[i];
                let sig = 1.0 / (1.0 + (-g).exp());
                gate_buf[i] = (g * sig) * up_buf[i];
            }
            let mid_q8 = QuantizedRows::from_f32(&gate_buf, t_len, inter);
            self.matmul_batched(&lw.ffn_down, &mid_q8, &mut proj_out);
            add_inplace(&mut hidden, &proj_out);
        }

        // Hanya hitung logits pada posisi token terakhir `t_len - 1`!
        let mut last_norm = vec![0.0f32; d];
        rmsnorm_rows(
            &hidden[(t_len - 1) * d..t_len * d],
            &self.output_norm,
            &mut last_norm,
            1,
            d,
            self.config.rms_norm_eps,
        );
        let last_q8 = QuantizedRows::from_f32(&last_norm, 1, d);
        let mut logits = vec![0.0f32; self.config.vocab_size];
        self.matmul_batched(&self.lm_head, &last_q8, &mut logits);
        logits
    }

    fn decode_one_token(
        &self,
        tok: usize,
        pos: usize,
        rope: &RopeCache,
        k_cache: &mut [Vec<f32>],
        v_cache: &mut [Vec<f32>],
    ) -> Vec<f32> {
        let d = self.config.hidden_size;
        let q_dim = self.config.num_heads * self.config.head_dim;
        let kv_dim = self.config.num_kv_heads * self.config.head_dim;
        let hd = self.config.head_dim;
        let inter = self.config.intermediate_size;
        let n_rep = self.config.num_heads / self.config.num_kv_heads;
        let scale = 1.0 / (hd as f32).sqrt();

        let mut hidden = vec![0.0f32; d];
        self.dequantize_embedding_row(tok, &mut hidden);

        let mut ln_buf = vec![0.0f32; d];
        let mut q_buf = vec![0.0f32; q_dim];
        let mut attn_ctx = vec![0.0f32; q_dim];
        let mut proj_out = vec![0.0f32; d];
        let mut gate_buf = vec![0.0f32; inter];
        let mut up_buf = vec![0.0f32; inter];
        let seq_len = pos + 1;
        let mut scores = vec![0.0f32; seq_len];

        for l_idx in 0..self.config.num_layers {
            let lw = &self.layers[l_idx];
            rmsnorm_rows(&hidden, &lw.attn_norm, &mut ln_buf, 1, d, self.config.rms_norm_eps);
            let x_q8 = QuantizedRows::from_f32(&ln_buf, 1, d);

            let k_slice = &mut k_cache[l_idx][pos * kv_dim..(pos + 1) * kv_dim];
            let v_slice = &mut v_cache[l_idx][pos * kv_dim..(pos + 1) * kv_dim];
            self.matmul_batched(&lw.attn_q, &x_q8, &mut q_buf);
            self.matmul_batched(&lw.attn_k, &x_q8, k_slice);
            self.matmul_batched(&lw.attn_v, &x_q8, v_slice);

            rmsnorm_inplace(&mut q_buf, &lw.attn_q_norm, self.config.num_heads, hd, self.config.rms_norm_eps);
            rmsnorm_inplace(k_slice, &lw.attn_k_norm, self.config.num_kv_heads, hd, self.config.rms_norm_eps);
            for h in 0..self.config.num_heads {
                rope.apply(&mut q_buf[h * hd..(h + 1) * hd], pos);
            }
            for g in 0..self.config.num_kv_heads {
                rope.apply(&mut k_slice[g * hd..(g + 1) * hd], pos);
            }

            attn_ctx.fill(0.0);
            let kc = &k_cache[l_idx][0..seq_len * kv_dim];
            let vc = &v_cache[l_idx][0..seq_len * kv_dim];
            for h in 0..self.config.num_heads {
                let g = h / n_rep;
                let qv = &q_buf[h * hd..(h + 1) * hd];
                let mut max_s = f32::NEG_INFINITY;
                for s in 0..seq_len {
                    let kv = &kc[(s * self.config.num_kv_heads + g) * hd..(s * self.config.num_kv_heads + g + 1) * hd];
                    let sc = dot_f32_fast(qv, kv) * scale;
                    scores[s] = sc;
                    if sc > max_s {
                        max_s = sc;
                    }
                }
                let mut sum_e = 0.0f32;
                for s in 0..seq_len {
                    let e = (scores[s] - max_s).exp();
                    scores[s] = e;
                    sum_e += e;
                }
                let inv = 1.0 / sum_e.max(1e-20);
                let out_h = &mut attn_ctx[h * hd..(h + 1) * hd];
                for s in 0..seq_len {
                    let p = scores[s] * inv;
                    let vv = &vc[(s * self.config.num_kv_heads + g) * hd..(s * self.config.num_kv_heads + g + 1) * hd];
                    for i in 0..hd {
                        out_h[i] += p * vv[i];
                    }
                }
            }

            let ctx_q8 = QuantizedRows::from_f32(&attn_ctx, 1, q_dim);
            self.matmul_batched(&lw.attn_out, &ctx_q8, &mut proj_out);
            add_inplace(&mut hidden, &proj_out);

            rmsnorm_rows(&hidden, &lw.ffn_norm, &mut ln_buf, 1, d, self.config.rms_norm_eps);
            let ffn_q8 = QuantizedRows::from_f32(&ln_buf, 1, d);
            self.matmul_batched(&lw.ffn_gate, &ffn_q8, &mut gate_buf);
            self.matmul_batched(&lw.ffn_up, &ffn_q8, &mut up_buf);
            for i in 0..inter {
                let g = gate_buf[i];
                let sig = 1.0 / (1.0 + (-g).exp());
                gate_buf[i] = (g * sig) * up_buf[i];
            }
            let mid_q8 = QuantizedRows::from_f32(&gate_buf, 1, inter);
            self.matmul_batched(&lw.ffn_down, &mid_q8, &mut proj_out);
            add_inplace(&mut hidden, &proj_out);
        }

        rmsnorm_rows(&hidden, &self.output_norm, &mut ln_buf, 1, d, self.config.rms_norm_eps);
        let last_q8 = QuantizedRows::from_f32(&ln_buf, 1, d);
        let mut logits = vec![0.0f32; self.config.vocab_size];
        self.matmul_batched(&self.lm_head, &last_q8, &mut logits);
        logits
    }

    fn dequantize_embedding_row(&self, tok: usize, dst: &mut [f32]) {
        let safe_tok = tok.min(self.token_embd.out_dim.saturating_sub(1));
        let in_dim = self.token_embd.in_dim;
        let buf = self.mmap.as_slice();
        match self.token_embd.ggml_type {
            GGML_TYPE_Q8_0 => {
                let n_blocks = in_dim / 32;
                let row_bytes = n_blocks * Q8_0_BLOCK_BYTES;
                let off = self.data_base + self.token_embd.offset + safe_tok * row_bytes;
                let row = &buf[off..off + row_bytes];
                for b in 0..n_blocks {
                    let blk = &row[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
                    let d = self.f16_lut[u16::from_le_bytes([blk[0], blk[1]]) as usize];
                    let out_sub = &mut dst[b * 32..(b + 1) * 32];
                    for i in 0..32 {
                        out_sub[i] = (blk[2 + i] as i8 as f32) * d;
                    }
                }
            }
            GGML_TYPE_Q4_0 => {
                let n_blocks = in_dim / 32;
                let row_bytes = n_blocks * Q4_0_BLOCK_BYTES;
                let off = self.data_base + self.token_embd.offset + safe_tok * row_bytes;
                let row = &buf[off..off + row_bytes];
                for b in 0..n_blocks {
                    let blk = &row[b * Q4_0_BLOCK_BYTES..(b + 1) * Q4_0_BLOCK_BYTES];
                    let d = self.f16_lut[u16::from_le_bytes([blk[0], blk[1]]) as usize];
                    let out_sub = &mut dst[b * 32..(b + 1) * 32];
                    for i in 0..16 {
                        let byte = blk[2 + i];
                        out_sub[i] = ((byte & 0x0F) as i32 - 8) as f32 * d;
                        out_sub[i + 16] = ((byte >> 4) as i32 - 8) as f32 * d;
                    }
                }
            }
            GGML_TYPE_Q4_1 => {
                let n_blocks = in_dim / 32;
                let row_bytes = n_blocks * Q4_1_BLOCK_BYTES;
                let off = self.data_base + self.token_embd.offset + safe_tok * row_bytes;
                let row = &buf[off..off + row_bytes];
                for b in 0..n_blocks {
                    let blk = &row[b * Q4_1_BLOCK_BYTES..(b + 1) * Q4_1_BLOCK_BYTES];
                    let d = self.f16_lut[u16::from_le_bytes([blk[0], blk[1]]) as usize];
                    let m = self.f16_lut[u16::from_le_bytes([blk[2], blk[3]]) as usize];
                    let out_sub = &mut dst[b * 32..(b + 1) * 32];
                    for i in 0..16 {
                        let byte = blk[4 + i];
                        out_sub[i] = (byte & 0x0F) as f32 * d + m;
                        out_sub[i + 16] = (byte >> 4) as f32 * d + m;
                    }
                }
            }
            GGML_TYPE_Q6_K => {
                let n_blocks = in_dim / 256;
                let row_bytes = n_blocks * Q6_K_BLOCK_BYTES;
                let off = self.data_base + self.token_embd.offset + safe_tok * row_bytes;
                let row = &buf[off..off + row_bytes];
                dequantize_q6_k_row(row, dst, &self.f16_lut);
            }
            _ => dst.fill(0.0),
        }
    }

    /// Y[T, out_dim] = X[T, in_dim] * W[out_dim, in_dim]^T di atas WorkerPool persisten + AVX2!
    fn matmul_batched(&self, weight: &TensorSlice, x: &QuantizedRows, y: &mut [f32]) {
        let out_dim = weight.out_dim;
        let in_dim = weight.in_dim;
        let t_rows = x.rows;
        let n_blocks = in_dim / 32;
        let raw_w = &self.mmap.as_slice()[self.data_base + weight.offset..self.data_base + weight.offset + weight.byte_len];
        let lut: &[f32; 65536] = &self.f16_lut;
        let y_ptr = SyncMutPtr(y.as_mut_ptr());
        let w_type = weight.ggml_type;

        #[cfg(target_arch = "x86_64")]
        let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;

        self.pool.execute(|w_id, n_w| {
            let chunk = (out_dim + n_w - 1) / n_w;
            let o_start = w_id * chunk;
            let o_end = (o_start + chunk).min(out_dim);
            if o_start >= o_end {
                return;
            }

            if w_type == GGML_TYPE_Q8_0 {
                let row_bytes = n_blocks * Q8_0_BLOCK_BYTES;
                for o in o_start..o_end {
                    let w_row = &raw_w[o * row_bytes..(o + 1) * row_bytes];
                    for t in 0..t_rows {
                        let x_sc = &x.scales[t * n_blocks..(t + 1) * n_blocks];
                        let x_q = &x.quants[t * in_dim..(t + 1) * in_dim];
                        let val = if use_avx2 {
                            #[cfg(target_arch = "x86_64")]
                            unsafe {
                                dot_q8_0_q8_0_avx2(w_row, x_sc, x_q, lut)
                            }
                            #[cfg(not(target_arch = "x86_64"))]
                            {
                                dot_q8_0_q8_0_scalar(w_row, x_sc, x_q, lut)
                            }
                        } else {
                            dot_q8_0_q8_0_scalar(w_row, x_sc, x_q, lut)
                        };
                        unsafe {
                            *y_ptr.get().add(t * out_dim + o) = val;
                        }
                    }
                }
            } else if w_type == GGML_TYPE_Q4_0 {
                let row_bytes = n_blocks * Q4_0_BLOCK_BYTES;
                for o in o_start..o_end {
                    let w_row = &raw_w[o * row_bytes..(o + 1) * row_bytes];
                    for t in 0..t_rows {
                        let x_sc = &x.scales[t * n_blocks..(t + 1) * n_blocks];
                        let x_q = &x.quants[t * in_dim..(t + 1) * in_dim];
                        let val = if use_avx2 {
                            #[cfg(target_arch = "x86_64")]
                            unsafe {
                                dot_q4_0_q8_0_avx2(w_row, x_sc, x_q, lut)
                            }
                            #[cfg(not(target_arch = "x86_64"))]
                            {
                                dot_q4_0_q8_0_scalar(w_row, x_sc, x_q, lut)
                            }
                        } else {
                            dot_q4_0_q8_0_scalar(w_row, x_sc, x_q, lut)
                        };
                        unsafe {
                            *y_ptr.get().add(t * out_dim + o) = val;
                        }
                    }
                }
            } else if w_type == GGML_TYPE_Q4_1 {
                let row_bytes = n_blocks * Q4_1_BLOCK_BYTES;
                for o in o_start..o_end {
                    let w_row = &raw_w[o * row_bytes..(o + 1) * row_bytes];
                    for t in 0..t_rows {
                        let xf = &x.raw_f32[t * in_dim..(t + 1) * in_dim];
                        let val = dot_q4_1_f32(w_row, xf, lut);
                        unsafe {
                            *y_ptr.get().add(t * out_dim + o) = val;
                        }
                    }
                }
            } else if w_type == GGML_TYPE_Q6_K {
                let n_sb = in_dim / 256;
                let row_bytes = n_sb * Q6_K_BLOCK_BYTES;
                for o in o_start..o_end {
                    let w_row = &raw_w[o * row_bytes..(o + 1) * row_bytes];
                    for t in 0..t_rows {
                        let xf = &x.raw_f32[t * in_dim..(t + 1) * in_dim];
                        let val = dot_q6_k_f32(w_row, xf, lut);
                        unsafe {
                            *y_ptr.get().add(t * out_dim + o) = val;
                        }
                    }
                }
            }
        });
    }
}

#[derive(Clone, Copy)]
struct SyncMutPtr<T>(*mut T);
unsafe impl<T> Send for SyncMutPtr<T> {}
unsafe impl<T> Sync for SyncMutPtr<T> {}

impl<T> SyncMutPtr<T> {
    #[inline]
    fn get(self) -> *mut T {
        self.0
    }
}

struct QuantizedRows {
    rows: usize,
    scales: Vec<f32>,
    quants: Vec<i8>,
    raw_f32: Vec<f32>,
}

impl QuantizedRows {
    fn from_f32(x: &[f32], rows: usize, dim: usize) -> Self {
        let n_blocks = dim / 32;
        let mut scales = vec![0.0f32; rows * n_blocks];
        let mut quants = vec![0i8; rows * dim];
        for b in 0..(rows * n_blocks) {
            let sub = &x[b * 32..(b + 1) * 32];
            let mut amax = 0.0f32;
            for &v in sub {
                let a = v.abs();
                if a > amax {
                    amax = a;
                }
            }
            if amax > 0.0 {
                let d = amax / 127.0;
                let inv = 127.0 / amax;
                scales[b] = d;
                let q_sub = &mut quants[b * 32..(b + 1) * 32];
                for i in 0..32 {
                    q_sub[i] = (sub[i] * inv).round() as i8;
                }
            }
        }
        Self {
            rows,
            scales,
            quants,
            raw_f32: x[0..rows * dim].to_vec(),
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q8_0_q8_0_avx2(
    w_row: &[u8],
    x_scales: &[f32],
    x_quants: &[i8],
    lut: &[f32; 65536],
) -> f32 {
    use std::arch::x86_64::*;
    let n_blocks = x_scales.len();
    let ones_16 = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_ps();
    let w_ptr = w_row.as_ptr();
    let x_ptr = x_quants.as_ptr();

    for b in 0..n_blocks {
        let bp = w_ptr.add(b * Q8_0_BLOCK_BYTES);
        let h_bits = u16::from_le_bytes([*bp, *bp.add(1)]);
        let d = (*lut.get_unchecked(h_bits as usize)) * (*x_scales.get_unchecked(b));

        let vw = _mm256_loadu_si256(bp.add(2) as *const __m256i);
        let vx = _mm256_loadu_si256(x_ptr.add(b * 32) as *const __m256i);

        let ax = _mm256_sign_epi8(vw, vw);
        let sy = _mm256_sign_epi8(vx, vw);
        let prod16 = _mm256_maddubs_epi16(ax, sy);
        let sum32 = _mm256_madd_epi16(prod16, ones_16);
        let sum_ps = _mm256_cvtepi32_ps(sum32);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), sum_ps, acc);
    }

    let hi = _mm256_extractf128_ps(acc, 1);
    let lo = _mm256_castps256_ps128(acc);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

fn dot_q8_0_q8_0_scalar(
    w_row: &[u8],
    x_scales: &[f32],
    x_quants: &[i8],
    lut: &[f32; 65536],
) -> f32 {
    let mut sum = 0.0f32;
    for (b, &dx) in x_scales.iter().enumerate() {
        let blk = &w_row[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
        let dw = lut[u16::from_le_bytes([blk[0], blk[1]]) as usize];
        let xq = &x_quants[b * 32..(b + 1) * 32];
        let mut isum = 0i32;
        for i in 0..32 {
            isum += (blk[2 + i] as i8 as i32) * (xq[i] as i32);
        }
        sum += (dw * dx) * (isum as f32);
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q4_0_q8_0_avx2(
    w_row: &[u8],
    x_scales: &[f32],
    x_quants: &[i8],
    lut: &[f32; 65536],
) -> f32 {
    use std::arch::x86_64::*;
    let n_blocks = x_scales.len();
    let mask_low = _mm256_set1_epi8(0x0F);
    let offset_8 = _mm256_set1_epi8(8);
    let ones_16 = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_ps();
    let w_ptr = w_row.as_ptr();
    let x_ptr = x_quants.as_ptr();

    for b in 0..n_blocks {
        let bp = w_ptr.add(b * Q4_0_BLOCK_BYTES);
        let h_bits = u16::from_le_bytes([*bp, *bp.add(1)]);
        let d = (*lut.get_unchecked(h_bits as usize)) * (*x_scales.get_unchecked(b));

        let raw16 = _mm_loadu_si128(bp.add(2) as *const __m128i);
        let hi16 = _mm_srli_epi16(raw16, 4);
        let combined = _mm256_and_si256(_mm256_set_m128i(hi16, raw16), mask_low);
        let vw = _mm256_sub_epi8(combined, offset_8);
        let vx = _mm256_loadu_si256(x_ptr.add(b * 32) as *const __m256i);

        let ax = _mm256_sign_epi8(vw, vw);
        let sy = _mm256_sign_epi8(vx, vw);
        let prod16 = _mm256_maddubs_epi16(ax, sy);
        let sum32 = _mm256_madd_epi16(prod16, ones_16);
        let sum_ps = _mm256_cvtepi32_ps(sum32);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), sum_ps, acc);
    }

    let hi = _mm256_extractf128_ps(acc, 1);
    let lo = _mm256_castps256_ps128(acc);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

fn dot_q4_1_f32(w_row: &[u8], x: &[f32], lut: &[f32; 65536]) -> f32 {
    let n_blocks = x.len() / 32;
    let mut total = 0.0f32;
    for b in 0..n_blocks {
        let blk = &w_row[b * Q4_1_BLOCK_BYTES..(b + 1) * Q4_1_BLOCK_BYTES];
        let d = lut[u16::from_le_bytes([blk[0], blk[1]]) as usize];
        let m = lut[u16::from_le_bytes([blk[2], blk[3]]) as usize];
        let xb = &x[b * 32..(b + 1) * 32];
        let mut s_q = 0.0f32;
        let mut s_x = 0.0f32;
        for i in 0..16 {
            let byte = blk[4 + i];
            let x0 = xb[i];
            let x1 = xb[i + 16];
            s_q += ((byte & 0x0F) as f32) * x0 + ((byte >> 4) as f32) * x1;
            s_x += x0 + x1;
        }
        total += d * s_q + m * s_x;
    }
    total
}

fn dequantize_q6_k_row(w_row: &[u8], dst: &mut [f32], lut: &[f32; 65536]) {
    let n_sb = dst.len() / 256;
    for sb in 0..n_sb {
        let blk = &w_row[sb * Q6_K_BLOCK_BYTES..(sb + 1) * Q6_K_BLOCK_BYTES];
        let ql_all = &blk[0..128];
        let qh_all = &blk[128..192];
        let sc_all = &blk[192..208];
        let d = lut[u16::from_le_bytes([blk[208], blk[209]]) as usize];
        let out_sb = &mut dst[sb * 256..(sb + 1) * 256];

        for half in 0..2 {
            let ql = &ql_all[half * 64..(half + 1) * 64];
            let qh = &qh_all[half * 32..(half + 1) * 32];
            let sc = &sc_all[half * 8..(half + 1) * 8];
            let y = &mut out_sb[half * 128..(half + 1) * 128];
            for l in 0..32 {
                let is = l / 16;
                let q1 = (((ql[l] & 0x0F) | ((qh[l] & 0x03) << 4)) as i32) - 32;
                let q2 = (((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 0x03) << 4)) as i32) - 32;
                let q3 = (((ql[l] >> 4) | (((qh[l] >> 4) & 0x03) << 4)) as i32) - 32;
                let q4 = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 0x03) << 4)) as i32) - 32;
                y[l] = d * (sc[is] as i8 as f32) * (q1 as f32);
                y[l + 32] = d * (sc[is + 2] as i8 as f32) * (q2 as f32);
                y[l + 64] = d * (sc[is + 4] as i8 as f32) * (q3 as f32);
                y[l + 96] = d * (sc[is + 6] as i8 as f32) * (q4 as f32);
            }
        }
    }
}

fn dot_q6_k_f32(w_row: &[u8], x: &[f32], lut: &[f32; 65536]) -> f32 {
    let n_sb = x.len() / 256;
    let mut sum = 0.0f32;
    for sb in 0..n_sb {
        let blk = &w_row[sb * Q6_K_BLOCK_BYTES..(sb + 1) * Q6_K_BLOCK_BYTES];
        let ql_all = &blk[0..128];
        let qh_all = &blk[128..192];
        let sc_all = &blk[192..208];
        let d = lut[u16::from_le_bytes([blk[208], blk[209]]) as usize];
        let xb = &x[sb * 256..(sb + 1) * 256];

        for half in 0..2 {
            let ql = &ql_all[half * 64..(half + 1) * 64];
            let qh = &qh_all[half * 32..(half + 1) * 32];
            let sc = &sc_all[half * 8..(half + 1) * 8];
            let xh = &xb[half * 128..(half + 1) * 128];
            for is in 0..2 {
                let d0 = d * (sc[is] as i8 as f32);
                let d2 = d * (sc[is + 2] as i8 as f32);
                let d4 = d * (sc[is + 4] as i8 as f32);
                let d6 = d * (sc[is + 6] as i8 as f32);
                let mut s0 = 0.0f32;
                let mut s2 = 0.0f32;
                let mut s4 = 0.0f32;
                let mut s6 = 0.0f32;
                for l in (is * 16)..((is + 1) * 16) {
                    let q1 = (((ql[l] & 0x0F) | ((qh[l] & 0x03) << 4)) as i32 - 32) as f32;
                    let q2 = (((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 0x03) << 4)) as i32 - 32) as f32;
                    let q3 = (((ql[l] >> 4) | (((qh[l] >> 4) & 0x03) << 4)) as i32 - 32) as f32;
                    let q4 = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 0x03) << 4)) as i32 - 32) as f32;
                    s0 += q1 * xh[l];
                    s2 += q2 * xh[l + 32];
                    s4 += q3 * xh[l + 64];
                    s6 += q4 * xh[l + 96];
                }
                sum += d0 * s0 + d2 * s2 + d4 * s4 + d6 * s6;
            }
        }
    }
    sum
}

fn dot_q4_0_q8_0_scalar(
    w_row: &[u8],
    x_scales: &[f32],
    x_quants: &[i8],
    lut: &[f32; 65536],
) -> f32 {
    let mut sum = 0.0f32;
    for (b, &dx) in x_scales.iter().enumerate() {
        let blk = &w_row[b * Q4_0_BLOCK_BYTES..(b + 1) * Q4_0_BLOCK_BYTES];
        let dw = lut[u16::from_le_bytes([blk[0], blk[1]]) as usize];
        let xq = &x_quants[b * 32..(b + 1) * 32];
        let mut isum = 0i32;
        for i in 0..16 {
            let byte = blk[2 + i];
            let w0 = (byte & 0x0F) as i32 - 8;
            let w1 = (byte >> 4) as i32 - 8;
            isum += w0 * (xq[i] as i32) + w1 * (xq[i + 16] as i32);
        }
        sum += (dw * dx) * (isum as f32);
    }
    sum
}

#[inline]
fn dot_f32_fast(a: &[f32], b: &[f32]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let chunks = a.len() / 4;
    for i in 0..chunks {
        let k = i * 4;
        s0 += a[k] * b[k];
        s1 += a[k + 1] * b[k + 1];
        s2 += a[k + 2] * b[k + 2];
        s3 += a[k + 3] * b[k + 3];
    }
    for k in (chunks * 4)..a.len() {
        s0 += a[k] * b[k];
    }
    (s0 + s1) + (s2 + s3)
}

#[inline]
fn add_inplace(dst: &mut [f32], src: &[f32]) {
    for (a, &b) in dst.iter_mut().zip(src.iter()) {
        *a += b;
    }
}

fn rmsnorm_rows(x: &[f32], w: &[f32], y: &mut [f32], rows: usize, dim: usize, eps: f32) {
    let inv_d = 1.0 / (dim as f32);
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let yr = &mut y[r * dim..(r + 1) * dim];
        let sq = dot_f32_fast(xr, xr);
        let ir = 1.0 / (sq * inv_d + eps).sqrt();
        for i in 0..dim {
            yr[i] = (xr[i] * ir) * w[i];
        }
    }
}

fn rmsnorm_inplace(x: &mut [f32], w: &[f32], rows: usize, dim: usize, eps: f32) {
    let inv_d = 1.0 / (dim as f32);
    for r in 0..rows {
        let xr = &mut x[r * dim..(r + 1) * dim];
        let mut sq = 0.0f32;
        for &v in xr.iter() {
            sq += v * v;
        }
        let ir = 1.0 / (sq * inv_d + eps).sqrt();
        for i in 0..dim {
            xr[i] = (xr[i] * ir) * w[i];
        }
    }
}

struct RopeCache {
    cos: Vec<f32>,
    sin: Vec<f32>,
    half: usize,
}

impl RopeCache {
    #[inline]
    fn apply(&self, vec: &mut [f32], pos: usize) {
        let h = self.half;
        let c = &self.cos[pos * h..(pos + 1) * h];
        let s = &self.sin[pos * h..(pos + 1) * h];
        for i in 0..h {
            let x0 = vec[i];
            let x1 = vec[i + h];
            vec[i] = x0 * c[i] - x1 * s[i];
            vec[i + h] = x1 * c[i] + x0 * s[i];
        }
    }
}

fn build_rope_cache(head_dim: usize, max_pos: usize, theta: f32) -> RopeCache {
    let half = head_dim / 2;
    let mut inv = vec![0.0f32; half];
    for i in 0..half {
        inv[i] = 1.0 / theta.powf((2 * i) as f32 / (head_dim as f32));
    }
    let mut cos = vec![0.0f32; max_pos * half];
    let mut sin = vec![0.0f32; max_pos * half];
    for p in 0..max_pos {
        for i in 0..half {
            let ang = (p as f32) * inv[i];
            cos[p * half + i] = ang.cos();
            sin[p * half + i] = ang.sin();
        }
    }
    RopeCache { cos, sin, half }
}

/// Mendeteksi pengulangan pendek 3x beruntun (mis. ````markdown\n```markdown\n```markdown\n``).
fn has_triple_short_loop(ids: &[usize]) -> bool {
    let n = ids.len();
    for pat_len in 2..=12 {
        if n >= pat_len * 3 {
            let a = &ids[n - pat_len * 3..n - pat_len * 2];
            let b = &ids[n - pat_len * 2..n - pat_len];
            let c = &ids[n - pat_len..n];
            if a == b && b == c {
                return true;
            }
        }
    }
    false
}

/// Mendeteksi pengulangan persis n-gram terbaru di dalam jendela lookback untuk memutus loop `<think>` atau jawaban.
fn has_recent_ngram_loop(ids: &[usize], ngram: usize, lookback: usize) -> bool {
    if ids.len() < ngram * 2 {
        return false;
    }
    let tail = &ids[ids.len() - ngram..];
    let search_end = ids.len() - ngram;
    let search_start = search_end.saturating_sub(lookback);
    if search_end <= search_start + ngram {
        return false;
    }
    ids[search_start..search_end]
        .windows(ngram)
        .any(|w| w == tail)
}

#[allow(clippy::too_many_arguments)]
fn sample_qwen_token(
    logits: &mut [f32],
    seen: &[usize],
    eos_id: usize,
    im_end_id: usize,
    pad_id: usize,
    im_start_id: usize,
    temperature: f32,
    top_p: f32,
    top_k: usize,
    rep_penalty: f32,
    rng: &mut XorShift64,
) -> usize {
    if pad_id < logits.len() && pad_id != eos_id && pad_id != im_end_id {
        logits[pad_id] = f32::NEG_INFINITY;
    }
    if im_start_id < logits.len() {
        logits[im_start_id] = f32::NEG_INFINITY;
    }

    if rep_penalty > 1.0 && !seen.is_empty() {
        let start = seen.len().saturating_sub(96);
        let mut uniq: Vec<usize> = Vec::with_capacity(96);
        for &tok in &seen[start..] {
            if tok == eos_id || tok == im_end_id || uniq.contains(&tok) {
                continue;
            }
            uniq.push(tok);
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
        let mut best_i = im_end_id;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return best_i;
    }

    // Fast O(V) top-k heapless filter supaya vocab 151.936 disaring instan (< 0.1 ms)!
    let k_cap = top_k.max(1);
    let mut top: Vec<(usize, f32)> = Vec::with_capacity(k_cap + 1);
    let mut min_top = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if !v.is_finite() || (top.len() == k_cap && v <= min_top) {
            continue;
        }
        if top.len() < k_cap {
            top.push((i, v));
            if top.len() == k_cap {
                min_top = top.iter().map(|x| x.1).fold(f32::INFINITY, f32::min);
            }
        } else {
            if let Some((min_pos, _)) = top
                .iter()
                .enumerate()
                .min_by(|a, b| a.1 .1.partial_cmp(&b.1 .1).unwrap_or(std::cmp::Ordering::Equal))
            {
                top[min_pos] = (i, v);
                min_top = top.iter().map(|x| x.1).fold(f32::INFINITY, f32::min);
            }
        }
    }

    top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    if top.is_empty() {
        return im_end_id;
    }

    let inv_t = 1.0 / temperature;
    let max_l = top[0].1 * inv_t;
    let mut probs: Vec<(usize, f32)> = top
        .into_iter()
        .map(|(i, l)| (i, (l * inv_t - max_l).exp()))
        .collect();
    let sum: f32 = probs.iter().map(|x| x.1).sum();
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

    let renorm: f32 = probs.iter().map(|x| x.1).sum();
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

// ============================================================================
// 4. PEMBACA FORMAT BINER GGUF v3 & UTILITAS F16
// ============================================================================

fn compute_tensor_bytes(ggml_type: u32, n_elems: usize) -> Result<usize, String> {
    match ggml_type {
        GGML_TYPE_F32 => Ok(n_elems * 4),
        GGML_TYPE_F16 => Ok(n_elems * 2),
        GGML_TYPE_Q8_0 => Ok((n_elems / 32) * Q8_0_BLOCK_BYTES),
        GGML_TYPE_Q4_0 => Ok((n_elems / 32) * Q4_0_BLOCK_BYTES),
        GGML_TYPE_Q4_1 => Ok((n_elems / 32) * Q4_1_BLOCK_BYTES),
        GGML_TYPE_Q6_K => Ok((n_elems / 256) * Q6_K_BLOCK_BYTES),
        other => Err(format!("Tipe kuantisasi GGML {} belum didukung oleh engine Rust", other)),
    }
}

fn decode_1d_weights(
    raw: &[u8],
    ggml_type: u32,
    len: usize,
    lut: &[f32; 65536],
) -> Result<Vec<f32>, String> {
    let mut out = Vec::with_capacity(len);
    match ggml_type {
        GGML_TYPE_F32 => {
            for chunk in raw.chunks_exact(4).take(len) {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
        }
        GGML_TYPE_F16 => {
            for chunk in raw.chunks_exact(2).take(len) {
                out.push(lut[u16::from_le_bytes([chunk[0], chunk[1]]) as usize]);
            }
        }
        _ => return Err(format!("Tipe 1D norm tidak didukung: {}", ggml_type)),
    }
    Ok(out)
}

fn rd_u32(buf: &[u8], cur: &mut usize) -> Result<u32, String> {
    if *cur + 4 > buf.len() {
        return Err("EOF saat membaca u32 GGUF".to_string());
    }
    let v = u32::from_le_bytes([buf[*cur], buf[*cur + 1], buf[*cur + 2], buf[*cur + 3]]);
    *cur += 4;
    Ok(v)
}

fn rd_u64(buf: &[u8], cur: &mut usize) -> Result<u64, String> {
    if *cur + 8 > buf.len() {
        return Err("EOF saat membaca u64 GGUF".to_string());
    }
    let mut b = [0u8; 8];
    b.copy_from_slice(&buf[*cur..*cur + 8]);
    *cur += 8;
    Ok(u64::from_le_bytes(b))
}

fn rd_gguf_str(buf: &[u8], cur: &mut usize) -> Result<String, String> {
    let ln = rd_u64(buf, cur)? as usize;
    if *cur + ln > buf.len() {
        return Err("EOF saat membaca string GGUF".to_string());
    }
    let s = String::from_utf8_lossy(&buf[*cur..*cur + ln]).to_string();
    *cur += ln;
    Ok(s)
}

fn skip_gguf_val(buf: &[u8], cur: &mut usize, vtype: u32) -> Result<(), String> {
    match vtype {
        0 | 1 | 7 => *cur += 1,
        2 | 3 => *cur += 2,
        4 | 5 | 6 => *cur += 4,
        10 | 11 | 12 => *cur += 8,
        8 => {
            let _ = rd_gguf_str(buf, cur)?;
        }
        9 => {
            let atype = rd_u32(buf, cur)?;
            let alen = rd_u64(buf, cur)? as usize;
            for _ in 0..alen {
                skip_gguf_val(buf, cur, atype)?;
            }
        }
        other => return Err(format!("Tipe KV GGUF tidak dikenal: {}", other)),
    }
    Ok(())
}

fn rd_gguf_str_val(buf: &[u8], cur: &mut usize, vtype: u32) -> Result<String, String> {
    if vtype == 8 {
        rd_gguf_str(buf, cur)
    } else {
        skip_gguf_val(buf, cur, vtype)?;
        Ok(String::new())
    }
}

fn rd_gguf_usize_val(buf: &[u8], cur: &mut usize, vtype: u32) -> Result<usize, String> {
    match vtype {
        0 => {
            let v = buf[*cur] as usize;
            *cur += 1;
            Ok(v)
        }
        2 => {
            let v = u16::from_le_bytes([buf[*cur], buf[*cur + 1]]) as usize;
            *cur += 2;
            Ok(v)
        }
        4 | 5 => Ok(rd_u32(buf, cur)? as usize),
        10 | 11 => Ok(rd_u64(buf, cur)? as usize),
        _ => {
            skip_gguf_val(buf, cur, vtype)?;
            Ok(0)
        }
    }
}

fn rd_gguf_f32_val(buf: &[u8], cur: &mut usize, vtype: u32) -> Result<f32, String> {
    if vtype == 6 {
        let bits = rd_u32(buf, cur)?;
        Ok(f32::from_bits(bits))
    } else if vtype == 12 {
        let bits = rd_u64(buf, cur)?;
        Ok(f64::from_bits(bits) as f32)
    } else {
        skip_gguf_val(buf, cur, vtype)?;
        Ok(0.0)
    }
}

fn rd_gguf_str_array(buf: &[u8], cur: &mut usize, vtype: u32) -> Result<Vec<String>, String> {
    if vtype != 9 {
        skip_gguf_val(buf, cur, vtype)?;
        return Ok(Vec::new());
    }
    let atype = rd_u32(buf, cur)?;
    let alen = rd_u64(buf, cur)? as usize;
    let mut out = Vec::with_capacity(alen);
    for _ in 0..alen {
        out.push(rd_gguf_str_val(buf, cur, atype)?);
    }
    Ok(out)
}

fn rd_gguf_i32_array(buf: &[u8], cur: &mut usize, vtype: u32) -> Result<Vec<i32>, String> {
    if vtype != 9 {
        skip_gguf_val(buf, cur, vtype)?;
        return Ok(Vec::new());
    }
    let atype = rd_u32(buf, cur)?;
    let alen = rd_u64(buf, cur)? as usize;
    let mut out = Vec::with_capacity(alen);
    for _ in 0..alen {
        let v = match atype {
            4 | 5 => rd_u32(buf, cur)? as i32,
            0 | 1 => {
                let x = buf[*cur] as i8 as i32;
                *cur += 1;
                x
            }
            _ => {
                skip_gguf_val(buf, cur, atype)?;
                1
            }
        };
        out.push(v);
    }
    Ok(out)
}

fn f16_to_f32(h: u16) -> f32 {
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

struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0xCAFE_BABE_8765_4321 } else { seed },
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
}
