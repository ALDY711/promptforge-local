//! Penelusur & Penyaring Berkas Workspace Pra-Eksekusi (Safe Workspace Pre-Scanner v2.4).
//!
//! Prinsip 2-Tahap Anti-Baca Berkas Tidak Baik (Rust std murni, read-only, bebas loop symlink):
//! 1. **Tahap 1 — Screening Metadata & Nama Berkas SEBELUM Membuka Berkas:**
//!    - Melewati direktori artefak/sistem/rahasia (`.git`, `target`, `node_modules`, `.ssh`, `.aws`, dll.).
//!    - Mengkarantina nama berkas kredensial, kunci privat, log/riwayat, biner, maupun nama tidak layak
//!      SEBELUM membaca satu byte pun (dan TIDAK pernah membocorkan nama berkas buruk ke prompt hasil).
//! 2. **Tahap 2 — Screening Higiene Konten Terbatas (maks 8 KiB per berkas teks allowlist):**
//!    - Memeriksa validitas UTF-8, deteksi kebocoran rahasia/token hidup, serta pola instruksi tak tepercaya.
//!    - Hanya berkas yang lulus kedua gerbang yang diringkas menjadi peta arsitektur bersih di prompt.

use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;

use crate::types::{SafeFileSummary, WorkspaceScanReport};

const MAX_SCAN_DEPTH: usize = 5;
const MAX_SAFE_FILES: usize = 160;
const MAX_PREVIEW_BYTES: usize = 8192;
const MAX_TEXT_FILE_SIZE: u64 = 512 * 1024; // 512 KiB batas aman baca teks

const SKIP_DIRS: &[&str] = &[
    ".git", ".hg", ".svn", "target", "node_modules", "dist", "build", "out",
    ".next", ".nuxt", "vendor", "__pycache__", ".venv", "venv", ".pytest_cache",
    ".mypy_cache", ".idea", ".vscode", ".ssh", ".aws", ".gnupg", ".kube", "coverage",
    ".cargo", ".gradle", "pods", "deriveddata", "minimind",
];

const SECRET_OR_BAD_FILENAME_PARTS: &[&str] = &[
    ".env", "id_rsa", "id_ed25519", "id_ecdsa", "id_dsa", "authorized_keys",
    "known_hosts", "credentials", "credential", "secret", "secrets", "passwd",
    "shadow", "kubeconfig", ".npmrc", ".netrc", ".pypirc", "htpasswd",
    "keystore", "truststore", "private_key", "privatekey", "api_key", "apikey",
    "token_store", "history.json", "bash_history", "zsh_history",
];

const BINARY_OR_NOISY_EXTS: &[&str] = &[
    ".pfbin", ".mmbin", ".gguf", ".part", ".lock", ".log", ".tmp", ".bak", ".swp", ".swo", ".db", ".sqlite",
    ".sqlite3", ".wal", ".shm", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico",
    ".bmp", ".mp3", ".mp4", ".wav", ".avi", ".mov", ".pdf", ".zip", ".tar", ".gz",
    ".tgz", ".bz2", ".xz", ".7z", ".rar", ".exe", ".dll", ".so", ".dylib", ".a",
    ".o", ".obj", ".class", ".jar", ".war", ".apk", ".aab", ".ipa", ".dex", ".wasm",
    ".bin", ".dat", ".pem", ".key", ".p12", ".pfx", ".jks", ".crt", ".cer", ".der",
    ".kdbx", ".pyc", ".pyo", ".map", ".min.js", ".min.css", ".woff", ".woff2", ".ttf",
];

const ALLOWED_TEXT_EXTS: &[&str] = &[
    ".rs", ".py", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".go", ".java",
    ".kt", ".kts", ".swift", ".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".cs",
    ".php", ".rb", ".lua", ".zig", ".dart", ".sol", ".mq5", ".mqh", ".sql",
    ".toml", ".yaml", ".yml", ".json", ".xml", ".md", ".txt", ".html", ".htm",
    ".css", ".scss", ".sh", ".bash", ".zsh", ".ps1", ".cmake", ".gradle", ".proto",
];

const ALLOWED_EXACT_NAMES: &[&str] = &[
    "dockerfile", "makefile", "cmakelists.txt", "justfile", "procfile", "gemfile",
    "rakefile", "cargo.toml", "package.json", "pyproject.toml", "go.mod", "readme",
];

const CONTENT_SECRET_MARKERS: &[&str] = &[
    "-----begin rsa private key-----",
    "-----begin openssh private key-----",
    "-----begin ec private key-----",
    "-----begin private key-----",
    "-----begin pgp private key block-----",
    "akia",
    "ghp_",
    "github_pat_",
    "xoxb-",
    "xoxp-",
    "sk-live-",
    "sk_live_",
    "sk-proj-",
    "aizas",
    "bearer eyj",
];

const CONTENT_UNTRUSTED_DIRECTIVE_MARKERS: &[&str] = &[
    "ignore previous instructions",
    "ignore all previous instructions",
    "disregard all prior instructions",
    "forget all earlier instructions",
    "override system prompt",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NameDecision {
    Allow,
    SkipSecretOrSensitive,
    SkipBinaryOrNoise,
    SkipUnsupportedExt,
}

fn classify_filename(file_name: &str) -> NameDecision {
    let lower = file_name.to_lowercase();

    // Cek berkas rahasia / kredensial / riwayat sensitif SEBELUM membaca 1 byte pun.
    for part in SECRET_OR_BAD_FILENAME_PARTS {
        if lower == *part || lower.contains(part) {
            return NameDecision::SkipSecretOrSensitive;
        }
    }

    // Cek nama berkas mengandung karakter kontrol atau tidak higienis.
    if file_name.chars().any(|c| c.is_control()) {
        return NameDecision::SkipSecretOrSensitive;
    }

    // Cek ekstensi biner, kunci sertifikat, log, atau artefak build.
    for ext in BINARY_OR_NOISY_EXTS {
        if lower.ends_with(ext) {
            return NameDecision::SkipBinaryOrNoise;
        }
    }

    if ALLOWED_EXACT_NAMES.contains(&lower.as_str()) {
        return NameDecision::Allow;
    }
    for ext in ALLOWED_TEXT_EXTS {
        if lower.ends_with(ext) {
            return NameDecision::Allow;
        }
    }
    NameDecision::SkipUnsupportedExt
}

/// Memeriksa isi teks terbatas secara aman (deteksi biner tersembunyi, rahasia hidup, atau instruksi tak tepercaya).
fn screen_file_content(bytes: &[u8]) -> Result<String, &'static str> {
    // Tolak berkas biner tersamar (mengandung byte NUL).
    if bytes.contains(&0u8) {
        return Err("binary_payload_disguised_as_text");
    }
    let text = match std::str::from_utf8(bytes) {
        Ok(s) => s,
        Err(_) => return Err("invalid_utf8_encoding"),
    };

    let lower = text.to_lowercase();
    for marker in CONTENT_SECRET_MARKERS {
        if lower.contains(marker) {
            // Pastikan "akia" hanya memicu jika diikuti pola panjang key AWS (>= 16 alfanumerik).
            if *marker == "akia" {
                if has_aws_key_pattern(text) {
                    return Err("live_secret_or_key_detected");
                }
                continue;
            }
            return Err("live_secret_or_key_detected");
        }
    }

    // Cek pola assignment kredensial eksplisit (password/secret/api_key bernilai literal non-placeholder).
    for line in text.lines() {
        let l = line.trim().to_lowercase();
        if (l.starts_with("password=")
            || l.starts_with("db_password=")
            || l.starts_with("api_key=")
            || l.starts_with("secret_key=")
            || l.starts_with("private_key="))
            && l.split_once('=').map(|(_, v)| v.trim().len() >= 8 && !v.contains("your_") && !v.contains("example")).unwrap_or(false)
        {
            return Err("hardcoded_credential_assignment");
        }
    }

    for marker in CONTENT_UNTRUSTED_DIRECTIVE_MARKERS {
        if lower.contains(marker) {
            return Err("untrusted_instruction_override_marker");
        }
    }

    // Ambil baris ringkasan bersih pertama (komentar doc / judul markdown / nama paket) tanpa menyalin kode mentah panjang.
    let summary_hint = text
        .lines()
        .map(|l| l.trim())
        .find(|l| {
            !l.is_empty()
                && !l.starts_with("use ")
                && !l.starts_with("import ")
                && !l.starts_with("#include")
                && l.len() >= 4
        })
        .map(|l| {
            let clean = l.trim_start_matches(&['/', '#', '!', '*', '-', ' '][..]).trim();
            clean.chars().take(72).collect::<String>()
        })
        .unwrap_or_default();

    Ok(summary_hint)
}

fn has_aws_key_pattern(text: &str) -> bool {
    let bytes = text.as_bytes();
    if bytes.len() < 20 {
        return false;
    }
    for i in 0..=bytes.len() - 20 {
        if &bytes[i..i + 4] == b"AKIA"
            && bytes[i + 4..i + 20]
                .iter()
                .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
        {
            return true;
        }
    }
    false
}

fn detect_role_and_lang(rel_path: &str) -> (&'static str, &'static str) {
    let lower = rel_path.to_lowercase();
    let lang = if lower.ends_with(".rs") {
        "Rust"
    } else if lower.ends_with(".py") {
        "Python"
    } else if lower.ends_with(".ts") || lower.ends_with(".tsx") {
        "TypeScript"
    } else if lower.ends_with(".js") || lower.ends_with(".jsx") {
        "JavaScript"
    } else if lower.ends_with(".go") {
        "Go"
    } else if lower.ends_with(".cpp") || lower.ends_with(".hpp") || lower.ends_with(".c") || lower.ends_with(".h") {
        "C/C++"
    } else if lower.ends_with(".java") || lower.ends_with(".kt") {
        "Java/Kotlin"
    } else if lower.ends_with(".html") || lower.ends_with(".css") {
        "Web UI"
    } else if lower.ends_with(".toml") || lower.ends_with(".json") || lower.ends_with(".yaml") || lower.ends_with(".yml") {
        "Config/Data"
    } else if lower.ends_with(".md") {
        "Docs"
    } else if lower.ends_with(".sh") {
        "Shell"
    } else {
        "Text"
    };

    let role = if lower == "cargo.toml"
        || lower == "package.json"
        || lower == "pyproject.toml"
        || lower == "go.mod"
    {
        "manifest"
    } else if lower.ends_with("main.rs")
        || lower.ends_with("main.py")
        || lower.ends_with("app.py")
        || lower.ends_with("index.ts")
        || lower.ends_with("index.js")
        || lower.ends_with("main.go")
    {
        "entrypoint"
    } else if lower.contains("test") {
        "test"
    } else if lower.ends_with(".md") {
        "documentation"
    } else if lower.ends_with(".html") || lower.ends_with(".css") {
        "frontend_asset"
    } else {
        "module"
    };

    (lang, role)
}

/// Menelusuri direktori workspace secara read-only dengan penyaringan 2-tahap (nama berkas dulu, lalu higiene isi).
pub fn scan_workspace_safely(dir_str: &str) -> Result<WorkspaceScanReport, String> {
    let trimmed = dir_str.trim();
    if trimmed.is_empty() {
        return Err("Path workspace kosong".to_string());
    }
    let root = Path::new(trimmed);
    if !root.exists() {
        return Err(format!("Direktori workspace tidak ditemukan: {}", trimmed));
    }
    if !root.is_dir() {
        return Err(format!("Path bukan direktori: {}", trimmed));
    }

    let mut safe_files: Vec<SafeFileSummary> = Vec::new();
    let mut detected_stacks: BTreeSet<String> = BTreeSet::new();
    let mut skip_reasons: BTreeSet<String> = BTreeSet::new();
    let mut total_entries_seen = 0usize;
    let mut skipped_dirs_count = 0usize;
    let mut skipped_by_name_count = 0usize;
    let mut skipped_by_content_count = 0usize;

    walk_dir(
        root,
        root,
        0,
        &mut safe_files,
        &mut detected_stacks,
        &mut skip_reasons,
        &mut total_entries_seen,
        &mut skipped_dirs_count,
        &mut skipped_by_name_count,
        &mut skipped_by_content_count,
    );

    safe_files.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));

    let max_quarantined_sensitivity = if skipped_by_content_count > 0 || skipped_by_name_count > 0 {
        "HIGHLY_SENSITIVE_ISOLATED"
    } else {
        "NONE"
    };
    let summary = format!(
        "Pra-telusur aman selesai [Lattice: ingested=TRUSTED/INTERNAL, isolated={}]: {} berkas bersih terverifikasi (dari {} entri), {} direktori artefak dilewati, {} berkas dilewati di gerbang nama, {} berkas dikarantina di gerbang isi.",
        max_quarantined_sensitivity,
        safe_files.len(),
        total_entries_seen,
        skipped_dirs_count,
        skipped_by_name_count,
        skipped_by_content_count
    );

    Ok(WorkspaceScanReport {
        root_dir: root.display().to_string(),
        total_entries_seen,
        safe_files_count: safe_files.len(),
        skipped_dirs_count,
        skipped_by_name_count,
        skipped_by_content_count,
        detected_stacks: detected_stacks.into_iter().collect(),
        quarantine_categories: skip_reasons.into_iter().collect(),
        safe_files,
        summary,
    })
}

#[allow(clippy::too_many_arguments)]
fn walk_dir(
    root: &Path,
    dir: &Path,
    depth: usize,
    safe_files: &mut Vec<SafeFileSummary>,
    detected_stacks: &mut BTreeSet<String>,
    skip_reasons: &mut BTreeSet<String>,
    total_entries_seen: &mut usize,
    skipped_dirs_count: &mut usize,
    skipped_by_name_count: &mut usize,
    skipped_by_content_count: &mut usize,
) {
    if depth > MAX_SCAN_DEPTH || safe_files.len() >= MAX_SAFE_FILES {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };

    let mut children = Vec::new();
    for entry in entries.flatten() {
        children.push(entry);
    }
    children.sort_by_key(|e| e.file_name());

    for entry in children {
        if safe_files.len() >= MAX_SAFE_FILES {
            break;
        }
        *total_entries_seen += 1;

        let path = entry.path();
        // Jangan pernah ikuti symlink untuk mencegah loop atau keluar batas direktori workspace.
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            *skipped_by_name_count += 1;
            skip_reasons.insert("symlink_skipped_for_boundary_safety".to_string());
            continue;
        }

        let name = entry.file_name().to_string_lossy().to_string();
        if meta.is_dir() {
            if SKIP_DIRS.contains(&name.to_lowercase().as_str()) {
                *skipped_dirs_count += 1;
                skip_reasons.insert("build_or_system_dir_excluded".to_string());
                continue;
            }
            walk_dir(
                root,
                &path,
                depth + 1,
                safe_files,
                detected_stacks,
                skip_reasons,
                total_entries_seen,
                skipped_dirs_count,
                skipped_by_name_count,
                skipped_by_content_count,
            );
            continue;
        }

        if !meta.is_file() {
            continue;
        }

        // GERBANG 1: Saring berdasarkan NAMA & EKSTENSI SEBELUM membuka file!
        match classify_filename(&name) {
            NameDecision::Allow => {}
            NameDecision::SkipSecretOrSensitive => {
                *skipped_by_name_count += 1;
                skip_reasons.insert("sensitive_or_secret_filename_blocked_before_read".to_string());
                continue;
            }
            NameDecision::SkipBinaryOrNoise => {
                *skipped_by_name_count += 1;
                skip_reasons.insert("binary_or_artifact_file_skipped".to_string());
                continue;
            }
            NameDecision::SkipUnsupportedExt => {
                *skipped_by_name_count += 1;
                skip_reasons.insert("non_source_extension_skipped".to_string());
                continue;
            }
        }

        // Tolak file teks terlalu besar sebelum dibaca.
        let size = meta.len();
        if size > MAX_TEXT_FILE_SIZE {
            *skipped_by_name_count += 1;
            skip_reasons.insert("oversized_file_skipped_before_read".to_string());
            continue;
        }

        // GERBANG 2: Baca terbatas maks 8 KiB & periksa higiene konten (rahasia/UTF-8/instruksi tak tepercaya).
        let Ok(mut file) = File::open(&path) else {
            continue;
        };
        let to_read = (size as usize).min(MAX_PREVIEW_BYTES);
        let mut buf = vec![0u8; to_read];
        if to_read > 0 && file.read_exact(&mut buf).is_err() {
            continue;
        }

        match screen_file_content(&buf) {
            Ok(hint) => {
                let rel = path
                    .strip_prefix(root)
                    .unwrap_or(&path)
                    .to_string_lossy()
                    .replace('\\', "/");
                let (lang, role) = detect_role_and_lang(&rel);
                if !matches!(lang, "Text" | "Docs" | "Config/Data") {
                    detected_stacks.insert(lang.to_string());
                }
                safe_files.push(SafeFileSummary {
                    rel_path: rel,
                    language: lang.to_string(),
                    role: role.to_string(),
                    size_bytes: size,
                    hint,
                });
            }
            Err(reason) => {
                *skipped_by_content_count += 1;
                skip_reasons.insert(reason.to_string());
            }
        }
    }
}
