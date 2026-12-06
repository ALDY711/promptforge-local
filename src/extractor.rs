//! Ekstraktor entitas lintas 20 domain (IT, Hardware/IoT, Game Dev, Bisnis, Keuangan,
//! Pendidikan, Sains, Kreatif, Kuliner, Hukum/SOP, Otomasi) serta analisis celah konteks.

use crate::normalizer::extract_salient_keyphrases;
use crate::types::ExtractedEntities;

const TECH_CATALOG: &[(&str, &[&str])] = &[
    ("Rust", &["rust", "cargo", "rustc", "crate"]),
    ("Python", &["python", "python3", "pip", "pytest"]),
    ("FastAPI / Flask / Django", &["fastapi", "uvicorn", "flask", "django"]),
    ("JavaScript / TypeScript", &["javascript", "vanilla js", "typescript", "tsx"]),
    ("Node.js / Express / NestJS", &["nodejs", "node.js", "express", "nestjs"]),
    ("React / Next.js / Vue / Svelte", &["react", "reactjs", "nextjs", "next.js", "vue", "vuejs", "svelte"]),
    ("HTML / CSS / Tailwind", &["html", "html5", "css", "css3", "tailwind"]),
    ("C / C++", &["c++", "cpp", "c++20", "c++17", "msvc", "embedded c"]),
    ("C# / .NET", &["c#", "csharp", "dotnet", "asp.net"]),
    ("Go (Golang)", &["golang", "go language"]),
    ("Java / Kotlin / Swift", &["java", "spring boot", "kotlin", "jetpack compose", "swift", "swiftui"]),
    ("Flutter / Dart", &["flutter", "dart", "riverpod"]),
    ("PHP / Laravel", &["php", "laravel"]),
    ("SQL (SQLite/PostgreSQL/MySQL)", &["sqlite", "sqlite3", "postgres", "postgresql", "mysql", "mariadb", "sql"]),
    ("Redis / MongoDB / RabbitMQ", &["redis", "mongodb", "mongo", "rabbitmq"]),
    ("GraphQL / gRPC / REST API", &["graphql", "grpc", "rest api", "restful", "endpoint api", "api endpoint", "web api", "http api"]),
    ("Local ML / Neural MLP / TF-IDF", &["tf-idf", "tfidf", "scikit-learn", "sklearn", "naive bayes", "neural", "mlp", "machine learning", "bm25"]),
    ("Ollama / llama.cpp / GGUF", &["ollama", "llama.cpp", "gguf", "llama-server", "slm"]),
    ("Local AI / LLM / Prompting", &["ai lokal", "local ai", "llm lokal", "local llm", "prompt"]),
    ("Antigravity / MCP / Plugins / Swarm", &["antigravity", "agy", "mcp", "skill.md", "plugin", "run_workflow", "swarm", "conversationservice"]),
    ("Unreal / Unity / Source 2 / Godot", &["unreal", "unreal engine", "ue4", "ue5", "gnames", "gobjects", "uworld", "unity", "il2cpp", "mono", "source 2", "godot", "gdscript"]),
    ("DirectX / Vulkan / OpenGL / Shaders", &["directx", "d3d9", "d3d11", "d3d12", "dxgi", "vulkan", "opengl", "imgui", "glsl", "hlsl", "shader"]),
    ("Android APK / Smali / Frida / Keystore", &["apk", "aab", "smali", "dalvik", "dex", "apktool", "jadx", "zipalign", "apksigner", "frida", "keystore", "network_security_config"]),
    ("Arduino / ESP32 / STM32 / Raspberry Pi", &["arduino", "esp32", "esp8266", "stm32", "rp2040", "raspberry pi", "mikrokontroler", "freertos", "esp-idf", "micropython"]),
    ("IoT Protocols & Sensors", &["dht22", "bme280", "i2c", "spi", "uart", "mqtt", "lora", "ble", "pwm", "pid", "rfid", "mosfet", "pcb", "kicad"]),
    ("MQL5 / Quantitative SMC Analytics", &["mql5", "mt5", "metatrader", "smart money concepts", "smc", "order block", "choch", "fvg", "backtest", "backtesting", "sharpe", "monte carlo"]),
    ("Docker / Kubernetes / Terraform / Cloud IAM", &["docker", "dockerfile", "kubernetes", "k8s", "kubelet", "etcd", "rbac", "terraform", "ansible", "nginx", "caddy", "iam", "imdsv2", "sbom"]),
    ("Bash / PowerShell / FFmpeg / n8n", &["bash", "powershell", "ffmpeg", "n8n", "cron", "systemd", "rsync", "jq", "awk"]),
    ("Excel / Google Sheets / LaTeX", &["excel", "google sheets", "spreadsheet", "vlookup", "xlookup", "latex"]),
    ("Solidity / Solana SPL / Web3 DeFi", &["solidity", "smart contract", "evm", "foundry", "erc4626", "reentrancy", "solana", "spl", "token-2022"]),
    ("Identity & Enterprise (Entra/Okta/SAML)", &["entra id", "m365", "okta", "saml", "sharepoint", "vcenter", "vsphere", "ntlm", "active directory"]),
    ("Digital Marketing / Social Media", &["tiktok", "instagram", "youtube", "seo", "copywriting", "funnel", "marketplace", "shopee", "tokopedia"]),
    ("Finance / Accounting / Valuation", &["hpp", "bep", "roi", "npv", "irr", "cashflow", "arus kas", "laba rugi", "neraca", "kpr", "reksa dana", "saham"]),
    ("Legal / SOP / Licensing", &["sop", "nda", "sla", "mou", "kontrak", "uu pdp", "lisensi", "mit", "gpl", "apache"]),
    ("Culinary / Nutrition / Fitness", &["resep", "bumbu", "sourdough", "v60", "kalori", "protein", "kalistenik", "workout", "meal prep"]),
];

const PLATFORM_CATALOG: &[(&str, &[&str])] = &[
    ("Linux", &["linux", "ubuntu", "debian", "kali", "bash", "systemd"]),
    ("Windows x64", &["windows", "windows 11", "win32", "win64", "pe format"]),
    ("Android", &["android", "apk", "smali", "dex", "logcat"]),
    ("iOS / macOS", &["ios", "macos", "xcode", "ipa"]),
    ("Web Browser / UI", &["browser", "peramban", "web ui", "web app", "frontend", "dashboard", "landing page"]),
    ("Mobile Compact Viewport", &["mobile", "hp", "smartphone", "320px", "360px", "384px", "412px", "galaxy a55", "responsif"]),
    ("Embedded / Hardware", &["breadboard", "pcb", "gpio", "sensor", "baterai", "mikrokontroler"]),
    ("CPU-Only / Lightweight", &["ringan", "lightweight", "cpu-only", "tanpa gpu", "hemat ram", "low ram"]),
    ("Offline / Local-First", &["lokal", "local", "offline", "tanpa internet", "localhost", "air-gapped"]),
];

const TOOL_CATALOG: &[(&str, &[&str])] = &[
    ("XML Structure", &["xml"]),
    ("JSON", &["json"]),
    ("Markdown", &["markdown", ".md"]),
    ("YAML / TOML / CSV", &["yaml", "toml", "csv"]),
    ("CMake / Cargo / Gradle", &["cmake", "cargo", "gradle"]),
    ("CLI / Terminal / REPL", &["cli", "terminal", "command line", "repl"]),
    ("JWT / OAuth2 / Cryptography", &["jwt", "oauth", "oauth2", "oidc", "pkce", "argon2", "aes-gcm"]),
    ("OWASP / AppSec / Triage (CVSS/VRT)", &["owasp", "csp", "hsts", "cors", "rate limit", "rate limiting", "bola", "idor", "ssrf", "xxe", "ssti", "csrf", "sqli", "nosqli", "cvss", "vrt", "masvs"]),
    ("Unit Testing / Foundry / Benchmark", &["pytest", "cargo test", "forge test", "unit test", "pengujian", "benchmark"]),
    ("Binary Analysis Tools (REA/Ghidra/IDA)", &["rea", "ida", "ghidra", "binary ninja", "reclass", "x64dbg", "rizin", "objdump", "mach-o", "pe64", "teb", "peb", "wasm"]),
    ("Wireshark / PCAP", &["wireshark", "pcap", "tcpdump"]),
    ("Git / CI-CD", &["git", "github actions", "gitlab ci", "ci/cd"]),
    ("Academic / Research Formats", &["imrad", "prisma", "ielts", "toefl", "utbk", "jlpt", "anki", "cornell"]),
];

const NEGATIVE_CATALOG: &[(&str, &[&str])] = &[
    ("Tanpa API key / nol kredensial eksternal", &["tanpa api key", "no api key", "without api key", "zero api key", "tidak pakai api key"]),
    ("Tanpa koneksi cloud / beroperasi 100% lokal & offline", &["tanpa internet", "tanpa cloud", "no cloud", "100% offline", "fully offline", "lokal saja"]),
    ("Tanpa pemblokiran kata kunci (bebas digunakan di lingkungan lokal)", &["tanpa blok", "tanpa block", "tanpa ada kata", "no block"]),
    ("Ringan, hemat memori, dan tanpa ketergantungan GPU", &["tanpa gpu", "no gpu", "ringan", "lightweight", "hemat ram"]),
    ("Minim dependensi eksternal / zero bloat", &["tanpa library", "no external", "vanilla", "zero dependency", "tanpa framework", "tanpa alat"]),
    ("Bebas halusinasi, tidak mengarang data, dan tanpa placeholder stub", &["tidak mengarang", "tanpa halusinasi", "no hallucination", "no stub", "tanpa dummy", "ground truth"]),
    ("Menjaga kompatibilitas dan keutuhan berkas eksisting", &["jangan ubah", "jangan hapus", "do not break", "backward compatible"]),
];

const IMPLICIT_GOAL_CATALOG: &[(&str, &[&str])] = &[
    ("Membuat struktur dan maksud prompt langsung dikenali oleh AI", &["dikenali", "kenali", "recognized", "parseable", "terstruktur"]),
    ("Memastikan AI memahami konteks, detail, dan kebutuhan secara mendalam", &["dipahami", "dimengerti", "mengerti", "understand", "clarity", "jelas"]),
    ("Menghasilkan keluaran panjang, menyeluruh, dan kaya detail operasional", &["panjang", "lengkap", "mendalam", "komprehensif", "long-form", "detailed", "comprehensive"]),
    ("Menghasilkan hasil praktis siap pakai, terukur, dan mudah dieksekusi", &["siap pakai", "siap jalan", "production", "teruji", "verified", "praktis", "realistis"]),
    ("Mengoptimalkan kecepatan, efisiensi biaya/sumber daya, dan stabilitas", &["cepat", "ringan", "optimasi", "efisien", "hemat", "scalable", "low latency"]),
];

const FILE_EXTS: &[&str] = &[
    ".rs", ".toml", ".py", ".js", ".ts", ".tsx", ".jsx", ".cpp", ".hpp", ".c", ".h",
    ".go", ".java", ".kt", ".md", ".json", ".yaml", ".yml", ".sql", ".sh", ".html",
    ".css", ".apk", ".dll", ".exe", ".so", ".db", ".env", ".csv", ".xlsx", ".pdf",
];

const NUMERIC_UNITS: &[&str] = &[
    "ms", "s", "sec", "detik", "menit", "jam", "hari", "minggu", "bulan", "tahun",
    "mb", "gb", "gib", "kb", "px", "fps", "%", "persen", "kata", "words", "tokens",
    "baris", "lines", "porsi", "gram", "gr", "kg", "ml", "liter", "juta", "ribu",
    "miliar", "orang", "episode", "bab", "halaman", "km", "v", "volt", "a", "ma", "w", "watt",
];

pub fn contains_term(lower_text: &str, term: &str) -> bool {
    if term.is_empty() {
        return false;
    }
    let bytes = lower_text.as_bytes();
    let t_bytes = term.as_bytes();
    if t_bytes.len() > bytes.len() {
        return false;
    }
    let mut start = 0;
    while let Some(rel) = lower_text[start..].find(term) {
        let pos = start + rel;
        let end = pos + t_bytes.len();
        let left_ok = if pos == 0 {
            true
        } else {
            let prev = bytes[pos - 1];
            !(prev.is_ascii_alphanumeric() || prev == b'_')
        };
        let right_ok = if end == bytes.len() {
            true
        } else {
            let next = bytes[end];
            !(next.is_ascii_alphanumeric() || next == b'_')
        };
        if left_ok && right_ok {
            return true;
        }
        start = pos + 1;
        while start < bytes.len() && !lower_text.is_char_boundary(start) {
            start += 1;
        }
    }
    false
}

fn match_catalog(lower_text: &str, catalog: &[(&str, &[&str])]) -> Vec<String> {
    let mut found = Vec::new();
    for (label, terms) in catalog {
        if terms.iter().any(|t| contains_term(lower_text, t)) {
            let s = (*label).to_string();
            if !found.contains(&s) {
                found.push(s);
            }
        }
    }
    found
}

fn extract_file_paths(text: &str) -> Vec<String> {
    let mut paths = Vec::new();
    for raw in text.split_whitespace() {
        let cleaned = raw.trim_matches(|c: char| matches!(c, ',' | ';' | '(' | ')' | '[' | ']' | '"' | '\'' | '`'));
        if cleaned.is_empty() || cleaned.starts_with("http://") || cleaned.starts_with("https://") {
            continue;
        }
        let lower = cleaned.to_lowercase();
        let is_unix_path = cleaned.starts_with('/') && cleaned[1..].contains('/');
        let has_ext = FILE_EXTS
            .iter()
            .any(|ext| lower.ends_with(ext) && lower.len() > ext.len() + 1);
        if (is_unix_path || has_ext) && !paths.contains(&cleaned.to_string()) {
            paths.push(cleaned.to_string());
        }
    }
    paths.truncate(10);
    paths
}

fn extract_numeric_constraints(text: &str) -> Vec<String> {
    let tokens: Vec<&str> = text
        .split_whitespace()
        .map(|t| t.trim_matches(|c: char| matches!(c, ',' | ';' | '(' | ')' | '.')))
        .filter(|t| !t.is_empty())
        .collect();
    let mut results = Vec::new();

    for i in 0..tokens.len() {
        let tok = tokens[i];
        let lower = tok.to_lowercase();
        let has_digit = lower.chars().any(|c| c.is_ascii_digit());
        if has_digit {
            let unit_attached = NUMERIC_UNITS
                .iter()
                .any(|u| lower.ends_with(u) && lower.len() > u.len());
            if unit_attached {
                if !results.contains(&tok.to_string()) {
                    results.push(tok.to_string());
                }
                continue;
            }
            if i + 1 < tokens.len() {
                let next_lower = tokens[i + 1].to_lowercase();
                if NUMERIC_UNITS.contains(&next_lower.as_str()) {
                    let combined = format!("{} {}", tok, tokens[i + 1]);
                    if !results.contains(&combined) {
                        results.push(combined);
                    }
                    continue;
                }
            }
            if i > 0 {
                let prev = tokens[i - 1].to_lowercase();
                if matches!(prev.as_str(), "port" | "sdk" | "android" | "python" | "rust" | "rp" | "modal" | "gaji") {
                    let combined = format!("{} {}", tokens[i - 1], tok);
                    if !results.contains(&combined) {
                        results.push(combined);
                    }
                }
            }
        }
    }
    results.truncate(10);
    results
}

fn extract_freeform_negatives(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let triggers = ["tanpa ", "without ", "jangan pakai ", "hindari ", "avoid "];
    let lower = text.to_lowercase();

    for trig in triggers {
        let mut cursor = 0;
        while let Some(rel) = lower[cursor..].find(trig) {
            let pos = cursor + rel;
            let slice = &lower[pos..];
            let mut words = Vec::new();
            for w in slice.split_whitespace().take(6) {
                let clean = w.trim_matches(|c: char| matches!(c, ',' | '.' | ';' | '!' | '?'));
                if clean.is_empty() {
                    break;
                }
                if words.len() >= 2 && matches!(clean, "dan" | "atau" | "yang" | "and" | "or" | "that") {
                    break;
                }
                words.push(clean);
                if w.ends_with('.') || w.ends_with(',') || w.ends_with(';') {
                    break;
                }
            }
            let phrase = words.join(" ");
            if phrase.len() >= 8 && !out.contains(&phrase) {
                out.push(phrase);
            }
            cursor = pos + trig.len();
        }
    }
    out.truncate(5);
    out
}

fn detect_prompt_gaps(
    normalized: &str,
    numeric: &[String],
    negatives: &[String],
    lang: &str,
) -> Vec<String> {
    let mut gaps = Vec::new();
    let lower = normalized.to_lowercase();
    let is_id = lang != "en";

    let has_role = ["sebagai", "peran", "act as", "role", "senior", "engineer", "arsitek", "pakar", "ahli", "chef", "konsultan"]
        .iter()
        .any(|k| contains_term(&lower, k));
    if !has_role {
        gaps.push(if is_id {
            "Peran spesialis AI (role/persona) belum ditetapkan secara eksplisit".to_string()
        } else {
            "Specialist AI role/persona is not explicitly defined".to_string()
        });
    }

    let has_output = ["format", "output", "keluaran", "json", "markdown", "xml", "tabel", "struktur", "daftar", "langkah", "kode", "naskah"]
        .iter()
        .any(|k| contains_term(&lower, k));
    if !has_output {
        gaps.push(if is_id {
            "Format keluaran dan susunan jawaban yang diharapkan belum ditentukan".to_string()
        } else {
            "Expected output format and deliverable structure are not specified".to_string()
        });
    }

    let has_verify = ["tes", "test", "uji", "verifikasi", "validasi", "verify", "benchmark", "bukti", "ukur", "evaluasi", "kriteria"]
        .iter()
        .any(|k| contains_term(&lower, k));
    if !has_verify {
        gaps.push(if is_id {
            "Kriteria kualitas, cara validasi, dan ukuran keberhasilan hasil belum dicantumkan".to_string()
        } else {
            "Quality rubric, validation criteria, and definition of success are missing".to_string()
        });
    }

    if numeric.is_empty() && negatives.is_empty() {
        gaps.push(if is_id {
            "Batasan anggaran/sumber daya, cakupan, atau hal yang harus dihindari belum ditegaskan".to_string()
        } else {
            "Resource/budget limits, scope boundaries, or negative constraints are not stated".to_string()
        });
    }

    if normalized.split_whitespace().count() < 16 {
        gaps.push(if is_id {
            "Konteks latar belakang, audiens target, dan skenario khusus masih cukup singkat".to_string()
        } else {
            "Background context, target audience, and edge scenarios are relatively brief".to_string()
        });
    }

    gaps
}

pub fn extract_entities(normalized_text: &str, detected_language: &str) -> ExtractedEntities {
    let lower = normalized_text.to_lowercase();
    let languages_and_tech = match_catalog(&lower, TECH_CATALOG);
    let platforms_and_os = match_catalog(&lower, PLATFORM_CATALOG);
    let tools_and_formats = match_catalog(&lower, TOOL_CATALOG);
    let file_paths = extract_file_paths(normalized_text);
    let numeric_constraints = extract_numeric_constraints(normalized_text);

    let mut negative_constraints = match_catalog(&lower, NEGATIVE_CATALOG);
    for extra in extract_freeform_negatives(normalized_text) {
        let already_covered = negative_constraints.iter().any(|existing| {
            let ex_low = existing.to_lowercase();
            ex_low.contains(&extra)
                || (extra.contains("api key") && ex_low.contains("api key"))
                || (extra.contains("gpu") && ex_low.contains("gpu"))
                || (extra.contains("cloud") && ex_low.contains("cloud"))
                || (extra.contains("internet") && ex_low.contains("offline"))
                || (extra.contains("blok") && ex_low.contains("pemblokiran"))
        });
        if !already_covered && negative_constraints.len() < 8 {
            negative_constraints.push(extra);
        }
    }

    let implicit_goals = match_catalog(&lower, IMPLICIT_GOAL_CATALOG);
    let key_topics = extract_salient_keyphrases(normalized_text);
    let detected_gaps = detect_prompt_gaps(
        normalized_text,
        &numeric_constraints,
        &negative_constraints,
        detected_language,
    );

    ExtractedEntities {
        detected_language: detected_language.to_string(),
        languages_and_tech,
        platforms_and_os,
        tools_and_formats,
        file_paths,
        numeric_constraints,
        negative_constraints,
        implicit_goals,
        key_topics,
        detected_gaps,
    }
}
