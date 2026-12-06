//! Normalisasi teks bilingual (Indonesia & Inggris), deteksi bahasa,
//! perlindungan blok kode/path, dan ekspansi singkatan percakapan secara aman UTF-8.

use std::collections::HashSet;

#[derive(Debug, Clone)]
pub struct NormalizationResult {
    pub normalized: String,
    pub detected_language: String, // "id", "en", "mixed"
    pub expansions_applied: Vec<(String, String)>,
    #[cfg(test)]
    pub sentences: Vec<String>,
}

const ID_SLANG: &[(&str, &str)] = &[
    ("yg", "yang"),
    ("dg", "dengan"),
    ("dgn", "dengan"),
    ("utk", "untuk"),
    ("untk", "untuk"),
    ("sm", "sama"),
    ("ama", "sama"),
    ("trs", "lalu"),
    ("trus", "lalu"),
    ("gak", "tidak"),
    ("ga", "tidak"),
    ("nggak", "tidak"),
    ("ngga", "tidak"),
    ("gk", "tidak"),
    ("tdk", "tidak"),
    ("bkn", "bukan"),
    ("krn", "karena"),
    ("karna", "karena"),
    ("dr", "dari"),
    ("dlm", "dalam"),
    ("pd", "pada"),
    ("jd", "menjadi"),
    ("jadi", "menjadi"),
    ("spt", "seperti"),
    ("kyk", "seperti"),
    ("kayak", "seperti"),
    ("tp", "tetapi"),
    ("tapi", "tetapi"),
    ("klo", "jika"),
    ("kalo", "jika"),
    ("kl", "jika"),
    ("biar", "agar"),
    ("supaya", "agar"),
    ("pake", "menggunakan"),
    ("pakai", "menggunakan"),
    ("bikin", "buat"),
    ("bikinin", "buatkan"),
    ("buatin", "buatkan"),
    ("tolongin", "tolong"),
    ("bgt", "sangat"),
    ("banget", "sangat"),
    ("aja", "saja"),
    ("doang", "saja"),
    ("udh", "sudah"),
    ("udah", "sudah"),
    ("blm", "belum"),
    ("belom", "belum"),
    ("sy", "saya"),
    ("gw", "saya"),
    ("gue", "saya"),
    ("aku", "saya"),
    ("km", "kamu"),
    ("loe", "anda"),
    ("lu", "anda"),
    ("bs", "dapat"),
    ("bisa", "dapat"),
    ("gimana", "bagaimana"),
    ("gmn", "bagaimana"),
    ("knp", "mengapa"),
    ("kenapa", "mengapa"),
    ("emg", "memang"),
    ("org", "orang"),
    ("dpt", "mendapatkan"),
    ("dapet", "mendapatkan"),
    ("bgtu", "begitu"),
    ("gitu", "seperti itu"),
    ("gt", "seperti itu"),
    ("jg", "juga"),
    ("jga", "juga"),
    ("skrg", "sekarang"),
    ("ntar", "nanti"),
    ("nnti", "nanti"),
    ("bbrp", "beberapa"),
    ("smua", "semua"),
    ("semuanya", "seluruhnya"),
    ("hrs", "harus"),
    ("wajib", "harus"),
    ("tlg", "tolong"),
    ("plis", "tolong"),
    ("pls", "tolong"),
    ("apikey", "API key"),
    ("ngarang", "mengarang tanpa bukti"),
    ("ngerti", "memahami"),
    ("dimengerti", "dipahami"),
    ("cepet", "cepat"),
    ("gede", "besar"),
    ("ribet", "rumit"),
    ("simpel", "sederhana"),
    ("kodingan", "kode program"),
    ("codingan", "kode program"),
    ("eror", "error"),
    ("sangan", "sangat"),
    ("lagsung", "langsung"),
    ("lgsg", "langsung"),
    ("tesebut", "tersebut"),
    ("tersebt", "tersebut"),
    ("tsb", "tersebut"),
    ("sebuha", "sebuah"),
    ("gampang", "mudah"),
    ("bener", "benar"),
    ("benerin", "perbaiki"),
    ("pajami", "pahami"),
    ("thingking", "thinking"),
    ("trening", "training"),
    ("lauar", "luar"),
    ("mmenerapkan", "menerapkan"),
    ("manjur", "efektif"),
    ("dna", "dan"),
    ("adn", "dan"),
    ("meyakinin", "meyakinkan"),
    ("chapcha", "captcha"),
    ("capcha", "captcha"),
    ("chaptcha", "captcha"),
    ("recapcha", "recaptcha"),
    ("rechaptcha", "recaptcha"),
];

const EN_SHORTHAND: &[(&str, &str)] = &[
    ("pls", "please"),
    ("plz", "please"),
    ("imo", "in my opinion"),
    ("asap", "efficiently"),
    ("btw", "additionally"),
    ("dont", "do not"),
    ("cant", "cannot"),
    ("wont", "will not"),
    ("didnt", "did not"),
    ("doesnt", "does not"),
    ("isnt", "is not"),
    ("arent", "are not"),
    ("apikey", "API key"),
];

const ID_MARKERS: &[&str] = &[
    "yang", "dan", "untuk", "dengan", "tidak", "buat", "buatkan", "buatlah", "tolong",
    "saya", "aku", "agar", "supaya", "dapat", "bisa", "pada", "dari", "dalam",
    "menggunakan", "tanpa", "ringan", "panjang", "melanggar", "di", "ke", "ini",
    "itu", "adalah", "atau", "jika", "karena", "menjadi", "jelaskan", "perbaiki",
    "analisis", "bangun", "rancang", "lokal", "kenapa", "bagaimana", "sama",
    "sekali", "baik", "sebagai", "pakai", "ubah", "ubahlah", "semua", "kita",
    "bertugas", "membuat", "menjadikan",
];

const EN_MARKERS: &[&str] = &[
    "the", "and", "for", "with", "without", "create", "build", "make", "please",
    "that", "this", "from", "into", "using", "should", "must", "need", "want",
    "explain", "analyze", "fix", "debug", "refactor", "optimize", "write",
    "design", "local", "lightweight", "prompt", "policy", "compliant", "long",
    "detailed", "structured", "how", "why", "what", "which", "where", "system",
];

const RU_LAYOUT_TRIGGERS: &[&str] = &["ghbdtn", "gjvjub", "cghjc", "yfgbib", "clfq"];

const PROTECTED_EXTS: &[&str] = &[
    ".py", ".rs", ".js", ".ts", ".tsx", ".jsx", ".cpp", ".hpp", ".cc", ".c", ".h",
    ".go", ".java", ".kt", ".md", ".json", ".yaml", ".yml", ".toml", ".sql", ".sh",
    ".html", ".css", ".apk", ".dll", ".exe", ".so", ".db", ".env",
];

pub fn detect_language(text: &str) -> String {
    let id_set: HashSet<&str> = ID_MARKERS.iter().copied().collect();
    let en_set: HashSet<&str> = EN_MARKERS.iter().copied().collect();

    let mut id_score = 0.0_f64;
    let mut en_score = 0.0_f64;

    for word in split_alpha_words(text) {
        let lower = word.to_lowercase();
        if id_set.contains(lower.as_str()) {
            id_score += 1.0;
        }
        if en_set.contains(lower.as_str()) {
            en_score += 1.0;
        }
        if lower.len() > 5
            && (lower.starts_with("meng")
                || lower.starts_with("meny")
                || lower.starts_with("memb")
                || lower.starts_with("mend")
                || lower.starts_with("ber")
                || lower.starts_with("ter")
                || lower.ends_with("kan")
                || lower.ends_with("nya")
                || lower.ends_with("lah"))
        {
            id_score += 0.65;
        }
    }

    if id_score == 0.0 && en_score == 0.0 {
        return "id".to_string();
    }
    if id_score > 0.0 && en_score > 0.0 {
        let ratio = id_score.min(en_score) / id_score.max(en_score);
        if ratio >= 0.55 && (id_score - en_score).abs() <= 2.5 {
            return "mixed".to_string();
        }
    }
    if id_score >= en_score {
        "id".to_string()
    } else {
        "en".to_string()
    }
}

pub fn split_alpha_words(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start: Option<usize> = None;
    for (idx, ch) in text.char_indices() {
        if ch.is_alphabetic() {
            if start.is_none() {
                start = Some(idx);
            }
        } else if let Some(s) = start.take() {
            out.push(&text[s..idx]);
        }
    }
    if let Some(s) = start {
        out.push(&text[s..]);
    }
    out
}

/// Memecah teks menjadi segmen (text, is_protected) agar blok kode/inline-code tetap utuh.
fn split_protected_segments(input: &str) -> Vec<(String, bool)> {
    let mut segments = Vec::new();
    let bytes = input.as_bytes();
    let mut i = 0;
    let mut plain_start = 0;

    while i < bytes.len() {
        // Fenced code block ```...```
        if input[i..].starts_with("```") {
            if i > plain_start {
                segments.push((input[plain_start..i].to_string(), false));
            }
            if let Some(end_rel) = input[i + 3..].find("```") {
                let end = i + 3 + end_rel + 3;
                segments.push((input[i..end].to_string(), true));
                i = end;
                plain_start = i;
                continue;
            } else {
                segments.push((input[i..].to_string(), true));
                return segments;
            }
        }
        // Inline code `...`
        if bytes[i] == b'`' {
            if let Some(end_rel) = input[i + 1..].find('`') {
                let end = i + 1 + end_rel + 1;
                if !input[i + 1..end - 1].contains('\n') {
                    if i > plain_start {
                        segments.push((input[plain_start..i].to_string(), false));
                    }
                    segments.push((input[i..end].to_string(), true));
                    i = end;
                    plain_start = i;
                    continue;
                }
            }
        }
        // Maju satu karakter UTF-8 secara aman.
        let ch = input[i..].chars().next().unwrap();
        i += ch.len_utf8();
    }

    if plain_start < input.len() {
        segments.push((input[plain_start..].to_string(), false));
    }
    segments
}

fn is_protected_token(token: &str) -> bool {
    let lower = token.to_lowercase();
    if lower.starts_with("http://") || lower.starts_with("https://") {
        return true;
    }
    if token.starts_with('/') && token.len() > 2 && token[1..].contains('/') {
        return true;
    }
    for ext in PROTECTED_EXTS {
        if lower.ends_with(ext) && lower.len() > ext.len() {
            return true;
        }
    }
    false
}

fn convert_en_to_ru_layout(s: &str) -> String {
    const EN: &str = "qwertyuiop[]asdfghjkl;'zxcvbnm,.QWERTYUIOP{}ASDFGHJKL:\"ZXCVBNM<>";
    const RU: &str = "йцукенгшщзхъфывапролджэячсмитьбюЙЦУКЕНГШЩЗХЪФЫВАПРОЛДЖЭЯЧСМИТЬБЮ";
    let en_chars: Vec<char> = EN.chars().collect();
    let ru_chars: Vec<char> = RU.chars().collect();
    s.chars()
        .map(|c| {
            if let Some(pos) = en_chars.iter().position(|&e| e == c) {
                ru_chars[pos]
            } else {
                c
            }
        })
        .collect()
}

pub fn replace_phrase_ci(text: &str, needle: &str, replacement: &str) -> (String, bool) {
    let needle_words: Vec<String> = needle
        .split_whitespace()
        .map(|w| w.to_lowercase())
        .collect();
    if needle_words.is_empty() {
        return (text.to_string(), false);
    }

    // Tokenisasi kata dengan posisi byte asli agar 100% aman untuk UTF-8.
    let mut word_spans: Vec<(usize, usize, String)> = Vec::new();
    let mut start: Option<usize> = None;
    for (idx, ch) in text.char_indices() {
        if ch.is_alphanumeric() || ch == '_' || ch == '-' {
            if start.is_none() {
                start = Some(idx);
            }
        } else if let Some(s) = start.take() {
            word_spans.push((s, idx, text[s..idx].to_lowercase()));
        }
    }
    if let Some(s) = start {
        word_spans.push((s, text.len(), text[s..].to_lowercase()));
    }

    if word_spans.len() < needle_words.len() {
        return (text.to_string(), false);
    }

    let mut matches: Vec<(usize, usize)> = Vec::new();
    let mut idx = 0;
    while idx + needle_words.len() <= word_spans.len() {
        let mut ok = true;
        for offset in 0..needle_words.len() {
            if word_spans[idx + offset].2 != needle_words[offset] {
                ok = false;
                break;
            }
            if offset > 0 {
                let between = &text[word_spans[idx + offset - 1].1..word_spans[idx + offset].0];
                if !between.chars().all(|c| c.is_whitespace()) {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            let span_start = word_spans[idx].0;
            let span_end = word_spans[idx + needle_words.len() - 1].1;
            matches.push((span_start, span_end));
            idx += needle_words.len();
        } else {
            idx += 1;
        }
    }

    if matches.is_empty() {
        return (text.to_string(), false);
    }

    let mut out = String::with_capacity(text.len() + 32);
    let mut cursor = 0;
    for (s, e) in matches {
        out.push_str(&text[cursor..s]);
        out.push_str(replacement);
        cursor = e;
    }
    out.push_str(&text[cursor..]);
    (out, true)
}

fn normalize_prose_chunk(
    chunk: &str,
    lang: &str,
    expansions: &mut Vec<(String, String)>,
) -> String {
    let mut updated = chunk.to_string();

    // Deteksi salah ketik keyboard Rusia (contoh "ghbdtn" -> "привет").
    let has_ru_trigger = split_alpha_words(&updated)
        .iter()
        .any(|w| RU_LAYOUT_TRIGGERS.contains(&w.to_lowercase().as_str()));
    if has_ru_trigger {
        let converted = convert_en_to_ru_layout(&updated);
        expansions.push(("keyboard-layout-ru".to_string(), converted.clone()));
        return converted;
    }

    // Perbaikan frasa dua kata khas Bahasa Indonesia & teknis.
    let phrase_fixes: &[(&str, &str)] = &[
        ("buat bikin", "untuk membuat"),
        ("buat bikinin", "untuk membuatkan"),
        ("buat buat", "untuk membuat"),
        ("untuk buat", "untuk membuat"),
        ("di kenali", "dikenali"),
        ("di mengerti", "dipahami"),
        ("di pahami", "dipahami"),
        ("di buat", "dibuat"),
        ("di jalankan", "dijalankan"),
        ("di pakai", "dipakai"),
        ("di gunakan", "digunakan"),
        ("di buatkan", "dibuatkan"),
        ("di sesuaikan", "disesuaikan"),
        ("di lauar", "di luar"),
        ("di larang", "dilarang"),
        ("sesuaikan sama", "sesuaikan dengan"),
        ("folder nya", "struktur folder"),
        ("file nya", "berkasnya"),
        ("semaksimal mungkin", "secara optimal, menyeluruh, dan siap pakai"),
        ("api key", "API key"),
        ("api-key", "API key"),
        ("ai local", "AI lokal"),
    ];
    for (pat, repl) in phrase_fixes {
        let (next, changed) = replace_phrase_ci(&updated, pat, repl);
        if changed {
            expansions.push(((*pat).to_string(), (*repl).to_string()));
            updated = next;
        }
    }

    let table = if lang == "en" { EN_SHORTHAND } else { ID_SLANG };

    // Proses per baris untuk mempertahankan struktur paragraf dan daftar.
    let mut out_lines = Vec::new();
    for line in updated.split('\n') {
        let mut rebuilt = String::with_capacity(line.len() + 16);
        let mut first = true;
        for raw_tok in line.split_whitespace() {
            if !first {
                rebuilt.push(' ');
            }
            first = false;

            if is_protected_token(raw_tok) {
                rebuilt.push_str(raw_tok);
                continue;
            }

            // Pisahkan tanda baca awalan & akhiran dari inti kata.
            let trim_start = raw_tok
                .find(|c: char| c.is_alphanumeric())
                .unwrap_or(raw_tok.len());
            let prefix = &raw_tok[..trim_start];
            let rest = &raw_tok[trim_start..];
            let trim_end = rest
                .rfind(|c: char| c.is_alphanumeric())
                .map(|idx| idx + rest[idx..].chars().next().unwrap().len_utf8())
                .unwrap_or(0);
            let core = &rest[..trim_end];
            let suffix = &rest[trim_end..];

            if core.is_empty() {
                rebuilt.push_str(raw_tok);
                continue;
            }

            let lower = core.to_lowercase();
            let mut replaced: Option<&str> = None;
            for (k, v) in table {
                if *k == lower {
                    replaced = Some(*v);
                    break;
                }
            }

            if let Some(repl) = replaced {
                if repl.to_lowercase() != lower {
                    expansions.push((core.to_string(), repl.to_string()));
                }
                rebuilt.push_str(prefix);
                let starts_upper = core.chars().next().map(|c| c.is_uppercase()).unwrap_or(false);
                if starts_upper && repl.chars().next().map(|c| c.is_lowercase()).unwrap_or(false) {
                    let mut chars = repl.chars();
                    if let Some(first_c) = chars.next() {
                        for uc in first_c.to_uppercase() {
                            rebuilt.push(uc);
                        }
                        rebuilt.push_str(chars.as_str());
                    }
                } else {
                    rebuilt.push_str(repl);
                }
                rebuilt.push_str(suffix);
            } else {
                rebuilt.push_str(raw_tok);
            }
        }
        out_lines.push(rebuilt);
    }

    out_lines.join("\n")
}

pub fn split_sentences(text: &str) -> Vec<String> {
    let mut sentences = Vec::new();
    let mut current = String::new();
    let chars: Vec<char> = text.chars().collect();
    for (i, &ch) in chars.iter().enumerate() {
        if ch == '\n' {
            let trimmed = current.trim_matches(|c: char| c.is_whitespace() || c == '-' || c == '*');
            if trimmed.len() >= 3 {
                sentences.push(trimmed.to_string());
            }
            current.clear();
        } else {
            current.push(ch);
            let next_is_boundary = chars.get(i + 1).map(|c| c.is_whitespace()).unwrap_or(true);
            let is_sentence_end = match ch {
                '!' | '?' => true,
                '.' => next_is_boundary,
                _ => false,
            };
            if is_sentence_end {
                let trimmed =
                    current.trim_matches(|c: char| c.is_whitespace() || c == '-' || c == '*');
                if trimmed.len() >= 3 {
                    sentences.push(trimmed.to_string());
                }
                current.clear();
            }
        }
    }
    let trimmed = current.trim_matches(|c: char| c.is_whitespace() || c == '-' || c == '*');
    if trimmed.len() >= 3 {
        sentences.push(trimmed.to_string());
    }
    if sentences.is_empty() && !text.trim().is_empty() {
        sentences.push(text.trim().to_string());
    }
    sentences
}

pub fn normalize_prompt(raw_prompt: &str) -> NormalizationResult {
    let cleaned = raw_prompt.replace("\r\n", "\n").trim().to_string();
    let lang = detect_language(&cleaned);
    let mut expansions: Vec<(String, String)> = Vec::new();

    let segments = split_protected_segments(&cleaned);
    let mut rebuilt = String::with_capacity(cleaned.len() + 32);
    for (seg, is_protected) in segments {
        if is_protected {
            rebuilt.push_str(&seg);
        } else {
            rebuilt.push_str(&normalize_prose_chunk(&seg, &lang, &mut expansions));
        }
    }

    let normalized = rebuilt.trim().to_string();

    // Dedup catatan ekspansi secara terurut.
    let mut seen = HashSet::new();
    let mut unique_expansions = Vec::new();
    for (a, b) in expansions {
        let key = (a.to_lowercase(), b.to_lowercase());
        if seen.insert(key) {
            unique_expansions.push((a, b));
        }
    }

    #[cfg(test)]
    let sentences = split_sentences(&normalized);
    NormalizationResult {
        normalized,
        detected_language: lang,
        expansions_applied: unique_expansions,
        #[cfg(test)]
        sentences,
    }
}

/// Mengekstrak frasa topik inti (keyphrases) dari prompt apa pun untuk sintesis peran zero-shot (OOD).
pub fn extract_salient_keyphrases(text: &str) -> Vec<String> {
    const GENERIC_STOP: &[&str] = &[
        "yang", "dan", "untuk", "dengan", "tidak", "buat", "buatkan", "buatlah", "tolong",
        "bantu", "saya", "aku", "kami", "kita", "anda", "agar", "supaya", "dapat", "bisa",
        "pada", "dari", "dalam", "menggunakan", "pakai", "tanpa", "di", "ke", "ini", "itu",
        "adalah", "atau", "jika", "karena", "menjadi", "jelaskan", "perbaiki", "analisis",
        "rancang", "susun", "tulis", "ubah", "optimalkan", "cara", "bagaimana", "kenapa",
        "mengapa", "beserta", "secara", "lengkap", "detail", "panjang", "mudah", "baik",
        "sangat", "lebih", "semua", "setiap", "sebuah", "satu", "tentang", "mengenai",
        "the", "and", "for", "with", "without", "create", "build", "make", "please", "help",
        "that", "this", "from", "into", "using", "should", "must", "need", "want", "explain",
        "analyze", "fix", "debug", "refactor", "optimize", "write", "design", "how", "why",
        "what", "about", "complete", "detailed", "step", "guide", "plan", "best", "good",
    ];
    let stop: HashSet<&str> = GENERIC_STOP.iter().copied().collect();

    let mut content_words: Vec<String> = Vec::new();
    for raw in text.split_whitespace() {
        let clean = raw
            .trim_matches(|c: char| !c.is_alphanumeric() && !matches!(c, '+' | '#' | '-' | '_'))
            .to_lowercase();
        if clean.len() >= 3 && !stop.contains(clean.as_str()) && !clean.chars().all(|c| c.is_ascii_digit()) {
            content_words.push(clean);
        }
    }

    let mut phrases: Vec<String> = Vec::new();
    // Utamakan frasa 2-3 kata berurutan dari kata-kata bermakna pertama.
    let mut i = 0;
    while i < content_words.len() && phrases.len() < 4 {
        let end = (i + 3).min(content_words.len());
        let chunk = content_words[i..end].join(" ");
        if !phrases.contains(&chunk) {
            phrases.push(chunk);
        }
        i += 2;
    }

    if phrases.is_empty() && !content_words.is_empty() {
        phrases.push(content_words.join(" "));
    }
    phrases
}
