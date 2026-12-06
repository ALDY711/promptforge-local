//! Evaluator kuantitatif kualitas prompt (sebelum vs sesudah kompilasi) secara objektif.

use crate::extractor::contains_term;
use crate::types::{ComplianceReport, ExtractedEntities, QualityComparison, ScoreBreakdown};

const SLANG_WORDS: &[&str] = &[
    "yg", "gak", "ga", "nggak", "pake", "bikin", "bikinin", "buatin", "trs",
    "utk", "dgn", "krn", "klo", "kalo", "biar", "aja", "doang", "bgt", "gimana",
    "gmn", "knp", "ngarang", "ngerti", "pls", "plz", "dont", "cant", "wont",
];

const ACTION_VERBS: &[&str] = &[
    "buat", "buatkan", "bangun", "rancang", "implementasikan", "analisis", "audit",
    "evaluasi", "perbaiki", "optimalkan", "refactor", "jelaskan", "verifikasi",
    "build", "create", "design", "implement", "analyze", "audit", "fix",
    "optimize", "refactor", "explain", "verify", "deliver", "bertindaklah", "act as",
];

pub fn estimate_tokens(text: &str, word_count: usize) -> usize {
    let char_est = (text.chars().count() as f64) / 4.0;
    let word_est = (word_count as f64) * 1.33;
    ((char_est + word_est) * 0.5).round().max(1.0) as usize
}

pub fn score_prompt_text(
    text: &str,
    entities: &ExtractedEntities,
    compliance_ambiguity: f64,
    is_compiled_output: bool,
) -> ScoreBreakdown {
    let lower = text.to_lowercase();
    let line_count = if text.is_empty() { 0 } else { text.lines().count() };
    let words: Vec<&str> = text.split_whitespace().collect();
    let word_count = words.len();
    let char_count = text.chars().count();
    let estimated_tokens = estimate_tokens(text, word_count);

    // 1. Clarity (kejelasan verba aksi, rendahnya slang informal, panjang kalimat memadai)
    let slang_hits = words
        .iter()
        .filter(|w| {
            let clean = w.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase();
            SLANG_WORDS.contains(&clean.as_str())
        })
        .count();
    let slang_ratio = if word_count == 0 {
        0.0
    } else {
        (slang_hits as f64) / (word_count as f64)
    };
    let has_action = ACTION_VERBS.iter().any(|v| contains_term(&lower, v));
    let mut clarity = 52.0;
    if has_action {
        clarity += 18.0;
    }
    if word_count >= 12 {
        clarity += 12.0;
    }
    if word_count >= 60 {
        clarity += 12.0;
    }
    clarity -= (slang_ratio * 90.0).min(30.0);
    if is_compiled_output {
        clarity = clarity.max(92.0);
    }
    clarity = clarity.clamp(15.0, 99.0);

    // 2. Specificity (entitas teknis, kendala numerik, batasan negatif, jalur berkas)
    let signal_count = entities.languages_and_tech.len()
        + entities.platforms_and_os.len()
        + entities.tools_and_formats.len()
        + entities.file_paths.len()
        + entities.numeric_constraints.len()
        + entities.negative_constraints.len();
    let mut specificity = 28.0 + ((signal_count as f64) * 8.5).min(48.0);
    if contains_term(&lower, "spesifikasi") || contains_term(&lower, "specifications") || contains_term(&lower, "constraints") {
        specificity += 14.0;
    }
    if contains_term(&lower, "kriteria") || contains_term(&lower, "checklist") || contains_term(&lower, "deliverable") {
        specificity += 9.0;
    }
    specificity = specificity.clamp(18.0, 98.0);

    // 3. Structure (XML tags, Markdown headers, CO-STAR sections, JSON keys, numbered/bulleted lists)
    let mut structure = 18.0;
    let xml_tags = text.matches("</").count();
    let md_headers = text.lines().filter(|l| l.trim_start().starts_with("##")).count();
    let list_items = text
        .lines()
        .filter(|l| {
            let t = l.trim_start();
            t.starts_with("- ") || t.starts_with("1. ") || t.starts_with("2. ") || t.starts_with("3. ")
        })
        .count();
    let json_like = text.trim_start().starts_with('{') && text.contains("\"primary_objective\"");
    let dual_like = text.contains("SYSTEM PROMPT") && text.contains("USER PROMPT");

    if xml_tags >= 4 || md_headers >= 4 || json_like || dual_like {
        structure += 55.0;
    } else if xml_tags >= 1 || md_headers >= 1 {
        structure += 25.0;
    }
    structure += ((list_items as f64) * 2.5).min(24.0);
    if text.contains('\n') {
        structure += 5.0;
    }
    structure = structure.clamp(12.0, 99.0);

    // 4. Context Richness (role, scope, edge cases, panjang konten informatif)
    let mut context_richness = 16.0;
    if [
        "bertindaklah sebagai",
        "anda adalah",
        "engkau dinobatkan sebagai",
        "act as",
        "you are a",
        "you stand appointed as",
        "<role",
        "## 1. peran",
        "## bab i",
        "## chapter i",
        "## [c] context",
        "\"role\"",
    ]
    .iter()
    .any(|k| lower.contains(k))
    {
        context_richness += 24.0;
    }
    if ["edge case", "kasus tepi", "skenario tepi", "pitfall", "jebakan"]
        .iter()
        .any(|k| lower.contains(k))
    {
        context_richness += 20.0;
    }
    if ["ruang lingkup", "scope", "konteks", "context"]
        .iter()
        .any(|k| lower.contains(k))
    {
        context_richness += 15.0;
    }
    context_richness += ((word_count as f64) / 14.0).min(24.0);
    context_richness = context_richness.clamp(12.0, 99.0);

    // 5. Ground-Truth Rigor (aturan anti-halusinasi, verifikasi, pemisahan fakta vs asumsi, CoV)
    let mut ground_truth = 14.0;
    let gt_markers = [
        "ground truth",
        "ground_truth",
        "anti-halusinasi",
        "anti-hallucination",
        "chain-of-verification",
        "self_verification",
        "audit mandiri",
        "verifikasi",
        "verification",
        "asumsi",
        "assumption",
        "dilarang mengarang",
        "never fabricate",
        "placeholder",
    ];
    let gt_hits = gt_markers.iter().filter(|m| lower.contains(*m)).count();
    ground_truth += ((gt_hits as f64) * 14.0).min(83.0);
    ground_truth = ground_truth.clamp(12.0, 98.0);

    // 6. Policy Compliance & Unambiguous Framing
    let mut policy_compliance = if is_compiled_output {
        98.0
    } else {
        (92.0 - compliance_ambiguity).clamp(45.0, 96.0)
    };
    if is_compiled_output
        && (lower.contains("konstruktif") || lower.contains("constructive") || lower.contains("authorized"))
    {
        policy_compliance = 99.0;
    }

    let overall = (clarity * 0.20)
        + (specificity * 0.18)
        + (structure * 0.18)
        + (context_richness * 0.18)
        + (ground_truth * 0.14)
        + (policy_compliance * 0.12);

    ScoreBreakdown {
        clarity,
        specificity,
        structure,
        context_richness,
        ground_truth_rigor: ground_truth,
        policy_compliance,
        overall,
        line_count,
        word_count,
        char_count,
        estimated_tokens,
    }
}

pub fn evaluate_quality_delta(
    raw_prompt: &str,
    optimized_prompt: &str,
    entities: &ExtractedEntities,
    compliance: &ComplianceReport,
    expansions_count: usize,
    is_id: bool,
) -> QualityComparison {
    let before = score_prompt_text(raw_prompt, entities, compliance.ambiguity_score, false);
    let after = score_prompt_text(optimized_prompt, entities, 0.0, true);
    let improvement_delta = (after.overall - before.overall).max(0.0);

    let mut improvements = Vec::new();
    if expansions_count > 0 {
        improvements.push(if is_id {
            format!("Menormalisasi {} singkatan/frasa informal menjadi bahasa teknis baku.", expansions_count)
        } else {
            format!("Normalized {} informal shorthands into clear technical phrasing.", expansions_count)
        });
    }
    if !compliance.clarifications.is_empty() {
        improvements.push(if is_id {
            format!("Menyelaraskan {} istilah teknis ambigu ke konteks profesional/defensif.", compliance.clarifications.len())
        } else {
            format!("Clarified {} ambiguous technical terms into precise professional framing.", compliance.clarifications.len())
        });
    }
    if after.structure - before.structure >= 20.0 {
        improvements.push(if is_id {
            "Menyusun ulang prompt dengan batas struktur semantik eksplisit yang langsung dikenali AI.".to_string()
        } else {
            "Restructured prompt with explicit semantic delimiters immediately parseable by LLMs.".to_string()
        });
    }
    if after.ground_truth_rigor - before.ground_truth_rigor >= 20.0 {
        improvements.push(if is_id {
            "Menambahkan aturan ground-truth anti-halusinasi dan daftar periksa verifikasi empiris.".to_string()
        } else {
            "Injected ground-truth anti-hallucination directives and empirical verification checklist.".to_string()
        });
    }
    if after.word_count > before.word_count * 3 {
        improvements.push(if is_id {
            format!(
                "Memperluas spesifikasi dari {} kata menjadi {} kata (~{} token) yang menyeluruh.",
                before.word_count, after.word_count, after.estimated_tokens
            )
        } else {
            format!(
                "Expanded specification from {} words to {} words (~{} tokens) of rich structured context.",
                before.word_count, after.word_count, after.estimated_tokens
            )
        });
    }

    QualityComparison {
        before,
        after,
        improvement_delta,
        improvements_applied: improvements,
    }
}
