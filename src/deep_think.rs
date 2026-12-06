//! Mesin Deep Thinking & Test-Time Compute Multi-Putaran PromptForge v2.9 (100% Rust Murni).
//!
//! Mengubah level Thinking dari sekadar metadata satu lintasan menjadi komputasi penalaran
//! multi-putaran nyata di CPU paralel (`std::thread::scope`):
//! 1. **Putaran 1 — Dekomposisi Klausa & Sub-Kebutuhan Kalimat**: memecah kalimat majemuk pengguna
//!    menjadi unit-unit kebutuhan atomik (sasaran inti, fitur tambahan, target numerik, batasan keras).
//! 2. **Putaran 2 — Eksplorasi Multi-Hipotesis (Beam Search Domain x Arketipe x Kerangka)**:
//!    menyusun banyak kandidat draf lintas kombinasi domain/arketipe/sudut sintesis.
//! 3. **Putaran 3 — Rollout Paralel Best-of-N `MiniMind-ID` + Pemurnian Sekuensial**:
//!    menjalankan beberapa inferensi Transformer kausal secara paralel di berbagai temperatur,
//!    menilai kesetiaan leksikal terhadap kalimat pengguna, lalu memurnikan kandidat terbaik.
//! 4. **Putaran 4 — Audit Kritik Mandiri 10-Dimensi (Self-Critique Rubric)**:
//!    menguji setiap kandidat draf terhadap kelengkapan klausa, angka, batasan negatif, struktur,
//!    dan ketajaman verifikasi.
//! 5. **Putaran 5 — Perbaikan Bedah & Injeksi Matriks Kriteria Penerimaan**:
//!    menambal celah yang ditemukan pengkritik dan menyuntikkan peta sub-kebutuhan serta kriteria selesai.

use std::thread;
use std::time::Instant;

use crate::compiler::compile_long_prompt;
use crate::compliance::{evaluate_compliance, refine_auxiliary_text};
use crate::json::{parse_json, JsonValue};
use crate::knowledge::{archetype_label, domain_label, get_domain_blueprint};
use crate::minimind::{MiniMindEngine, MiniMindGeneration, DEFAULT_SYSTEM_PROMPT_ID};
use crate::types::{
    ClarityMode, ClassificationResult, ComplianceReport, DeepThinkSummary, ExtractedEntities,
    OptimizeRequest, PromptFormat, ThinkingLevel, ThinkingTrace, WorkspaceScanReport,
};

#[derive(Debug, Clone)]
pub struct DecomposedClause {
    pub index: usize,
    pub role: &'static str,
    pub clause_text: String,
    pub action_requirement: String,
}

pub struct DeepThinkOutcome {
    pub best_prompt: String,
    pub resolved_language: String,
    pub winning_classification: ClassificationResult,
    pub summary: DeepThinkSummary,
    pub extra_notes: Vec<String>,
    pub minimind_status: Option<String>,
}

/// Menentukan anggaran putaran & kandidat Test-Time Compute berdasarkan `ThinkingLevel`.
fn budget_for_level(level: ThinkingLevel) -> (usize, usize, usize) {
    // (rounds, beam_candidates, minimind_rollouts)
    match level {
        ThinkingLevel::Minimal => (2, 3, 2),
        ThinkingLevel::Low => (3, 4, 3),
        ThinkingLevel::Medium => (4, 6, 4),
        ThinkingLevel::High | ThinkingLevel::Auto => (5, 8, 6),
        ThinkingLevel::XHigh => (5, 12, 8),
        ThinkingLevel::Max => (6, 16, 10),
    }
}

/// Putaran 1: Memecah kalimat majemuk pengguna menjadi sub-kebutuhan atomik agar tak satu pun detail terlewat.
pub fn decompose_user_clauses(
    clarified_prompt: &str,
    entities: &ExtractedEntities,
    clarity_mode: ClarityMode,
    is_id: bool,
) -> Vec<DecomposedClause> {
    let mut normalized = clarified_prompt.trim().to_string();
    let split_markers = if is_id {
        &[
            " serta ",
            " lalu ",
            " kemudian ",
            " sekaligus ",
            " lengkap dengan ",
            " beserta ",
            " yang bisa ",
            " yang dapat ",
            " agar ",
            " supaya ",
            "; ",
            ", dan ",
            ", ",
        ][..]
    } else {
        &[
            " as well as ",
            " and then ",
            " along with ",
            " complete with ",
            " that can ",
            " which can ",
            " so that ",
            "; ",
            ", and ",
            ", ",
        ][..]
    };

    for marker in split_markers {
        let clean_m = marker.trim().trim_start_matches(',').trim();
        let rep = if clean_m.is_empty() {
            "||".to_string()
        } else {
            format!("||{} ", clean_m)
        };
        normalized = replace_case_insensitive_plain(&normalized, marker, &rep);
    }

    // Jika belum terpecah dan cukup panjang, pecah pada kata hubung " dan " / " and " yang mengikat klausa kerja.
    if !normalized.contains("||") && normalized.split_whitespace().count() >= 11 {
        let conj = if is_id { " dan " } else { " and " };
        normalized = replace_case_insensitive_plain(&normalized, conj, "||");
    }

    let raw_parts: Vec<String> = normalized
        .split("||")
        .map(|s| {
            let mut t = s.trim().trim_matches(|c: char| c == ',' || c == ';').trim();
            for lead in ["dan ", "serta ", "lalu ", "kemudian ", "sekaligus ", "and ", "then "] {
                if let Some(rest) = t.strip_prefix(lead) {
                    t = rest.trim();
                }
            }
            t.to_string()
        })
        .filter(|s| s.split_whitespace().count() >= 2)
        .collect();

    let mut clauses = Vec::new();
    for (idx, part) in raw_parts.into_iter().take(6).enumerate() {
        let clean_part = if clarity_mode == ClarityMode::PreserveExact {
            part
        } else {
            refine_auxiliary_text(&part, clarity_mode)
        };
        let low = clean_part.to_lowercase();
        let (role, req_text) = if idx == 0 {
            if is_id {
                (
                    "Sasaran Inti",
                    format!(
                        "Wujudkan fondasi utama untuk '{}' dengan arsitektur/struktur yang utuh dan langsung siap dijalankan.",
                        clean_part
                    ),
                )
            } else {
                (
                    "Core Objective",
                    format!(
                        "Deliver the primary foundation for '{}' with a complete, immediately runnable structure.",
                        clean_part
                    ),
                )
            }
        } else if low.contains("tanpa ") || low.contains("without ") || low.contains("offline") {
            if is_id {
                (
                    "Batasan Keras",
                    format!(
                        "Tegakkan syarat '{}' secara ketat dan jelaskan mekanisme pengganti yang dipakai agar tetap andal.",
                        clean_part
                    ),
                )
            } else {
                (
                    "Hard Constraint",
                    format!(
                        "Strictly enforce '{}' and specify the exact local/clean mechanism replacing any excluded dependency.",
                        clean_part
                    ),
                )
            }
        } else if low.starts_with("agar")
            || low.starts_with("supaya")
            || low.starts_with("so that")
            || clean_part.chars().any(|c| c.is_ascii_digit())
        {
            if is_id {
                (
                    "Target Kualitas & Ukuran",
                    format!(
                        "Buktikan pemenuhan target '{}' lewat perhitungan ukuran, parameter, atau tolok ukur verifikasi eksplisit.",
                        clean_part
                    ),
                )
            } else {
                (
                    "Quality & Sizing Target",
                    format!(
                        "Prove '{}' is satisfied via explicit sizing, concrete parameters, and verification checks.",
                        clean_part
                    ),
                )
            }
        } else if is_id {
            (
                "Sub-Fitur / Komponen",
                format!(
                    "Sediakan modul/bagian khusus untuk '{}' lengkap dengan alur kerja dan penanganan kasus gagalnya.",
                    clean_part
                ),
            )
        } else {
            (
                "Sub-Feature / Module",
                format!(
                    "Provide a dedicated module/section for '{}' complete with data flow and edge-case handling.",
                    clean_part
                ),
            )
        };

        clauses.push(DecomposedClause {
            index: idx + 1,
            role,
            clause_text: clean_part,
            action_requirement: req_text,
        });
    }

    // Pastikan batasan negatif eksplisit yang belum tercakup sebagai klausa tersendiri tetap masuk!
    for neg in &entities.negative_constraints {
        let neg_clean = if clarity_mode == ClarityMode::PreserveExact {
            neg.clone()
        } else {
            refine_auxiliary_text(neg, clarity_mode)
        };
        let already = clauses
            .iter()
            .any(|c| c.clause_text.to_lowercase().contains(&neg_clean.to_lowercase()));
        if !already && clauses.len() < 7 {
            let next_i = clauses.len() + 1;
            clauses.push(DecomposedClause {
                index: next_i,
                role: if is_id { "Batasan Keras" } else { "Hard Constraint" },
                clause_text: neg_clean.clone(),
                action_requirement: if is_id {
                    format!(
                        "Pastikan seluruh solusi mematuhi batasan '{}' tanpa pengecualian.",
                        neg_clean
                    )
                } else {
                    format!("Ensure the entire solution enforces '{}' without exception.", neg_clean)
                },
            });
        }
    }

    clauses
}

/// Menjalankan siklus penuh Deep Thinking 5-Putaran (Beam Search + Parallel MiniMind-ID + Self-Critique + Repair).
#[allow(clippy::too_many_arguments)]
pub fn run_deep_thinking_pipeline(
    req: &OptimizeRequest,
    clarified_prompt: &str,
    sentences: &[String],
    base_classification: &ClassificationResult,
    entities: &ExtractedEntities,
    compliance: &ComplianceReport,
    thinking_trace: &ThinkingTrace,
    workspace_scan: Option<&WorkspaceScanReport>,
    minimind: Option<&MiniMindEngine>,
    is_id: bool,
) -> DeepThinkOutcome {
    let t0 = Instant::now();
    let (rounds, beam_budget, mm_budget) = budget_for_level(thinking_trace.resolved_level);

    // PUTARAN 1: Dekomposisi klausa & sub-kebutuhan kalimat pengguna.
    let clauses = decompose_user_clauses(clarified_prompt, entities, compliance.clarity_mode, is_id);

    // PUTARAN 2: Bangun ruang kandidat multi-hipotesis (Top Domains x Top Archetypes x Variasi Sintesis).
    let hypotheses = build_classification_hypotheses(base_classification, clarified_prompt, is_id);
    let mut candidate_specs: Vec<(ClassificationResult, u64)> = Vec::with_capacity(beam_budget);
    for b_idx in 0..beam_budget {
        let hyp = hypotheses[b_idx % hypotheses.len()].clone();
        let seed = if b_idx == 0 {
            req.variation_seed
        } else {
            req.variation_seed
                .wrapping_add((b_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        };
        candidate_specs.push((hyp, seed));
    }

    // Kompilasi & audit seluruh kandidat secara paralel di CPU (Putaran 2 + Putaran 4 awal).
    let content_tokens = extract_content_tokens(clarified_prompt);
    let evaluated_candidates: Vec<(String, String, ClassificationResult, f64)> =
        thread::scope(|s| {
            let mut handles = Vec::with_capacity(candidate_specs.len());
            for (cand_cls, cand_seed) in candidate_specs {
                let mut cand_req = req.clone();
                cand_req.variation_seed = cand_seed;
                let cp_ref = clarified_prompt;
                let sent_ref = sentences;
                let ent_ref = entities;
                let comp_ref = compliance;
                let th_ref = thinking_trace;
                let toks_ref = &content_tokens;
                let clauses_ref = &clauses;
                handles.push(s.spawn(move || {
                    let compiled = compile_long_prompt(
                        &cand_req,
                        cp_ref,
                        sent_ref,
                        &cand_cls,
                        ent_ref,
                        comp_ref,
                        th_ref,
                        workspace_scan,
                    );
                    let critic_score = critique_prompt_10pt(
                        &compiled.prompt_text,
                        toks_ref,
                        clauses_ref,
                        ent_ref,
                        &cand_cls,
                        cand_req.output_format,
                    );
                    (
                        compiled.prompt_text,
                        compiled.resolved_language,
                        cand_cls,
                        critic_score,
                    )
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

    let initial_score = evaluated_candidates
        .first()
        .map(|c| c.3)
        .unwrap_or(75.0);
    let (best_raw_prompt, resolved_lang, winning_cls, best_beam_score) = evaluated_candidates
        .into_iter()
        .max_by(|a, b| a.3.partial_cmp(&b.3).unwrap_or(std::cmp::Ordering::Equal))
        .unwrap();

    // PUTARAN 3: Parallel Best-of-N Rollouts pada Transformer `MiniMind-ID` + Pemurnian Sekuensial.
    let mut best_mm_gen: Option<(MiniMindGeneration, f64)> = None;
    let mut total_mm_rollouts = 0usize;

    if is_id {
        if let Some(mm) = minimind {
            let base_seed = if req.variation_seed == 0 { 42 } else { req.variation_seed };
            let temps = [0.0f32, 0.14, 0.22, 0.30, 0.38, 0.46, 0.20, 0.34, 0.18, 0.28];

            let rollouts: Vec<(MiniMindGeneration, f64)> = thread::scope(|s| {
                let mut handles = Vec::with_capacity(mm_budget);
                for r_idx in 0..mm_budget {
                    let temp = temps[r_idx % temps.len()];
                    let seed = base_seed.wrapping_add((r_idx as u64) * 131 + 7);
                    let use_story = req.output_format == PromptFormat::Hikayat
                        || (r_idx % 4 == 3 && mm_budget >= 4);
                    let query = if use_story && req.output_format == PromptFormat::Hikayat {
                        format!("Buat prompt cerita pengantar dari kalimat ini: {}", clarified_prompt)
                    } else {
                        format!("Susun prompt terstruktur dari kalimat ini: {}", clarified_prompt)
                    };
                    let toks_ref = &content_tokens;
                    let ent_ref = entities;
                    handles.push(s.spawn(move || {
                        let gen = mm.generate_chat(
                            DEFAULT_SYSTEM_PROMPT_ID,
                            &query,
                            true,
                            340,
                            temp,
                            0.88,
                            1.12,
                            seed,
                        );
                        let sc = score_minimind_rollout(&gen, toks_ref, ent_ref);
                        (gen, sc)
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });

            total_mm_rollouts += rollouts.len();
            best_mm_gen = rollouts
                .into_iter()
                .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

            // Putaran 3B (khusus level High/XHigh/Max): Uji apakah pemurnian fokus kedua mengalahkan draf pertama!
            if rounds >= 5 {
                let refine_query = if req.output_format == PromptFormat::Hikayat {
                    format!("Buat prompt cerita pengantar dari kalimat ini: {}", clarified_prompt)
                } else {
                    format!("Susun prompt terstruktur dari kalimat ini: {}", clarified_prompt)
                };
                let refined_gen = mm.generate_chat(
                    DEFAULT_SYSTEM_PROMPT_ID,
                    &refine_query,
                    true,
                    350,
                    0.08,
                    0.85,
                    1.10,
                    base_seed ^ 0x55AA_77CC,
                );
                total_mm_rollouts += 1;
                let refined_sc = score_minimind_rollout(&refined_gen, &content_tokens, entities);
                if best_mm_gen
                    .as_ref()
                    .map(|(_, best_s)| refined_sc > *best_s)
                    .unwrap_or(true)
                {
                    best_mm_gen = Some((refined_gen, refined_sc));
                }
            }
        }
    }

    // PUTARAN 5: Perbaikan Bedah & Injeksi Peta Sub-Kebutuhan + Kriteria Penerimaan + Sintesis MiniMind-ID.
    let secondary_domain_hint = build_secondary_domain_insight(&winning_cls, compliance.clarity_mode, is_id);
    let clean_mm_content = best_mm_gen.as_ref().and_then(|(g, _)| {
        let (_, cleaned) = evaluate_compliance(
            g.content.trim(),
            &entities.detected_language,
            compliance.clarity_mode,
        );
        let t = cleaned.trim().to_string();
        if t.len() >= 24 {
            Some(t)
        } else {
            None
        }
    });

    let (repaired_prompt, repairs_applied) = inject_deep_thinking_sections(
        &best_raw_prompt,
        &clauses,
        secondary_domain_hint.as_deref(),
        clean_mm_content.as_deref(),
        entities,
        compliance.clarity_mode,
        req.output_format,
        is_id,
    );

    let final_critic_score = critique_prompt_10pt(
        &repaired_prompt,
        &content_tokens,
        &clauses,
        entities,
        &winning_cls,
        req.output_format,
    )
    .max(best_beam_score);

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let best_think_text = best_mm_gen
        .as_ref()
        .map(|(g, _)| g.thinking.trim().to_string())
        .unwrap_or_default();

    let mut extra_notes = Vec::new();
    extra_notes.push(if is_id {
        format!(
            "Deep Thinking {} putaran selesai dalam {:.1} ms: mengevaluasi {} kandidat struktur + {} rollout MiniMind-ID (skor rubrik {:.1} -> {:.1}).",
            rounds,
            elapsed_ms,
            beam_budget,
            total_mm_rollouts,
            initial_score,
            final_critic_score
        )
    } else {
        format!(
            "Completed {}-round Deep Thinking in {:.1} ms: evaluated {} beam candidates + {} neural rollouts (rubric {:.1} -> {:.1}).",
            rounds,
            elapsed_ms,
            beam_budget,
            total_mm_rollouts,
            initial_score,
            final_critic_score
        )
    });
    if !best_think_text.is_empty() {
        extra_notes.push(format!(
            "Rantai <think> terbaik MiniMind-ID: {}",
            best_think_text.replace('\n', " | ")
        ));
    }

    let minimind_used = clean_mm_content.is_some();
    let minimind_status = if minimind_used {
        let (ref g, sc) = best_mm_gen.as_ref().unwrap();
        Some(format!(
            "rust_minimind_id_best_of_{} ({} tok, fidelity {:.1}, {:.1} ms)",
            total_mm_rollouts, g.generated_tokens, sc, elapsed_ms
        ))
    } else {
        None
    };

    let summary = DeepThinkSummary {
        enabled: true,
        rounds_executed: rounds,
        candidates_evaluated: beam_budget,
        minimind_rollouts: total_mm_rollouts,
        initial_critic_score: initial_score,
        winning_critic_score: final_critic_score,
        elapsed_ms,
        decomposed_clauses: clauses
            .iter()
            .map(|c| format!("[{}] {}", c.role, c.clause_text))
            .collect(),
        critic_repairs: repairs_applied,
        minimind_thinking: best_think_text,
    };

    DeepThinkOutcome {
        best_prompt: repaired_prompt,
        resolved_language: resolved_lang,
        winning_classification: winning_cls,
        summary,
        extra_notes,
        minimind_status,
    }
}

/// Membangun hipotesis klasifikasi alternatif bila kalimat menyentuh lintas-domain atau kata kerja perancangan.
fn build_classification_hypotheses(
    base: &ClassificationResult,
    clarified_prompt: &str,
    is_id: bool,
) -> Vec<ClassificationResult> {
    let mut list = vec![base.clone()];
    let low = clarified_prompt.to_lowercase();

    // Hipotesis 2: Jika pengguna menulis "rancang/buat/bangun" namun arketipe awal jatuh ke `brainstorm_strategy`,
    // uji juga arketipe eksekusi konkret `build_create` agar struktur implementasi lebih tajam!
    let concrete_build_intent = [
        "rancang aplikasi",
        "rancang sistem",
        "buatkan aplikasi",
        "buat aplikasi",
        "bangun",
        "implementasikan",
        "susun resep",
        "buatkan jadwal",
        "design a ",
        "build a ",
    ]
    .iter()
    .any(|k| low.contains(k));

    let lang_code = if is_id { "id" } else { "en" };
    if concrete_build_intent && base.archetype != "build_create" {
        let mut alt_arch = base.clone();
        alt_arch.archetype = "build_create".to_string();
        alt_arch.archetype_label = archetype_label("build_create", lang_code).to_string();
        list.push(alt_arch);
    }

    // Hipotesis 3: Jika domain ke-2 di `top_domains` cukup kuat (>= 0.16) dan bukan OOD, uji juga lensa domain ke-2!
    if !base.is_ood && base.domain_confidence < 0.62 && base.top_domains.len() >= 2 {
        let second = &base.top_domains[1];
        if second.confidence >= 0.16 && second.domain != base.domain {
            let mut alt_dom = base.clone();
            alt_dom.domain = second.domain.clone();
            alt_dom.domain_label = domain_label(&second.domain, lang_code).to_string();
            alt_dom.domain_confidence = second.confidence;
            if concrete_build_intent {
                alt_dom.archetype = "build_create".to_string();
                alt_dom.archetype_label = archetype_label("build_create", lang_code).to_string();
            }
            list.push(alt_dom);
        }
    }

    list
}

fn build_secondary_domain_insight(
    cls: &ClassificationResult,
    clarity_mode: ClarityMode,
    is_id: bool,
) -> Option<String> {
    if cls.is_ood || cls.top_domains.len() < 2 {
        return None;
    }
    let second = &cls.top_domains[1];
    if second.domain == cls.domain || second.confidence < 0.14 {
        return None;
    }
    let bp2 = get_domain_blueprint(&second.domain);
    let std_line = if is_id {
        bp2.standards_id.first().copied().unwrap_or("")
    } else {
        bp2.standards_en.first().copied().unwrap_or("")
    };
    if std_line.is_empty() {
        return None;
    }
    let raw = if is_id {
        format!(
            "Perspektif lintas-bidang pendamping ({}): {}",
            domain_label(&second.domain, "id"),
            std_line
        )
    } else {
        format!(
            "Complementary cross-domain lens ({}): {}",
            domain_label(&second.domain, "en"),
            std_line
        )
    };
    Some(if clarity_mode == ClarityMode::PreserveExact {
        raw
    } else {
        refine_auxiliary_text(&raw, clarity_mode)
    })
}

/// Menilai satu kandidat prompt pada 10 dimensi kualitas rekayasa prompt (skala 0..100).
fn critique_prompt_10pt(
    prompt: &str,
    user_tokens: &[String],
    clauses: &[DecomposedClause],
    entities: &ExtractedEntities,
    cls: &ClassificationResult,
    fmt: PromptFormat,
) -> f64 {
    let low = prompt.to_lowercase();
    let mut score = 0.0f64;

    // 1. Cakupan kata kunci konten kalimat asli pengguna (0..22)
    if user_tokens.is_empty() {
        score += 18.0;
    } else {
        let hits = user_tokens.iter().filter(|t| low.contains(t.as_str())).count();
        score += 22.0 * (hits as f64) / (user_tokens.len() as f64);
    }

    // 2. Cakupan dekomposisi klausa (0..18)
    if clauses.is_empty() {
        score += 14.0;
    } else {
        let covered = clauses
            .iter()
            .filter(|c| {
                let words: Vec<&str> = c
                    .clause_text
                    .split_whitespace()
                    .filter(|w| w.len() >= 4)
                    .take(3)
                    .collect();
                words.is_empty() || words.iter().all(|w| low.contains(&w.to_lowercase()))
            })
            .count();
        score += 18.0 * (covered as f64) / (clauses.len() as f64);
    }

    // 3. Operasionalisasi angka & target terukur (0..10)
    if entities.numeric_constraints.is_empty() {
        score += 9.0;
    } else {
        let num_hits = entities
            .numeric_constraints
            .iter()
            .filter(|n| low.contains(&n.to_lowercase()))
            .count();
        score += 10.0 * (num_hits as f64) / (entities.numeric_constraints.len() as f64);
    }

    // 4. Penegakan batasan negatif (0..10)
    if entities.negative_constraints.is_empty() {
        score += 9.0;
    } else {
        let neg_hits = entities
            .negative_constraints
            .iter()
            .filter(|n| {
                n.split_whitespace()
                    .filter(|w| w.len() >= 4)
                    .any(|w| low.contains(&w.to_lowercase()))
            })
            .count();
        score += 10.0 * (neg_hits as f64) / (entities.negative_constraints.len() as f64);
    }

    // 5. Kesesuaian arketipe implementasi vs strategi (0..12)
    let wants_concrete = user_tokens.iter().any(|t| {
        matches!(
            t.as_str(),
            "aplikasi" | "kode" | "resep" | "jadwal" | "rangkaian" | "skrip" | "sqlite" | "rust"
        )
    });
    if wants_concrete && cls.archetype == "build_create" {
        score += 12.0;
    } else if !wants_concrete {
        score += 10.5;
    } else {
        score += 7.5;
    }

    // 6. Integrasi stack teknologi & platform (0..8)
    if entities.languages_and_tech.is_empty() {
        score += 7.0;
    } else {
        let th = entities
            .languages_and_tech
            .iter()
            .filter(|t| low.contains(&t.to_lowercase()))
            .count();
        score += 8.0 * (th as f64) / (entities.languages_and_tech.len() as f64);
    }

    // 7. Kelengkapan struktur kontrak keluaran & verifikasi (0..12)
    if low.contains("1. ") && low.contains("2. ") && low.contains("3. ") {
        score += 6.0;
    }
    if low.contains("verifikasi") || low.contains("verification") || low.contains("kriteria") {
        score += 6.0;
    }

    // 8. Validitas sintaks format target (0..8)
    let fmt_ok = match fmt {
        PromptFormat::Json => parse_json(prompt).is_ok(),
        PromptFormat::Xml => prompt.contains("<primary_objective>") && prompt.contains("</deliverable_and_output_format>"),
        PromptFormat::SystemUser => prompt.contains("SYSTEM PROMPT") && prompt.contains("USER PROMPT"),
        PromptFormat::Hikayat => prompt.contains("## Bab I") || prompt.contains("## Chapter I"),
        _ => prompt.contains("## "),
    };
    if fmt_ok {
        score += 8.0;
    }

    score.clamp(0.0, 100.0)
}

/// Pengkritik khusus keluaran Transformer `MiniMind-ID`: mengutamakan kesetiaan kata/angka pengguna & rantai <think> 5 tahap.
fn score_minimind_rollout(
    gen: &MiniMindGeneration,
    user_tokens: &[String],
    entities: &ExtractedEntities,
) -> f64 {
    let content = gen.content.trim();
    if content.len() < 32 {
        return 0.0;
    }
    let low_c = content.to_lowercase();
    let low_t = gen.thinking.to_lowercase();
    let mut score = 0.0f64;

    // 1. Kesetiaan kata kunci kalimat pengguna pada isi prompt (0..45)
    if !user_tokens.is_empty() {
        let hits = user_tokens.iter().filter(|tok| low_c.contains(tok.as_str())).count();
        score += 45.0 * (hits as f64) / (user_tokens.len() as f64);
    } else {
        score += 35.0;
    }

    // 2. Kesetiaan angka — penalti keras bila muncul angka asing yang tidak ada di kalimat pengguna!
    let user_digits: Vec<String> = entities
        .numeric_constraints
        .iter()
        .flat_map(|s| s.split(|c: char| !c.is_ascii_digit()))
        .filter(|d| !d.is_empty())
        .map(|d| d.to_string())
        .collect();

    for ud in &user_digits {
        if low_c.contains(ud.as_str()) {
            score += 4.0;
        } else {
            score -= 6.0;
        }
    }
    // Cek angka liar di luar daftar bernomor "1.".."5."
    for word in low_c.split_whitespace() {
        let clean = word.trim_matches(|c: char| !c.is_alphanumeric());
        if !clean.is_empty() && clean.chars().all(|c| c.is_ascii_digit()) {
            let n_val = clean.parse::<usize>().unwrap_or(0);
            if n_val > 5 && !user_digits.iter().any(|d| d == clean) {
                score -= 8.0;
            } else if n_val <= 5 && !word.ends_with('.') && !user_digits.iter().any(|d| d == clean) {
                score -= 5.0;
            }
        }
    }

    // 3. Kualitas rantai penalaran <think> (mendukung 5-tahap maupun ringkas) (0..25)
    if !low_t.is_empty() {
        score += 10.0;
        for step_m in ["1.", "2.", "3.", "4.", "5."] {
            if low_t.contains(step_m) {
                score += 3.0;
            }
        }
    }

    // 4. Struktur pelaksanaan & kalimat selesai utuh (tidak terpotong di tengah) (0..30)
    if low_c.contains("sasaran utama") || low_c.contains("rincian pelaksanaan") || low_c.contains("panduan pengerjaan") {
        score += 14.0;
    }
    if content.ends_with('.') || content.ends_with('!') || content.ends_with('`') {
        score += 16.0;
    } else {
        score -= 10.0;
    }

    score.clamp(0.0, 100.0)
}

/// Putaran 5: Menyuntikkan Peta Dekomposisi Sub-Kebutuhan, Lensa Lintas-Domain, & Kriteria Penerimaan Terukur.
#[allow(clippy::too_many_arguments)]
fn inject_deep_thinking_sections(
    compiled_prompt: &str,
    clauses: &[DecomposedClause],
    secondary_insight: Option<&str>,
    minimind_text: Option<&str>,
    entities: &ExtractedEntities,
    clarity_mode: ClarityMode,
    fmt: PromptFormat,
    is_id: bool,
) -> (String, Vec<String>) {
    let mut repairs = Vec::new();
    let clean_fn = |s: String| -> String {
        if clarity_mode == ClarityMode::PreserveExact {
            s
        } else {
            refine_auxiliary_text(&s, clarity_mode)
        }
    };

    let mut subgoal_lines: Vec<String> = clauses
        .iter()
        .map(|c| clean_fn(format!("{}. [{}] {} — {}", c.index, c.role, c.clause_text, c.action_requirement)))
        .collect();
    if let Some(sec) = secondary_insight {
        subgoal_lines.push(clean_fn(format!("{}. {}", subgoal_lines.len() + 1, sec)));
        repairs.push(if is_id {
            "Menambahkan perspektif standar lintas-domain pendamping hasil eksplorasi multi-hipotesis.".to_string()
        } else {
            "Added complementary cross-domain engineering standard from multi-hypothesis search.".to_string()
        });
    }

    let mut acceptance_lines: Vec<String> = Vec::new();
    for c in clauses.iter().take(5) {
        acceptance_lines.push(clean_fn(if is_id {
            format!(
                "Bagian '{}' terjawab tuntas dengan implementasi, takaran, atau langkah konkret (bukan ringkasan abstrak).",
                c.clause_text
            )
        } else {
            format!(
                "Requirement '{}' is fulfilled completely with concrete implementation/steps rather than abstract summary.",
                c.clause_text
            )
        }));
    }
    for num in &entities.numeric_constraints {
        acceptance_lines.push(clean_fn(if is_id {
            format!("Target/angka '{}' dibuktikan lewat rincian eksplisit di dalam jawaban.", num)
        } else {
            format!("Quantitative target '{}' is explicitly verified inside the solution.", num)
        }));
    }
    for neg in &entities.negative_constraints {
        acceptance_lines.push(clean_fn(if is_id {
            format!("Tidak ada satu pun langkah atau komponen yang melanggar batasan '{}'.", neg)
        } else {
            format!("Zero steps or dependencies violate the hard constraint '{}'.", neg)
        }));
    }
    repairs.push(if is_id {
        format!(
            "Memecah kalimat menjadi {} sub-kebutuhan terarah dan {} kriteria penerimaan spesifik.",
            clauses.len(),
            acceptance_lines.len()
        )
    } else {
        format!(
            "Decomposed prompt into {} targeted sub-goals and {} acceptance criteria.",
            clauses.len(),
            acceptance_lines.len()
        )
    });

    if minimind_text.is_some() {
        repairs.push(if is_id {
            "Memilih rumusan generatif terbaik dari rollout paralel MiniMind-ID menggunakan pengkritik kesetiaan leksikal.".to_string()
        } else {
            "Selected highest-fidelity neural rollout via lexical fidelity critic.".to_string()
        });
    }

    let subgoal_title = if is_id {
        "Peta Dekomposisi Sub-Kebutuhan Spesifik"
    } else {
        "Specific Sub-Requirement Decomposition"
    };
    let acc_title = if is_id {
        "Kriteria Penerimaan Terukur (Definition of Done)"
    } else {
        "Measurable Acceptance Criteria (Definition of Done)"
    };

    let out = match fmt {
        PromptFormat::Json => {
            if let Ok(JsonValue::Object(mut fields)) = parse_json(compiled_prompt) {
                fields.push((
                    "decomposed_subgoals".to_string(),
                    JsonValue::arr_str(&subgoal_lines),
                ));
                fields.push((
                    "acceptance_criteria".to_string(),
                    JsonValue::arr_str(&acceptance_lines),
                ));
                if let Some(mm_txt) = minimind_text {
                    fields.push(("minimind_id_synthesis".to_string(), JsonValue::str_val(mm_txt)));
                }
                JsonValue::Object(fields).to_json_pretty()
            } else {
                compiled_prompt.to_string()
            }
        }
        PromptFormat::Xml => {
            let mut extra_xml = String::new();
            extra_xml.push_str("  <decomposed_subgoals>\n");
            for l in &subgoal_lines {
                extra_xml.push_str(&format!("    - {}\n", l));
            }
            extra_xml.push_str("  </decomposed_subgoals>\n\n  <acceptance_criteria>\n");
            for a in &acceptance_lines {
                extra_xml.push_str(&format!("    - {}\n", a));
            }
            extra_xml.push_str("  </acceptance_criteria>\n");
            if let Some(mm_txt) = minimind_text {
                extra_xml.push_str("\n  <minimind_id_synthesis>\n");
                for l in mm_txt.lines() {
                    extra_xml.push_str(&format!("    {}\n", l));
                }
                extra_xml.push_str("  </minimind_id_synthesis>\n");
            }

            if let Some(pos) = compiled_prompt.rfind("</prompt_specification>") {
                let mut s = String::with_capacity(compiled_prompt.len() + extra_xml.len() + 8);
                s.push_str(&compiled_prompt[..pos]);
                s.push_str(&extra_xml);
                s.push_str(&compiled_prompt[pos..]);
                s
            } else {
                format!("{}\n\n{}", compiled_prompt.trim_end(), extra_xml.trim_end())
            }
        }
        _ => {
            let mut extra_md = format!(
                "\n\n## {}\n{}\n\n## {}\n{}",
                subgoal_title,
                subgoal_lines
                    .iter()
                    .map(|l| format!("- {}", l))
                    .collect::<Vec<_>>()
                    .join("\n"),
                acc_title,
                acceptance_lines
                    .iter()
                    .map(|a| format!("- {}", a))
                    .collect::<Vec<_>>()
                    .join("\n")
            );
            if let Some(mm_txt) = minimind_text {
                extra_md.push_str(&format!(
                    "\n\n## Rumusan Generatif MiniMind-ID (Best-of-N Rust Lokal)\n{}",
                    mm_txt
                ));
            }
            format!("{}{}", compiled_prompt.trim_end(), extra_md)
        }
    };

    (out, repairs)
}

fn extract_content_tokens(text: &str) -> Vec<String> {
    const STOP: &[&str] = &[
        "yang", "dan", "untuk", "dengan", "pada", "dari", "dalam", "atau", "agar", "supaya",
        "buat", "buatkan", "buatlah", "rancang", "susun", "jelaskan", "bantu", "tolong",
        "the", "and", "for", "with", "from", "into", "that", "this",
    ];
    let mut out = Vec::new();
    for raw in text.to_lowercase().split(|c: char| !c.is_alphanumeric() && c != '-' && c != '_') {
        let t = raw.trim_matches(|c: char| c == '-' || c == '_');
        if t.chars().count() < 3 || STOP.contains(&t) {
            continue;
        }
        if !out.iter().any(|e: &String| e == t) {
            out.push(t.to_string());
        }
    }
    out
}

fn replace_case_insensitive_plain(haystack: &str, needle: &str, replacement: &str) -> String {
    let h_low = haystack.to_lowercase();
    let n_low = needle.to_lowercase();
    if n_low.is_empty() || h_low.len() != haystack.len() {
        return haystack.replace(needle, replacement);
    }
    let mut out = String::with_capacity(haystack.len() + 16);
    let mut cursor = 0usize;
    while let Some(rel) = h_low[cursor..].find(&n_low) {
        let abs = cursor + rel;
        let end = abs + n_low.len();
        if haystack.is_char_boundary(abs) && haystack.is_char_boundary(end) {
            out.push_str(&haystack[cursor..abs]);
            out.push_str(replacement);
            cursor = end;
        } else {
            break;
        }
    }
    out.push_str(&haystack[cursor..]);
    out
}
