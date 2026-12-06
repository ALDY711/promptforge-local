//! Mesin Thinking Lokal PromptForge v2.3 (Rust murni, nol dependensi eksternal).
//!
//! Mengadaptasi arsitektur Thinking multi-level yang terverifikasi secara arsitektural:
//! 1. Multi-Level Thinking Effort (`minimal` | `low` | `medium` | `high` | `xhigh` | `max`) + `auto`.
//! 2. Kalibrasi Provider Multi-Model (Gemini thinkingLevel, Claude adaptive effort, OpenAI Responses
//!    reasoning.effort + ambang budget 1024/8192, Local SLM ringkas, dan mode Universal lintas-model).
//! 3. Pemisahan Dual-Phase Orchestrator: **Planner** (dekonstruksi, analisis celah, strategi) vs
//!    **Executor** (eksekusi implementasi konkret & verifikasi).
//! 4. Rumus Kompleksitas Geometris (`round(10 * sqrt(ScopeWeight * AmbiguityRisk)) / 10`, skala 0.0-10.0)
//!    serta strategi pemadatan trajektori & checkpoint auto-continuation untuk tugas panjang.
//! 5. Disiplin Evidence Provenance Ledger 3-Kolom: **Observed Facts** vs **Working Assumptions** vs **Open Unknowns**.

use crate::types::{
    ClassificationResult, ComplianceReport, EvidenceLedger, ExtractedEntities, PromptDepth,
    ProviderThinkingSpec, TargetModelStyle, ThinkingLevel, ThinkingStep, ThinkingTrace,
    WorkspaceScanReport,
};

/// Menghitung skor kompleksitas geometris (0.0 - 10.0) dari bobot ruang lingkup x risiko ambiguitas.
/// Menggunakan persamaan geometris terkalibrasi 1 desimal: `round(10 * sqrt(scope * risk)) / 10`.
fn compute_geometric_complexity(
    clarified_prompt: &str,
    sentences_count: usize,
    classification: &ClassificationResult,
    entities: &ExtractedEntities,
    depth: PromptDepth,
) -> (f64, f64, f64) {
    let words = clarified_prompt.split_whitespace().count();

    // Sumbu 1: ScopeWeight (1.0 .. 9.5) berdasarkan kedalaman domain, entitas, panjang, dan arketipe.
    let mut scope: f64 = match classification.domain.as_str() {
        "systems_and_re" | "security_hardening" | "software_engineering" | "data_ai_quant" => 6.2,
        "devops_infra" | "mobile_android_ios" | "hardware_iot_embedded" | "game_design_dev"
        | "science_math_research" | "finance_accounting" => 5.4,
        "adaptive_general" => 6.0,
        "debugging_diagnostics" | "frontend_ui" | "automation_scripting" | "legal_policy_ops" => 4.8,
        _ => 3.4,
    };

    scope += match classification.archetype.as_str() {
        "build_create" | "analyze_audit" | "brainstorm_strategy" => 1.3,
        "debug_fix" | "optimize_scale" => 1.0,
        "modify_refactor" => 0.7,
        "explain_guide" => 0.4,
        "transform_format" => -0.6,
        _ => 0.0,
    };

    if words >= 24 {
        scope += 0.8;
    } else if words >= 12 {
        scope += 0.4;
    }
    if sentences_count >= 2 {
        scope += 0.5;
    }
    if !entities.languages_and_tech.is_empty() {
        scope += (entities.languages_and_tech.len().min(3) as f64) * 0.35;
    }
    if !classification.matched_skills.is_empty() {
        scope += 0.6;
    }
    if matches!(depth, PromptDepth::Comprehensive | PromptDepth::Mega) {
        scope += 0.5;
    } else if depth == PromptDepth::Standard {
        scope -= 0.7;
    }
    let scope_weight = scope.clamp(1.0, 9.8);

    // Sumbu 2: AmbiguityRisk (1.0 .. 9.5) berdasarkan celah konteks, OOD, keyakinan, & kendala keras.
    let mut risk: f64 = 2.5;
    risk += (entities.detected_gaps.len().min(5) as f64) * 0.95;
    if classification.is_ood {
        risk += 1.6;
    }
    if classification.domain_confidence < 0.55 {
        risk += 1.1;
    }
    if !entities.negative_constraints.is_empty() {
        risk += 0.6;
    }
    if !entities.numeric_constraints.is_empty() {
        risk += 0.4;
    }
    let ambiguity_risk = risk.clamp(1.0, 9.8);

    let raw = (scope_weight * ambiguity_risk).sqrt();
    let complexity = ((raw * 10.0).round() / 10.0).clamp(0.0, 10.0);
    (complexity, (scope_weight * 10.0).round() / 10.0, (ambiguity_risk * 10.0).round() / 10.0)
}

/// Menentukan level Thinking efektif dari mode pengguna atau skor kompleksitas otomatis.
fn resolve_thinking_level(requested: ThinkingLevel, complexity: f64) -> ThinkingLevel {
    if requested != ThinkingLevel::Auto {
        return requested;
    }
    if complexity < 3.2 {
        ThinkingLevel::Low
    } else if complexity < 5.3 {
        ThinkingLevel::Medium
    } else if complexity < 7.2 {
        ThinkingLevel::High
    } else if complexity < 8.6 {
        ThinkingLevel::XHigh
    } else {
        ThinkingLevel::Max
    }
}

/// Memetakan ThinkingLevel ke anggaran token penalaran terukur (selaras ambang 1024 / 8192).
fn recommended_token_budget(level: ThinkingLevel) -> usize {
    match level {
        ThinkingLevel::Minimal => 512,
        ThinkingLevel::Low => 1024,
        ThinkingLevel::Medium => 4096,
        ThinkingLevel::High | ThinkingLevel::Auto => 8192,
        ThinkingLevel::XHigh => 16384,
        ThinkingLevel::Max => 32768,
    }
}

/// Membangun adaptor Thinking spesifik provider (Gemini / Claude / GPT / Local SLM / Universal).
fn build_provider_spec(
    style: TargetModelStyle,
    level: ThinkingLevel,
    budget: usize,
    is_id: bool,
) -> ProviderThinkingSpec {
    // Selaras validasi bitmask `0x47` (`0b1000111` pada `level - 1`) di katalog Gemini 4:
    // hanya level {1=LOW, 2=MEDIUM, 3=HIGH, 7=XHIGH} yang valid langsung pada katalog model Gemini 4.
    let (gemini_level, gemini_enum_code) = match level {
        ThinkingLevel::Minimal | ThinkingLevel::Low => ("LOW", 1u32),
        ThinkingLevel::Medium => ("MEDIUM", 2u32),
        ThinkingLevel::High | ThinkingLevel::Auto => ("HIGH", 3u32),
        ThinkingLevel::XHigh | ThinkingLevel::Max => ("XHIGH", 7u32),
    };

    let effort_str = match level {
        ThinkingLevel::Minimal | ThinkingLevel::Low => "low",
        ThinkingLevel::Medium => "medium",
        ThinkingLevel::High | ThinkingLevel::Auto => "high",
        ThinkingLevel::XHigh => "xhigh",
        ThinkingLevel::Max => "max",
    };

    // Fallback budget->effort mengikuti ambang 1024 & 8192 token.
    let budget_tier = if budget <= 1024 {
        "low"
    } else if budget <= 8192 {
        "medium"
    } else {
        "high"
    };

    match style {
        TargetModelStyle::Gemini => ProviderThinkingSpec {
            provider: "gemini".to_string(),
            api_level_label: format!("thinkingLevel={} (enum={}, bitmask=0x47)", gemini_level, gemini_enum_code),
            reasoning_effort: effort_str.to_string(),
            thinking_mode: "native_structured_thinking".to_string(),
            recommended_budget_tokens: budget,
            cross_model_hygiene: if is_id {
                "Pertahankan alur penalaran dalam keluarga model Gemini; pisahkan blok rencana dari keluaran akhir dan jangan mengandalkan signature lintas-keluarga.".to_string()
            } else {
                "Keep reasoning aligned within the Gemini family; separate planning steps from final output without cross-family signature assumptions.".to_string()
            },
        },
        TargetModelStyle::Claude => ProviderThinkingSpec {
            provider: "claude".to_string(),
            api_level_label: format!("thinking={{type:adaptive, display:summarized}} effort={}", effort_str),
            reasoning_effort: effort_str.to_string(),
            thinking_mode: "adaptive_summarized".to_string(),
            recommended_budget_tokens: budget,
            cross_model_hygiene: if is_id {
                "Gunakan batas tag XML tegas untuk memisahkan tahap analisis Planner dari implementasi Executor; ringkas penalaran kunci sebelum menyusun artefak.".to_string()
            } else {
                "Use crisp XML tags separating Planner deliberation from Executor delivery; summarize key trade-offs before final output.".to_string()
            },
        },
        TargetModelStyle::Gpt => ProviderThinkingSpec {
            provider: "openai_responses".to_string(),
            api_level_label: format!(
                "reasoning.effort={} (budget_tier={} @ {} tok)",
                effort_str, budget_tier, budget
            ),
            reasoning_effort: effort_str.to_string(),
            thinking_mode: "responses_reasoning_all_turns".to_string(),
            recommended_budget_tokens: budget,
            cross_model_hygiene: if is_id {
                "Gunakan arahan deklaratif dan rubrik terukur agar reasoning.effort fokus memverifikasi batasan dan kontrak keluaran tanpa berputar-putar.".to_string()
            } else {
                "Use crisp declarative directives and measurable rubrics so reasoning.effort focuses on verifying constraints and output contracts.".to_string()
            },
        },
        TargetModelStyle::LocalSlm => ProviderThinkingSpec {
            provider: "local_slm".to_string(),
            api_level_label: format!("compact_cot_effort={} (<= {} tok)", budget_tier, budget.min(4096)),
            reasoning_effort: budget_tier.to_string(),
            thinking_mode: "compact_literal_chain".to_string(),
            recommended_budget_tokens: budget.min(4096),
            cross_model_hygiene: if is_id {
                "Padatkan penalaran ke 3-4 poin konkret langsung sebelum menulis keluaran agar model lokal berukuran kecil tidak kehilangan fokus konteks.".to_string()
            } else {
                "Keep internal reasoning to 3-4 crisp concrete checkpoints so compact local SLMs preserve context fidelity.".to_string()
            },
        },
        TargetModelStyle::Universal => ProviderThinkingSpec {
            provider: "universal_cross_model".to_string(),
            api_level_label: format!(
                "level={} | effort={} | budget~{} tok",
                gemini_level, effort_str, budget
            ),
            reasoning_effort: effort_str.to_string(),
            thinking_mode: "portable_plan_execute".to_string(),
            recommended_budget_tokens: budget,
            cross_model_hygiene: if is_id {
                "Gunakan instruksi biasa yang tidak bergantung pada fitur satu vendor, sehingga prompt mudah dipakai di model mana pun.".to_string()
            } else {
                "Use plain instructions that do not depend on any single vendor's features, so the prompt works with any model.".to_string()
            },
        },
    }
}

/// Membangun Evidence Provenance Ledger 3-kolom (Observed Facts | Working Assumptions | Open Unknowns).
fn build_evidence_ledger(
    entities: &ExtractedEntities,
    classification: &ClassificationResult,
    extra_context: &str,
    workspace_scan: Option<&WorkspaceScanReport>,
    is_id: bool,
) -> EvidenceLedger {
    let mut observed = Vec::new();
    let mut assumptions = Vec::new();
    let mut unknowns = Vec::new();

    if let Some(ws) = workspace_scan {
        observed.push(if is_id {
            format!(
                "Pra-telusur workspace aman '{}': {} berkas bersih terverifikasi (stack: {}), {} dilewati di gerbang nama, {} dikarantina di gerbang isi.",
                ws.root_dir,
                ws.safe_files_count,
                if ws.detected_stacks.is_empty() {
                    "umum".to_string()
                } else {
                    ws.detected_stacks.join(", ")
                },
                ws.skipped_by_name_count,
                ws.skipped_by_content_count
            )
        } else {
            format!(
                "Safe workspace pre-scan '{}': {} verified clean file(s) (stacks: {}), {} filtered by filename gate, {} quarantined by content gate.",
                ws.root_dir,
                ws.safe_files_count,
                if ws.detected_stacks.is_empty() {
                    "general".to_string()
                } else {
                    ws.detected_stacks.join(", ")
                },
                ws.skipped_by_name_count,
                ws.skipped_by_content_count
            )
        });
    }

    if !entities.languages_and_tech.is_empty() {
        observed.push(if is_id {
            format!("Teknologi/bidang disebut eksplisit: {}", entities.languages_and_tech.join(", "))
        } else {
            format!("Explicitly stated domains/technologies: {}", entities.languages_and_tech.join(", "))
        });
    }
    if !entities.platforms_and_os.is_empty() {
        observed.push(if is_id {
            format!("Platform/lingkungan teramati: {}", entities.platforms_and_os.join(", "))
        } else {
            format!("Observed target platforms/environments: {}", entities.platforms_and_os.join(", "))
        });
    }
    if !entities.file_paths.is_empty() {
        observed.push(if is_id {
            format!("Berkas/path dirujuk pengguna: {}", entities.file_paths.join(", "))
        } else {
            format!("User-referenced files/paths: {}", entities.file_paths.join(", "))
        });
    }
    if !entities.numeric_constraints.is_empty() {
        observed.push(if is_id {
            format!("Batas/target numerik eksplisit: {}", entities.numeric_constraints.join(", "))
        } else {
            format!("Explicit quantitative targets/limits: {}", entities.numeric_constraints.join(", "))
        });
    }
    if !entities.negative_constraints.is_empty() {
        observed.push(if is_id {
            format!("Kendala keras teramati: {}", entities.negative_constraints.join("; "))
        } else {
            format!("Observed hard constraints: {}", entities.negative_constraints.join("; "))
        });
    }
    if !extra_context.trim().is_empty() {
        observed.push(if is_id {
            format!("Konteks tambahan eksplisit pengguna: {}", extra_context.trim())
        } else {
            format!("User-supplied additional context: {}", extra_context.trim())
        });
    }
    if observed.is_empty() {
        observed.push(if is_id {
            format!("Topik inti teramati langsung dari masukan: {}", entities.key_topics.join(", "))
        } else {
            format!("Core topic observed directly from user request: {}", entities.key_topics.join(", "))
        });
    }

    // Working Assumptions (inferensi arsitektural yang transparan).
    assumptions.push(if is_id {
        format!(
            "Klasifikasi bidang '{}' ({:.0}%{}) dengan pola tugas '{}' dijadikan kerangka standar kualitas.",
            classification.domain_label,
            classification.domain_confidence * 100.0,
            if classification.is_ood { ", OOD Adaptif" } else { "" },
            classification.archetype_label
        )
    } else {
        format!(
            "Domain '{}' ({:.0}%{}) with '{}' task archetype guides the default engineering/quality rubric.",
            classification.domain_label,
            classification.domain_confidence * 100.0,
            if classification.is_ood { ", Adaptive OOD" } else { "" },
            classification.archetype_label
        )
    });

    if !classification.matched_skills.is_empty() {
        let sk_titles: Vec<String> = classification
            .matched_skills
            .iter()
            .map(|s| s.title.clone())
            .collect();
        assumptions.push(if is_id {
            format!("Metodologi terlatih diaktifkan sebagai rujukan praktik terbaik: {}.", sk_titles.join(" | "))
        } else {
            format!("Trained best-practice playbooks activated: {}.", sk_titles.join(" | "))
        });
    }

    // Open Unknowns (hal yang belum diamati langsung & perlu dikonfirmasi / diberi default jujur).
    for gap in &entities.detected_gaps {
        unknowns.push(gap.clone());
    }
    if unknowns.is_empty() {
        unknowns.push(if is_id {
            "Parameter lingkungan runtime spesifik (versi eksak dependensi/data aktual) diverifikasi saat eksekusi nyata.".to_string()
        } else {
            "Exact live runtime environment details (specific dependency versions/live state) should be verified at execution time.".to_string()
        });
    }

    EvidenceLedger {
        observed_facts: observed,
        working_assumptions: assumptions,
        open_unknowns: unknowns,
    }
}

/// Menjalankan 6-Tahap Local Thinking Engine (Planner -> Executor) secara deterministik (<0.1 ms).
pub fn run_local_thinking(
    requested_level: ThinkingLevel,
    target_model: TargetModelStyle,
    depth: PromptDepth,
    clarified_prompt: &str,
    sentences_count: usize,
    extra_context: &str,
    classification: &ClassificationResult,
    entities: &ExtractedEntities,
    compliance: &ComplianceReport,
    workspace_scan: Option<&WorkspaceScanReport>,
    is_id: bool,
) -> ThinkingTrace {
    let (complexity_score, scope_weight, ambiguity_risk) = compute_geometric_complexity(
        clarified_prompt,
        sentences_count,
        classification,
        entities,
        depth,
    );
    let resolved_level = resolve_thinking_level(requested_level, complexity_score);
    let budget = recommended_token_budget(resolved_level);
    let provider_spec = build_provider_spec(target_model, resolved_level, budget, is_id);
    let evidence_ledger =
        build_evidence_ledger(entities, classification, extra_context, workspace_scan, is_id);

    // Pilih dari ke-6 strategi `TrajectoryCompaction` terverifikasi berdasarkan tingkat effort & kalimat:
    // {LATEST_STEP_ONLY, INITIAL_USER_AND_LATEST_STEP, HEAD_TAIL, USER_ANCHORED_HEAD_TAIL, BACKWARD_WALK, ROLLING_CHECKPOINT}.
    let compaction_strategy = match resolved_level {
        ThinkingLevel::Minimal => "LATEST_STEP_ONLY",
        ThinkingLevel::Low => "INITIAL_USER_AND_LATEST_STEP",
        ThinkingLevel::Medium => {
            if sentences_count <= 1 {
                "HEAD_TAIL"
            } else {
                "USER_ANCHORED_HEAD_TAIL"
            }
        }
        ThinkingLevel::High | ThinkingLevel::Auto => "USER_ANCHORED_HEAD_TAIL",
        ThinkingLevel::XHigh => "ROLLING_CHECKPOINT",
        ThinkingLevel::Max => "BACKWARD_WALK",
    }
    .to_string();

    let planner_directive = if is_id {
        "Tahap perencanaan: petakan seluruh kebutuhan dan batasan utama, pisahkan fakta yang teramati dari asumsi kerja, timbang alternatif rancangan terbaik, lalu tetapkan struktur solusi sebelum menulis jawaban akhir.".to_string()
    } else {
        "Planning step: map all core requirements and constraints, separate observed facts from working assumptions, weigh design trade-offs, and settle the solution structure before writing the final response.".to_string()
    };

    let executor_directive = if is_id {
        "Tahap pelaksanaan: wujudkan rancangan secara utuh tanpa bagian kosong (placeholder stub), penuhi setiap kendala yang diminta, dan untuk keluaran panjang susun ke bagian bernomor rapi agar mudah dilanjutkan tanpa pengulangan.".to_string()
    } else {
        "Execution step: deliver the planned solution in full with zero placeholder stubs, satisfy every stated constraint, and organize long outputs into clean numbered sections so continuation stays seamless.".to_string()
    };

    let steps = vec![
        ThinkingStep {
            step: 1,
            phase: "PLANNER".to_string(),
            title: if is_id {
                "Dekonstruksi Niat & Penyelarasan Bahasa".to_string()
            } else {
                "Intent Deconstruction & Clarity Alignment".to_string()
            },
            detail: if is_id {
                format!(
                    "Bahasa '{}', {} kalimat inti, mode kejelasan '{}' ({} penyempurnaan istilah tanpa pengulangan kata mentah).",
                    entities.detected_language,
                    sentences_count.max(1),
                    compliance.clarity_mode.as_str(),
                    compliance.clarifications.len()
                )
            } else {
                format!(
                    "Detected '{}', {} core clause(s), clarity mode '{}' ({} refined terms with zero raw-term repetition).",
                    entities.detected_language,
                    sentences_count.max(1),
                    compliance.clarity_mode.as_str(),
                    compliance.clarifications.len()
                )
            },
        },
        ThinkingStep {
            step: 2,
            phase: "PLANNER".to_string(),
            title: if is_id {
                "Klasifikasi 4-Model Ensemble & Pemetaan Skill".to_string()
            } else {
                "4-Model Ensemble Routing & Skill Activation".to_string()
            },
            detail: if is_id {
                format!(
                    "Domain '{}' ({:.1}%{}) | Arketipe '{}' ({:.1}%) | {} skill terlatih aktif.",
                    classification.domain_label,
                    classification.domain_confidence * 100.0,
                    if classification.is_ood { ", Mode Zero-Shot OOD" } else { "" },
                    classification.archetype_label,
                    classification.archetype_confidence * 100.0,
                    classification.matched_skills.len()
                )
            } else {
                format!(
                    "Domain '{}' ({:.1}%{}) | Archetype '{}' ({:.1}%) | {} trained skill(s) activated.",
                    classification.domain_label,
                    classification.domain_confidence * 100.0,
                    if classification.is_ood { ", Adaptive OOD" } else { "" },
                    classification.archetype_label,
                    classification.archetype_confidence * 100.0,
                    classification.matched_skills.len()
                )
            },
        },
        ThinkingStep {
            step: 3,
            phase: "PLANNER".to_string(),
            title: if is_id {
                "Kalibrasi Effort Geometris & Adaptor Provider".to_string()
            } else {
                "Geometric Complexity Scoring & Provider Calibration".to_string()
            },
            detail: if is_id {
                format!(
                    "Skor kompleksitas {:.1}/10 (Scope {:.1} x Risk {:.1}) -> ThinkingLevel '{}' ({}) untuk provider '{}'.",
                    complexity_score,
                    scope_weight,
                    ambiguity_risk,
                    resolved_level.as_str().to_uppercase(),
                    provider_spec.api_level_label,
                    provider_spec.provider
                )
            } else {
                format!(
                    "Complexity {:.1}/10 (Scope {:.1} x Risk {:.1}) -> ThinkingLevel '{}' ({}) calibrated for '{}'.",
                    complexity_score,
                    scope_weight,
                    ambiguity_risk,
                    resolved_level.as_str().to_uppercase(),
                    provider_spec.api_level_label,
                    provider_spec.provider
                )
            },
        },
        ThinkingStep {
            step: 4,
            phase: "PLANNER".to_string(),
            title: if is_id {
                "Disiplin Evidence Ledger (Fakta vs Asumsi vs Unknowns)".to_string()
            } else {
                "Evidence Provenance Ledger (Observed vs Assumptions vs Unknowns)".to_string()
            },
            detail: if is_id {
                format!(
                    "Memisahkan {} fakta teramati, {} asumsi kerja transparan, dan {} celah informasi terbuka.",
                    evidence_ledger.observed_facts.len(),
                    evidence_ledger.working_assumptions.len(),
                    evidence_ledger.open_unknowns.len()
                )
            } else {
                format!(
                    "Separated {} observed fact(s), {} explicit working assumption(s), and {} open unknown(s).",
                    evidence_ledger.observed_facts.len(),
                    evidence_ledger.working_assumptions.len(),
                    evidence_ledger.open_unknowns.len()
                )
            },
        },
        ThinkingStep {
            step: 5,
            phase: "EXECUTOR".to_string(),
            title: if is_id {
                "Handoff Planner -> Executor & Strategi Kontinuitas".to_string()
            } else {
                "Planner -> Executor Handoff & Continuation Strategy".to_string()
            },
            detail: if is_id {
                format!(
                    "Mengunci strategi kompaksi '{}' dengan anggaran penalaran ~{} token serta pemisahan tegas antara perencanaan dan implementasi.",
                    compaction_strategy, budget
                )
            } else {
                format!(
                    "Locked compaction strategy '{}' with ~{} reasoning token budget and clean Planner-to-Executor handoff.",
                    compaction_strategy, budget
                )
            },
        },
        ThinkingStep {
            step: 6,
            phase: "EXECUTOR".to_string(),
            title: if is_id {
                "Pemeriksaan Mandiri Akhir".to_string()
            } else {
                "Final Self-Check".to_string()
            },
            detail: if is_id {
                "Menyuntikkan Chain-of-Verification, kontrak keluaran terstruktur, dan memastikan seluruh istilah mentah yang diselaraskan tidak bocor kembali.".to_string()
            } else {
                "Injected Chain-of-Verification, strict output contract, and zero-echo verification across all output sections.".to_string()
            },
        },
    ];

    ThinkingTrace {
        requested_level,
        resolved_level,
        complexity_score,
        scope_weight,
        ambiguity_risk,
        compaction_strategy,
        provider_spec,
        planner_directive,
        executor_directive,
        evidence_ledger,
        steps,
        deep_thinking: None,
    }
}
