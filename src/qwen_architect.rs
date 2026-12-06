//! Arsitek Prompt Generatif Multi-Tahap berbasis `Qwen3` GGUF (`src/qwen_architect.rs`).
//!
//! Dirancang khusus untuk berpikir MENDALAM tanpa terburu-buru (Multi-Stage Deliberation):
//! - **Tahap 1 (Agen Analis Kebutuhan & Celah Teknis):** berpikir penuh di `<think>` hingga tuntas
//!   (tanpa dipotong pendek) untuk membedah tujuan tersembunyi, spesifikasi teknis/bahan, skenario
//!   kegagalan, dan kriteria keberhasilan dari permintaan mentah pengguna.
//! - **Tahap 2 (Agen Perumus Prompt Instruksi Spesialis):** berpikir penuh di `<think>` lagi untuk
//!   mengubah cetak biru analisis Tahap 1 menjadi **SATU prompt instruksi AI yang utuh, panjang,
//!   mengalir alami dalam Bahasa Indonesia baku, tanpa templat seragam, tanpa menjawab tugasnya sendiri,
//!   dan tanpa mengulang kalimat mentah pengguna**.
//! - **Tahap 3 (Audit & Penajaman Otomatis bila perlu):** jika draf belum berbentuk instruksi ke AI
//!   atau masih terlalu dangkal, langsung dijalankan putaran penyempurnaan ulang.

use crate::compliance::evaluate_compliance;
use crate::gguf_qwen::{QwenGeneration, QwenGgufEngine};
use crate::json::{parse_json, JsonValue};
use crate::knowledge::get_domain_blueprint;
use crate::types::{
    ClarityMode, ClassificationResult, ComplianceReport, ExtractedEntities, OptimizeRequest,
    PromptDepth, PromptFormat, ThinkingLevel, WorkspaceScanReport,
};

pub struct QwenArchitectResult {
    pub prompt_text: String,
    pub thinking_text: String,
    pub stages_executed: usize,
    pub prompt_tokens: usize,
    pub thinking_tokens: usize,
    pub content_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub total_ms: f64,
}

/// Anggaran berpikir yang luas agar Qwen3 menyelesaikan `<think>...</think>` sampai tuntas alami!
fn stage_budgets(level: ThinkingLevel, depth: PromptDepth) -> (usize, usize, usize) {
    // (stages: 1|2|3, max_think_per_stage, max_answer_tokens)
    let depth_extra = match depth {
        PromptDepth::Standard => 0usize,
        PromptDepth::Detailed => 160,
        PromptDepth::Comprehensive => 320,
        PromptDepth::Mega => 480,
    };
    match level {
        ThinkingLevel::Minimal => (1, 384, 480 + depth_extra),
        ThinkingLevel::Low => (1, 640, 560 + depth_extra),
        ThinkingLevel::Medium => (2, 768, 680 + depth_extra),
        ThinkingLevel::High | ThinkingLevel::Auto => (2, 960, 820 + depth_extra),
        ThinkingLevel::XHigh => (3, 1152, 960 + depth_extra),
        ThinkingLevel::Max => (3, 1408, 1120 + depth_extra),
    }
}

/// Panduan fokus khusus-domain yang cocok 100% dengan ID domain di `src/knowledge.rs`
/// agar model 0.6B tidak mencampur istilah lintas bidang.
fn domain_focus_hint(domain_id: &str, is_id: bool) -> &'static str {
    match (domain_id, is_id) {
        ("culinary_lifestyle", true) => {
            "rincian takaran bahan (gram/sdm/ml) sesuai jumlah porsi, urutan pengolahan bumbu & rempah, teknik kontrol panas/alat memasak, tips anti-gagal, serta koreksi rasa dan penyajian"
        }
        ("culinary_lifestyle", false) => {
            "exact ingredient measurements scaled to serving count, spice preparation order, cooking appliance/heat control, troubleshooting tips, and taste balancing"
        }
        (
            "software_engineering"
            | "mobile_android_ios"
            | "frontend_ui"
            | "systems_and_re"
            | "security_hardening"
            | "data_ai_quant"
            | "debugging_diagnostics"
            | "devops_infra"
            | "game_design_dev"
            | "automation_scripting",
            true,
        ) => {
            "arsitektur aplikasi, struktur data/tabel, fitur inti & alur pengguna, penyimpanan lokal/offline serta keamanan data, dan penanganan kasus tepi nyata"
        }
        (
            "software_engineering"
            | "mobile_android_ios"
            | "frontend_ui"
            | "systems_and_re"
            | "security_hardening"
            | "data_ai_quant"
            | "debugging_diagnostics"
            | "devops_infra"
            | "game_design_dev"
            | "automation_scripting",
            false,
        ) => {
            "application architecture, data schema, core user flows & features, local/offline storage & data safety, and real-world edge-case handling"
        }
        ("hardware_iot_embedded", true) => {
            "skematik pin/kelistrikan, daftar komponen & sensor, protokol komunikasi, struktur firmware, serta proteksi gangguan daya/sinyal"
        }
        ("hardware_iot_embedded", false) => {
            "wiring/pinout schematic, sensor & component bill, communication protocol, firmware loop, and electrical/fault protection"
        }
        ("business_marketing" | "finance_accounting", true) => {
            "tujuan bisnis/finansial terukur, segmen sasaran, perhitungan biaya/HPP/arus kas atau strategi kanal & metrik KPI, batasan risiko, serta rencana aksi bertahap"
        }
        ("business_marketing" | "finance_accounting", false) => {
            "measurable commercial/financial objectives, target segment, cash-flow/unit economics or channel KPIs, risk limits, and phased action plan"
        }
        (_, true) => {
            "komponen inti yang harus dikerjakan, langkah kerja konkret, batasan penting serta skenario tepi nyata di lapangan, dan standar hasil yang jelas"
        }
        (_, false) => {
            "core deliverables, concrete execution steps, key constraints & real-world edge cases, and clear quality standards"
        }
    }
}

fn format_skeleton_instruction(fmt: PromptFormat, is_id: bool) -> &'static str {
    match (fmt, is_id) {
        (PromptFormat::Xml, true) => {
            "Tulis prompt akhir dalam blok-blok tag XML semantik berbahasa Inggris/Indonesia yang kamu pilih khusus untuk topik ini (misalnya peran pakar, konteks masalah, spesifikasi rinci, batasan & skenario tepi, serta format hasil yang diminta). Jangan beri pengantar di luar tag XML."
        }
        (PromptFormat::Xml, false) => {
            "Write the final prompt purely using custom semantic XML tags tailored to this exact problem (specialist role, context, detailed technical specs, edge cases, and expected deliverable)."
        }
        (PromptFormat::Hikayat, true) => {
            "Buka prompt dengan satu atau dua paragraf cerita pengantar yang hidup dan imajinatif sesuai dunia topiknya untuk membangun suasana peran AI, lalu lanjutkan ke bagian instruksi teknis, rincian kebutuhan, batasan, dan susunan jawaban secara lugas serta mendalam."
        }
        (PromptFormat::Hikayat, false) => {
            "Open the prompt with an evocative domain-authentic narrative scene setting the specialist role, followed by detailed, rigorous, plain-language execution requirements."
        }
        (PromptFormat::SystemUser, true) => {
            "Susun prompt akhir menjadi dua bagian tegas: `=== SYSTEM PROMPT ===` (menetapkan keahlian mendalam dan standar mutu AI) dan `=== USER PROMPT ===` (menjabarkan misi, rincian komponen/tahapan, kendala, serta bentuk keluaran yang wajib diserahkan AI)."
        }
        (PromptFormat::SystemUser, false) => {
            "Split the final prompt into `=== SYSTEM PROMPT ===` (expert persona and operating standards) and `=== USER PROMPT ===` (detailed task specification, constraints, and deliverable format)."
        }
        (PromptFormat::Costar, true) => {
            "Susun prompt akhir menggunakan kerangka `## Context`, `## Objective`, `## Style`, `## Tone`, `## Audience`, dan `## Response` dengan isi Bahasa Indonesia yang mendalam dan spesifik untuk topik ini."
        }
        (PromptFormat::Costar, false) => {
            "Write the final prompt using `## Context`, `## Objective`, `## Style`, `## Tone`, `## Audience`, and `## Response` with deep task-specific substance."
        }
        (PromptFormat::Json, true) => {
            "Keluarkan HANYA objek JSON valid berisi field `peran_ai`, `misi_utama`, `spesifikasi_rinci` (array string), `batasan_dan_kasus_tepi` (array string), dan `format_jawaban`."
        }
        (PromptFormat::Json, false) => {
            "Output ONLY a valid JSON object containing `ai_role`, `core_mission`, `detailed_requirements` (string array), `constraints_and_edge_cases` (string array), and `output_format`."
        }
        (PromptFormat::Markdown, true) => {
            "Susun prompt akhir dalam format Markdown dengan subjudul (`##`) spesifik yang disesuaikan langsung dengan topik tugas, dimulai dari penetapan peran pakar bagi AI (`Anda berperan sebagai...` atau `Bertindaklah sebagai...`)."
        }
        (PromptFormat::Markdown, false) => {
            "Write the final prompt in clean Markdown with custom `##` headings tailored to the subject, opening by assigning an expert specialist persona (`Act as...` / `You are...`)."
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn synthesize_prompt_with_qwen(
    qwen: &QwenGgufEngine,
    req: &OptimizeRequest,
    clarified_prompt: &str,
    classification: &ClassificationResult,
    entities: &ExtractedEntities,
    compliance: &ComplianceReport,
    workspace_scan: Option<&WorkspaceScanReport>,
    resolved_level: ThinkingLevel,
    is_id: bool,
) -> QwenArchitectResult {
    let (planned_stages, max_think, max_ans) = stage_budgets(resolved_level, req.depth);
    let base_seed = if req.variation_seed == 0 {
        0x2030_CAFE
    } else {
        req.variation_seed
    };
    // Parameter sampling resmi Qwen3 Thinking Mode: temp=0.6, top_p=0.95, gentle rep_penalty=1.03!
    let temp = if req.variation_seed == 0 { 0.58 } else { 0.72 };
    let rep_pen = 1.04f32;

    let mut total_prompt_toks = 0usize;
    let mut total_think_toks = 0usize;
    let mut total_content_toks = 0usize;
    let mut total_prefill_ms = 0.0f64;
    let mut total_decode_ms = 0.0f64;
    let mut total_ms = 0.0f64;
    let mut combined_thinking = String::new();
    let mut stages_run = 0usize;

    let mut context_extras = String::new();
    if !req.extra_context.trim().is_empty() {
        context_extras.push_str(&format!(
            "\nKonteks tambahan: {}",
            req.extra_context.trim()
        ));
    }
    if let Some(ws) = workspace_scan {
        let safe_list: Vec<String> = ws
            .safe_files
            .iter()
            .take(12)
            .map(|f| f.rel_path.clone())
            .collect();
        if !safe_list.is_empty() {
            context_extras.push_str(&format!(
                "\nBerkas proyek terverifikasi: {}",
                safe_list.join(", ")
            ));
        }
    }

    let domain_hint = domain_focus_hint(&classification.domain, is_id);
    let dprof = get_domain_blueprint(&classification.domain);
    let target_ai_role = if is_id { dprof.role_id } else { dprof.role_en };
    let mut anchored_facts = Vec::new();
    anchored_facts.push(format!("Bidang: {}", classification.domain_label));
    anchored_facts.push(format!(
        "Peran pakar untuk AI eksekutor (bukan penulis prompt): {}",
        target_ai_role
    ));
    if !classification.dynamic_topic_focus.is_empty() {
        anchored_facts.push(format!(
            "Frasa kunci wajib dijaga persis maknanya: {}",
            classification
                .dynamic_topic_focus
                .iter()
                .take(8)
                .cloned()
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    if !entities.numeric_constraints.is_empty() {
        anchored_facts.push(format!(
            "Angka/kuantitas wajib dipertahankan persis: {}",
            entities.numeric_constraints.join(", ")
        ));
    }
    let mut tech_tools: Vec<String> = Vec::new();
    tech_tools.extend(entities.languages_and_tech.iter().cloned());
    tech_tools.extend(
        entities
            .platforms_and_os
            .iter()
            .filter(|p| !p.contains("Compact Viewport"))
            .cloned(),
    );
    tech_tools.extend(entities.tools_and_formats.iter().cloned());
    if !tech_tools.is_empty() {
        anchored_facts.push(format!(
            "Alat/platform yang disebut pengguna: {}",
            tech_tools.join(", ")
        ));
    }
    let facts_block = anchored_facts.join("\n- ");

    // ========================================================================
    // TAHAP 1 (Jika stages >= 2): ANALISIS MENDALAM KEBUTUHAN & ARSITEKTUR
    // ========================================================================
    let mut stage1_brief = String::new();
    if planned_stages >= 2 {
        stages_run += 1;
        let sys_stage1 = if is_id {
            "Kamu adalah Analis Rekayasa Prompt Senior berbahasa Indonesia. Tugasmu di Tahap 1 adalah MEMBEDAH kebutuhan nyata pengguna secara mendalam sebelum prompt ditulis. Pertahankan 100% topik, jenis usaha/hidangan, alat, dan angka asli pengguna — jangan pernah menggantinya dengan hal lain."
        } else {
            "You are a Senior Prompt Engineering Analyst. In Stage 1, deeply analyze the user's real requirements before writing the prompt. Preserve 100% of the exact subject, quantities, and tools from the user."
        };

        let usr_stage1 = if is_id {
            format!(
                "Permintaan mentah pengguna:\n<ide_mentah>\n{}{}\n</ide_mentah>\n\n\
Fakta kunci terverifikasi:\n- {}\n\n\
Jangan menjawab tugasnya sendiri. Susun **Catatan Analisis Prompt (5 Poin)** dalam Bahasa Indonesia yang mencakup:\n\
1. Peran pakar paling tepat untuk AI penjawab.\n\
2. Detail inti dari pengguna (objek, angka, alat/konteks) yang tidak boleh meleset sedikit pun.\n\
3. Rincian penting yang harus diminta di prompt terkait: {}.\n\
4. Kesalahan umum atau kasus tepi nyata di lapangan yang wajib diantisipasi AI.\n\
5. Urutan format jawaban yang ideal agar hasilnya langsung dapat dipraktikkan pengguna.",
                clarified_prompt, context_extras, facts_block, domain_hint
            )
        } else {
            format!(
                "Raw user request:\n<raw_idea>\n{}{}\n</raw_idea>\n\n\
Verified key facts:\n- {}\n\n\
Do NOT answer the task itself. Write a **5-Point Prompt Design Analysis** covering:\n\
1. Best specialist role for the AI.\n\
2. Exact user facts (subject, quantities, tools) that must be preserved accurately.\n\
3. Detailed elements the prompt must demand regarding: {}.\n\
4. Real-world edge cases & common mistakes the AI must handle.\n\
5. Exact structure of the deliverable the AI should return.",
                clarified_prompt, context_extras, facts_block, domain_hint
            )
        };

        let g1: QwenGeneration = qwen.generate_chat(
            sys_stage1,
            &usr_stage1,
            true,
            max_think.min(640),
            340,
            temp,
            0.95,
            rep_pen,
            base_seed,
        );
        total_prompt_toks += g1.prompt_tokens;
        total_think_toks += g1.thinking_tokens;
        total_content_toks += g1.content_tokens;
        total_prefill_ms += g1.prefill_ms;
        total_decode_ms += g1.decode_ms;
        total_ms += g1.total_ms;
        if !g1.thinking.is_empty() {
            combined_thinking.push_str("[Tahap 1 — Bedah Kebutuhan & Celah Masalah]\n");
            combined_thinking.push_str(&g1.thinking);
            combined_thinking.push_str("\n\n");
        }
        stage1_brief = g1.content;
    }

    // ========================================================================
    // TAHAP 2: PENULISAN PROMPT INSTRUKSI PAKAR DARI NOL (BEBAS TEMPLAT)
    // ========================================================================
    stages_run += 1;
    let fmt_guide = format_skeleton_instruction(req.output_format, is_id);

    let sys_stage2 = if is_id {
        format!(
            "Tugasmu adalah menulis **PROMPT INSTRUKSI LENGKAP, PANJANG, DAN MENDALAM** dalam Bahasa Indonesia baku agar pengguna bisa menempelkannya ke AI lain untuk hasil kelas pakar.\n\n\
Pedoman wajib:\n\
1. Awali prompt dengan menetapkan peran pakar untuk AI eksekutor: \"Anda berperan sebagai {}\" (JANGAN pernah menyebut peran penulis prompt/arsitek prompt di dalam isi prompt!).\n\
2. Tulis sebagai **perintah kerja rinci kepada AI**, JANGAN menjawab sendiri tugas pengguna dan JANGAN menyalin kalimat mentah pengguna kata demi kata.\n\
3. Pertahankan secara akurat 100% topik, jenis usaha/hidangan, alat, dan angka asli pengguna (jangan mengubah makna angka atau mengarang angka yang tidak disebut pengguna!).\n\
4. Uraikan secara luas, konkret, dan bernomor seluruh rincian mengenai: {}.\n\
5. Jangan memendekkan penjelasan — tuliskan setiap sub-komponen, aturan validasi, kasus tepi, dan urutan hasil secara panjang lebar dan terstruktur.\n\
6. Jangan menuliskan tag palsu seperti `</prompt>`, `</code>`, atau blok kode ```markdown yang berulang-ulang.\n\
7. {}\n\
8. Keluarkan HANYA naskah prompt siap salin tanpa kalimat pengantar.",
            target_ai_role, domain_hint, fmt_guide
        )
    } else {
        format!(
            "Write a **COMPLETE, LONG, DEEPLY DETAILED INSTRUCTIONAL PROMPT** that the user will paste into an AI assistant.\n\
Rules:\n\
1. Open by assigning this specialist persona to the target AI: `You are {}` (NEVER write prompt-architect as the role inside the prompt!).\n\
2. Address the AI in imperative form. NEVER answer the user's task yourself and NEVER copy the raw user sentence verbatim.\n\
3. Preserve 100% of the exact subject, quantities, and tools from the user without inventing fake numbers.\n\
4. Expand every detail thoroughly without summarizing prematurely, covering: {}.\n\
5. Never emit bogus tags like `</prompt>` or repeated ```markdown fences.\n\
6. {}\n\
7. Output ONLY the ready-to-copy prompt.",
            target_ai_role, domain_hint, fmt_guide
        )
    };

    let usr_stage2 = if is_id {
        if !stage1_brief.trim().is_empty() {
            format!(
                "Kebutuhan awal pengguna:\n<ide_awal>\n{}{}\n</ide_awal>\n\n\
Fakta kunci wajib akurat:\n- {}\n\n\
Hasil analisis Tahap 1:\n<analisis_tahap_1>\n{}\n</analisis_tahap_1>\n\n\
Tulislah sekarang **Prompt Instruksi Lengkap** dalam Bahasa Indonesia baku yang terstruktur rapi, tajam, setia 100% pada fakta kunci di atas, dan siap langsung diberikan kepada AI eksekutor.",
                clarified_prompt, context_extras, facts_block, stage1_brief.trim()
            )
        } else {
            format!(
                "Kebutuhan awal pengguna:\n<ide_awal>\n{}{}\n</ide_awal>\n\n\
Fakta kunci wajib akurat:\n- {}\n\n\
Susunlah **Prompt Instruksi Lengkap** dalam Bahasa Indonesia baku yang memerintahkan AI spesialis untuk menuntaskan kebutuhan tersebut secara mendalam tanpa mengulang kalimat mentah di atas.",
                clarified_prompt, context_extras, facts_block
            )
        }
    } else if !stage1_brief.trim().is_empty() {
        format!(
            "Original user idea:\n<raw_idea>\n{}{}\n</raw_idea>\n\n\
Verified key facts:\n- {}\n\n\
Stage 1 Analysis:\n<stage_1_analysis>\n{}\n</stage_1_analysis>\n\n\
Now write the complete, richly structured **Instructional Prompt** ready to send to an expert AI assistant.",
            clarified_prompt, context_extras, facts_block, stage1_brief.trim()
        )
    } else {
        format!(
            "Original user idea:\n<raw_idea>\n{}{}\n</raw_idea>\n\n\
Verified key facts:\n- {}\n\n\
Write the complete, richly structured **Instructional Prompt** instructing an expert AI assistant, without repeating the raw wording above.",
            clarified_prompt, context_extras, facts_block
        )
    };

    let g2: QwenGeneration = qwen.generate_chat(
        &sys_stage2,
        &usr_stage2,
        true,
        max_think,
        max_ans,
        temp,
        0.95,
        rep_pen,
        base_seed.wrapping_add(101),
    );
    total_prompt_toks += g2.prompt_tokens;
    total_think_toks += g2.thinking_tokens;
    total_content_toks += g2.content_tokens;
    total_prefill_ms += g2.prefill_ms;
    total_decode_ms += g2.decode_ms;
    total_ms += g2.total_ms;
    if !g2.thinking.is_empty() {
        if !combined_thinking.is_empty() {
            combined_thinking.push_str("[Tahap 2 — Perancangan Struktur & Penulisan Prompt]\n");
        }
        combined_thinking.push_str(&g2.thinking);
    }

    let mut best_draft = strip_outer_wrappers(g2.content.trim(), req.output_format);

    // ========================================================================
    // TAHAP 2B (Untuk Comprehensive / Mega saat planned_stages >= 2):
    // Penulisan Bab Lanjutan oleh Qwen3 (Kasus Tepi Nyata, Validasi & Kontrak Keluaran)
    // agar naskah orisinal Qwen3 sendiri 2x lebih kaya dan mendalam!
    // ========================================================================
    if planned_stages >= 2
        && matches!(req.depth, PromptDepth::Comprehensive | PromptDepth::Mega)
        && req.output_format != PromptFormat::Json
    {
        stages_run += 1;
        let sys_stage2b = if is_id {
            format!(
                "Lanjutkan penulisan **BAGIAN LANJUTAN PROMPT INSTRUKSI** untuk AI yang berperan sebagai {}.\n\
JANGAN mengulang bagian awal yang sudah ditulis. Tuliskan bagian baru yang panjang dan konkret meliputi:\n\
- Daftar skenario tepi dan kesalahan lapangan spesifik topik yang wajib ditangani AI.\n\
- Aturan validasi, batasan keamanan/kualitas, dan pengecekan mandiri.\n\
- Urutan rinci format jawaban akhir yang wajib diserahkan AI.\n\
Fokuskan sepenuhnya pada: {}. Keluarkan HANYA bagian lanjutan dalam Bahasa Indonesia baku.",
                target_ai_role, domain_hint
            )
        } else {
            format!(
                "Write the **CONTINUATION SECTION** of the instructional prompt addressed to {}. Do NOT repeat the opening already written. Add concrete edge cases, validation boundaries, troubleshooting directives, and exact output structure covering: {}. Output ONLY the continuation.",
                target_ai_role, domain_hint
            )
        };
        let usr_stage2b = if is_id {
            format!(
                "Fakta kunci wajib akurat:\n- {}\n\nRingkasan bagian pertama yang sudah ditulis:\n{}\n\nTulislah sekarang **Bagian Lanjutan Prompt** (Skenario Tepi, Validasi Ketat, Anti-Gagal & Struktur Keluaran Akhir) secara rinci dan segar:",
                facts_block,
                best_draft.chars().take(700).collect::<String>()
            )
        } else {
            format!(
                "Verified facts:\n- {}\n\nOpening section already written:\n{}\n\nNow write the detailed continuation (Edge Cases, Validation, Anti-Failure & Deliverable Contract):",
                facts_block,
                best_draft.chars().take(700).collect::<String>()
            )
        };
        let g2b: QwenGeneration = qwen.generate_chat(
            &sys_stage2b,
            &usr_stage2b,
            true,
            max_think.min(480),
            max_ans.min(720),
            temp,
            0.95,
            rep_pen,
            base_seed.wrapping_add(157),
        );
        total_prompt_toks += g2b.prompt_tokens;
        total_think_toks += g2b.thinking_tokens;
        total_content_toks += g2b.content_tokens;
        total_prefill_ms += g2b.prefill_ms;
        total_decode_ms += g2b.decode_ms;
        total_ms += g2b.total_ms;
        if !g2b.thinking.is_empty() {
            combined_thinking.push_str("\n\n[Tahap 2B — Pendalaman Skenario Tepi & Kontrak Keluaran]\n");
            combined_thinking.push_str(&g2b.thinking);
        }
        let cont = strip_outer_wrappers(g2b.content.trim(), req.output_format);
        if cont.split_whitespace().count() >= 45 {
            best_draft.push_str("\n\n");
            best_draft.push_str(&cont);
        }
    }

    // ========================================================================
    // TAHAP 3: AUDIT & PENAJAMAN AKHIR (Aktif pada level `Max`, ATAU otomatis
    // bila draf Tahap 2 belum bergaya instruksi ke AI / terlalu pendek!)
    // ========================================================================
    let min_words = if planned_stages >= 2 { 140 } else { 85 };
    let needs_repair = looks_like_direct_answer_instead_of_prompt(&best_draft, req.output_format, is_id)
        || contains_verbatim_raw_echo(&best_draft, &req.raw_prompt)
        || best_draft.split_whitespace().count() < min_words;

    if planned_stages >= 3 || needs_repair {
        stages_run += 1;
        let sys_stage3 = if is_id {
            format!(
                "Kamu adalah Editor Utama Arsitektur Prompt Bahasa Indonesia.\n\
Tugasmu: sempurnakan dan perdalam draf prompt berikut agar:\n\
1. 100% berupa **perintah instruksi kerja kepada AI pakar** (dibuka dengan penetapan peran ahli AI, misi & konteks lapangan asli, spesifikasi teknis/komponen mendalam, batasan & skenario tepi, serta struktur keluaran yang diminta).\n\
2. Pertahankan 100% jenis usaha, objek, bahan, jumlah, dan platform asli dari pengguna tanpa mengubahnya ke bidang lain.\n\
3. Bahasa Indonesianya sangat rapi, alami, berwibawa, dan bebas kesalahan ejaan/istilah janggal.\n\
4. Tidak menyalin kalimat mentah pengguna dan tidak menjawab soalnya sendiri.\n\
5. {}\n\
Keluarkan HANYA prompt final hasil penyempurnaan.",
                fmt_guide
            )
        } else {
            format!(
                "You are a Chief Prompt Editor. Refine and expand the draft below so it is 100% an authoritative instructional prompt addressed TO an expert AI, preserving the exact user subject/domain/numbers in crystal-clear language with rich technical specificity and zero raw user echoing. {}\nOutput ONLY the final refined prompt.",
                fmt_guide
            )
        };

        let usr_stage3 = if is_id {
            format!(
                "Maksud pengguna: {}\n\nCatatan analisis:\n{}\n\nDraf awal yang harus diperbaiki dan diperdalam:\n<draf_awal>\n{}\n</draf_awal>\n\nTuliskan versi final Prompt Instruksi AI yang jauh lebih tajam, terstruktur rapi, dan lengkap:",
                clarified_prompt,
                if stage1_brief.is_empty() { "(langsung)" } else { stage1_brief.trim() },
                best_draft
            )
        } else {
            format!(
                "User goal: {}\n\nDraft to refine and deepen into an authoritative AI prompt:\n<draft>\n{}\n</draft>\n\nWrite the final polished prompt:",
                clarified_prompt, best_draft
            )
        };

        let g3: QwenGeneration = qwen.generate_chat(
            &sys_stage3,
            &usr_stage3,
            true,
            max_think,
            max_ans + 120,
            0.52,
            0.92,
            rep_pen,
            base_seed.wrapping_add(202),
        );
        total_prompt_toks += g3.prompt_tokens;
        total_think_toks += g3.thinking_tokens;
        total_content_toks += g3.content_tokens;
        total_prefill_ms += g3.prefill_ms;
        total_decode_ms += g3.decode_ms;
        total_ms += g3.total_ms;
        if !g3.thinking.is_empty() {
            combined_thinking.push_str("\n\n[Tahap 3 — Audit Kritis & Penyempurnaan Bahasa]\n");
            combined_thinking.push_str(&g3.thinking);
        }
        let cleaned_g3 = strip_outer_wrappers(g3.content.trim(), req.output_format);
        if cleaned_g3.split_whitespace().count() >= 60 {
            best_draft = cleaned_g3;
        }
    }

    if compliance.clarity_mode != ClarityMode::PreserveExact && !compliance.clarifications.is_empty() {
        let (_, cleaned) = evaluate_compliance(
            &best_draft,
            &entities.detected_language,
            compliance.clarity_mode,
        );
        best_draft = cleaned;
    }

    if req.output_format == PromptFormat::Json && parse_json(&best_draft).is_err() {
        best_draft = JsonValue::obj(vec![
            ("peran_ai", JsonValue::str_val(&classification.domain_label)),
            ("prompt_terstruktur", JsonValue::str_val(best_draft.trim())),
            (
                "batasan",
                JsonValue::arr_str(&entities.negative_constraints),
            ),
        ])
        .to_json_pretty();
    }

    QwenArchitectResult {
        prompt_text: best_draft,
        thinking_text: combined_thinking,
        stages_executed: stages_run,
        prompt_tokens: total_prompt_toks,
        thinking_tokens: total_think_toks,
        content_tokens: total_content_toks,
        prefill_ms: total_prefill_ms,
        decode_ms: total_decode_ms,
        total_ms,
    }
}

fn contains_verbatim_raw_echo(draft: &str, raw_prompt: &str) -> bool {
    let raw_trimmed = raw_prompt.trim().to_lowercase();
    if raw_trimmed.split_whitespace().count() < 6 {
        return false;
    }
    draft.to_lowercase().contains(&raw_trimmed)
}

fn looks_like_direct_answer_instead_of_prompt(
    text: &str,
    fmt: PromptFormat,
    is_id: bool,
) -> bool {
    if fmt == PromptFormat::Json {
        return !text.contains('{') || !text.contains('}');
    }
    let low = text.trim().to_lowercase();
    let bad_openers = [
        "berikut adalah resep",
        "berikut resep",
        "tentu, berikut",
        "baik, berikut",
        "sure, here is",
        "here is the recipe",
    ];
    if bad_openers.iter().any(|b| low.starts_with(b)) {
        return true;
    }
    if is_id {
        let role_or_frame_markers = [
            "anda adalah",
            "anda berperan",
            "bertindaklah sebagai",
            "kamu adalah",
            "kamu berperan",
            "peran anda",
            "tugas anda",
            "tugas utama anda",
            "=== system prompt ===",
            "## objective",
            "## context",
            "<role",
            "<peran",
            "<system",
        ];
        !role_or_frame_markers.iter().any(|m| low.contains(m))
    } else {
        let role_or_frame_markers = [
            "you are",
            "act as",
            "your task",
            "your role",
            "your mission",
            "=== system prompt ===",
            "## objective",
            "## context",
            "<role",
            "<system",
        ];
        !role_or_frame_markers.iter().any(|m| low.contains(m))
    }
}

fn strip_outer_wrappers(s: &str, fmt: PromptFormat) -> String {
    let mut owned = s
        .replace("<think>", "")
        .replace("</think>", "")
        .replace("<prompt>", "")
        .replace("</prompt>", "")
        .replace("</code>", "");
    let mut t = owned.trim();
    if let Some(inner) = t.strip_prefix("<final>").and_then(|r| r.strip_suffix("</final>")) {
        t = inner.trim();
    }
    if t.starts_with("# # ") {
        t = &t[2..];
    }
    if (fmt == PromptFormat::Json
        || fmt == PromptFormat::Xml
        || fmt == PromptFormat::Markdown
        || fmt == PromptFormat::Hikayat)
        && t.starts_with("```")
    {
        if let Some(nl_pos) = t.find('\n') {
            let body = &t[nl_pos + 1..];
            if let Some(end_fence) = body.rfind("```") {
                owned = body[..end_fence].trim().to_string();
                return owned;
            }
        }
    }
    t.to_string()
}
