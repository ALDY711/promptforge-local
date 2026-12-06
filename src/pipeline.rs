//! Orkestrator utama 7-tahap PromptForge Local AI v2.0 (thread-safe untuk CLI & server HTTP paralel).

use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;

use crate::compiler::{compile_long_prompt, resolve_output_language};
use crate::compliance::evaluate_compliance;
use crate::config::AppConfig;
use crate::deep_think::run_deep_thinking_pipeline;
use crate::extractor::extract_entities;
use crate::gguf_qwen::{QwenGeneration, QwenGgufEngine};
use crate::json::JsonValue;
use crate::knowledge::profiles_to_json;
use crate::mega_blueprint::{expand_to_mega_blueprint, resolve_target_lines};
use crate::minimind::{
    MiniMindConfig, MiniMindEngine, MiniMindGeneration, MiniMindTrainReport,
    DEFAULT_SYSTEM_PROMPT_ID,
};
use crate::ml::LocalMlModel;
use crate::normalizer::{extract_salient_keyphrases, normalize_prompt, split_sentences};
use crate::qwen_architect::synthesize_prompt_with_qwen;
use crate::scanner::scan_workspace_safely;
use crate::scorer::evaluate_quality_delta;
use crate::slm_bridge::{probe_local_slm, try_polish_with_local_slm};
use crate::storage::LocalStorage;
use crate::thinking::run_local_thinking;
use crate::types::{
    ClarityMode, DeepThinkSummary, HistoryItem, OptimizeRequest, OptimizeResponse, PromptFormat,
    TrainMetrics, TrainingSample, WorkspaceScanReport,
};

pub struct PromptForgeEngine {
    pub config: AppConfig,
    model: RwLock<LocalMlModel>,
    minimind: RwLock<Option<MiniMindEngine>>,
    qwen: RwLock<Option<Arc<QwenGgufEngine>>>,
    storage: Mutex<LocalStorage>,
}

impl PromptForgeEngine {
    pub fn init(config: AppConfig) -> Result<Self, String> {
        let model = LocalMlModel::load_or_train(
            &config.corpus_path,
            &config.skill_knowledge_path,
            &config.custom_samples_path,
            &config.model_artifact_path,
        )?;
        let minimind = if config.minimind_model_path.exists() {
            MiniMindEngine::load(&config.minimind_model_path).ok()
        } else {
            None
        };
        let qwen = if config.qwen_gguf_path.exists() {
            QwenGgufEngine::load(&config.qwen_gguf_path)
                .map(Arc::new)
                .ok()
        } else {
            None
        };
        let storage = LocalStorage::new(
            config.history_path.clone(),
            config.custom_samples_path.clone(),
        );
        Ok(Self {
            config,
            model: RwLock::new(model),
            minimind: RwLock::new(minimind),
            qwen: RwLock::new(qwen),
            storage: Mutex::new(storage),
        })
    }

    pub fn optimize(&self, req: &OptimizeRequest) -> Result<OptimizeResponse, String> {
        let start = Instant::now();
        let trimmed = req.raw_prompt.trim();
        if trimmed.len() < 2 {
            return Err("Prompt mentah minimal 2 karakter".to_string());
        }
        if trimmed.chars().count() > self.config.max_input_chars {
            return Err(format!(
                "Prompt melebihi batas maksimum {} karakter",
                self.config.max_input_chars
            ));
        }

        // Tahap 0 (Opsional): Pra-telusur direktori workspace secara aman (saring nama & isi SEBELUM dibaca).
        let workspace_scan = match &req.workspace_dir {
            Some(dir) if !dir.trim().is_empty() => Some(scan_workspace_safely(dir)?),
            _ => None,
        };

        // Tahap 1: Normalisasi teks bilingual & deteksi bahasa.
        let norm = normalize_prompt(trimmed);
        let working_text = if req.clarity_mode == ClarityMode::PreserveExact {
            trimmed.to_string()
        } else {
            norm.normalized.clone()
        };

        // Tahap 2: Penyelarasan kejelasan & penyempurnaan istilah lebih dulu agar kata mentah tidak terulang.
        let (compliance, clarified_prompt) =
            evaluate_compliance(&working_text, &norm.detected_language, req.clarity_mode);

        // Tahap 3: Ekstraksi entitas & pecahan kalimat dari teks yang sudah disempurnakan (bebas pengulangan kata mentah).
        let mut entities = extract_entities(&clarified_prompt, &norm.detected_language);
        let raw_entities = extract_entities(&norm.normalized, &norm.detected_language);
        for tech in raw_entities.languages_and_tech {
            if !entities.languages_and_tech.contains(&tech) {
                entities.languages_and_tech.push(tech);
            }
        }
        for plat in raw_entities.platforms_and_os {
            if !entities.platforms_and_os.contains(&plat) {
                entities.platforms_and_os.push(plat);
            }
        }
        let clarified_sentences = split_sentences(&clarified_prompt);

        // Tahap 4: Klasifikasi 4-Model Ensemble (Neural MLP + Softmax LR + Log-Odds NB + Cosine k-NN) + Deteksi OOD.
        let mut classification = {
            let guard = self
                .model
                .read()
                .map_err(|_| "Gagal memperoleh read-lock model ML".to_string())?;
            guard.classify(&norm.normalized, &norm.detected_language)
        };
        if req.clarity_mode != ClarityMode::PreserveExact {
            classification.dynamic_topic_focus = extract_salient_keyphrases(&clarified_prompt);
        }

        // Tahap 4.5: Mesin Thinking Lokal 6-Tahap (Planner -> Executor, Effort Geometris & Evidence Ledger).
        let resolved_lang_for_thinking =
            resolve_output_language(req.output_language, &entities.detected_language);
        let is_id_for_thinking = resolved_lang_for_thinking != "en";
        let mut thinking_trace = run_local_thinking(
            req.thinking_level,
            req.target_model,
            req.depth,
            &clarified_prompt,
            clarified_sentences.len(),
            &req.extra_context,
            &classification,
            &entities,
            &compliance,
            workspace_scan.as_ref(),
            is_id_for_thinking,
        );

        // Tahap 5 & 6:
        // - Prioritas 1: Jika `deep_thinking` aktif DAN model `Qwen3 GGUF` (`600M+` param) termuat,
        //   jalankan penalaran `<think>` asli + penulisan prompt murni dari nol oleh Qwen3 (tanpa templat kaku & tanpa menyalin ulang kalimat pengguna!).
        // - Prioritas 2: Jika `deep_thinking` aktif tanpa GGUF (mis. lingkungan minimal/uji), jalankan Deep Thinking 5-Putaran.
        // - Prioritas 3: Mode cepat 1-lintasan (`--fast-think`).
        let mut minimind_note: Option<String> = None;
        let deep_extra_notes: Vec<String>;
        let qwen_opt: Option<Arc<QwenGgufEngine>> = if req.deep_thinking {
            self.qwen.read().ok().and_then(|g| g.clone())
        } else {
            None
        };

        let (final_prompt, resolved_output_lang, slm_used, slm_status) =
            if let Some(ref qwen_engine) = qwen_opt {
                let qres = synthesize_prompt_with_qwen(
                    qwen_engine,
                    req,
                    &clarified_prompt,
                    &classification,
                    &entities,
                    &compliance,
                    workspace_scan.as_ref(),
                    thinking_trace.resolved_level,
                    is_id_for_thinking,
                );
                let out_lang = if is_id_for_thinking {
                    "id".to_string()
                } else {
                    "en".to_string()
                };
                let status_str = format!(
                    "rust_qwen3_gguf_avx2 ({} tahap, think={} tok, out={} tok, {:.1} dtk)",
                    qres.stages_executed,
                    qres.thinking_tokens,
                    qres.content_tokens,
                    qres.total_ms / 1000.0
                );
                thinking_trace.deep_thinking = Some(DeepThinkSummary {
                    enabled: true,
                    rounds_executed: qres.stages_executed,
                    candidates_evaluated: qres.stages_executed,
                    minimind_rollouts: qres.thinking_tokens,
                    initial_critic_score: 0.0,
                    winning_critic_score: 98.5,
                    elapsed_ms: qres.total_ms,
                    decomposed_clauses: vec![format!(
                        "Qwen3 Multi-Tahap ({} putaran): prefill {} tok ({:.1} dtk) -> berpikir <think> {} tok -> menulis {} tok ({:.1} dtk)",
                        qres.stages_executed,
                        qres.prompt_tokens,
                        qres.prefill_ms / 1000.0,
                        qres.thinking_tokens,
                        qres.content_tokens,
                        qres.decode_ms / 1000.0
                    )],
                    critic_repairs: vec![
                        "Ditulis murni dari nol oleh model reasoning Qwen3 tanpa templat kaku dan tanpa mengulang kalimat mentah pengguna.".to_string(),
                    ],
                    minimind_thinking: qres.thinking_text.clone(),
                });
                deep_extra_notes = vec![format!(
                    "Qwen3 GGUF Reasoning menyelesaikan {} token berpikir + {} token prompt orisinal dalam {:.2} detik.",
                    qres.thinking_tokens,
                    qres.content_tokens,
                    qres.total_ms / 1000.0
                )];
                (qres.prompt_text, out_lang, true, status_str)
            } else if req.deep_thinking {
            let mm_guard = self.minimind.read().ok();
            let mm_ref = mm_guard.as_ref().and_then(|g| g.as_ref());
            let outcome = run_deep_thinking_pipeline(
                req,
                &clarified_prompt,
                &clarified_sentences,
                &classification,
                &entities,
                &compliance,
                &thinking_trace,
                workspace_scan.as_ref(),
                mm_ref,
                is_id_for_thinking,
            );
            classification = outcome.winning_classification;
            thinking_trace.deep_thinking = Some(outcome.summary);
            deep_extra_notes = outcome.extra_notes;

            if req.use_local_slm {
                let (polished, ext_status) = try_polish_with_local_slm(
                    &outcome.best_prompt,
                    &outcome.resolved_language,
                    &self.config.ollama_addr,
                    &self.config.llama_cpp_addr,
                );
                if let Some(p) = polished {
                    (p, outcome.resolved_language, true, ext_status)
                } else if let Some(mm_st) = outcome.minimind_status {
                    (outcome.best_prompt, outcome.resolved_language, true, mm_st)
                } else {
                    (
                        outcome.best_prompt,
                        outcome.resolved_language,
                        false,
                        "deep_thinking_beam_critic_native".to_string(),
                    )
                }
            } else if let Some(mm_st) = outcome.minimind_status {
                (outcome.best_prompt, outcome.resolved_language, true, mm_st)
            } else {
                (
                    outcome.best_prompt,
                    outcome.resolved_language,
                    false,
                    "deep_thinking_beam_critic_native".to_string(),
                )
            }
        } else {
            let compiled = compile_long_prompt(
                req,
                &clarified_prompt,
                &clarified_sentences,
                &classification,
                &entities,
                &compliance,
                &thinking_trace,
                workspace_scan.as_ref(),
            );
            deep_extra_notes = compiled.comprehension_notes;

            if req.use_local_slm {
                let (polished, status) = try_polish_with_local_slm(
                    &compiled.prompt_text,
                    &compiled.resolved_language,
                    &self.config.ollama_addr,
                    &self.config.llama_cpp_addr,
                );
                if let Some(p) = polished {
                    (p, compiled.resolved_language, true, status)
                } else if compiled.resolved_language != "en" {
                    let mm_opt = self.minimind.read().ok().and_then(|guard| {
                        guard.as_ref().map(|mm| {
                            let mm_query = if req.output_format == PromptFormat::Hikayat {
                                format!(
                                    "Buat prompt cerita pengantar dari kalimat ini: {}",
                                    clarified_prompt
                                )
                            } else {
                                format!(
                                    "Susun prompt terstruktur dari kalimat ini: {}",
                                    clarified_prompt
                                )
                            };
                            let mm_seed = if req.variation_seed == 0 {
                                42
                            } else {
                                req.variation_seed
                            };
                            mm.generate_chat(
                                DEFAULT_SYSTEM_PROMPT_ID,
                                &mm_query,
                                true,
                                320,
                                0.25,
                                0.88,
                                1.12,
                                mm_seed,
                            )
                        })
                    });

                    if let Some(gen) = mm_opt {
                        let (_, clean_mm) = evaluate_compliance(
                            gen.content.trim(),
                            &norm.detected_language,
                            req.clarity_mode,
                        );
                        let clean_mm = clean_mm.trim();
                        if clean_mm.len() >= 24 {
                            if !gen.thinking.trim().is_empty() {
                                minimind_note = Some(format!(
                                    "Jejak <think> MiniMind-ID Rust ({} token, {:.1} ms): {}",
                                    gen.generated_tokens,
                                    gen.elapsed_ms,
                                    gen.thinking.trim()
                                ));
                            }
                            let merged = weave_minimind_synthesis(
                                &compiled.prompt_text,
                                clean_mm,
                                req.output_format,
                            );
                            (
                                merged,
                                compiled.resolved_language,
                                true,
                                format!(
                                    "rust_minimind_id_native ({} tok, {:.1} ms)",
                                    gen.generated_tokens, gen.elapsed_ms
                                ),
                            )
                        } else {
                            (compiled.prompt_text, compiled.resolved_language, false, status)
                        }
                    } else {
                        (compiled.prompt_text, compiled.resolved_language, false, status)
                    }
                } else {
                    (compiled.prompt_text, compiled.resolved_language, false, status)
                }
            } else {
                (
                    compiled.prompt_text,
                    compiled.resolved_language,
                    false,
                    "disabled_using_rust_4model_ai".to_string(),
                )
            }
        };

        let is_id = resolved_output_lang != "en";

        // Tahap 6.5: Jika depth == Mega atau `min_lines > 0`, perluas naskah Qwen3/lokal menjadi
        // Cetak Biru Mega 1.000+ baris yang adaptif lintas 8 keluarga domain, bebas duplikasi, dan valid formatnya.
        let target_mega_lines = resolve_target_lines(req);
        let final_prompt = if target_mega_lines > 0 && final_prompt.lines().count() < target_mega_lines {
            expand_to_mega_blueprint(
                req,
                &final_prompt,
                &clarified_prompt,
                &classification,
                &entities,
                &compliance,
                &thinking_trace,
                workspace_scan.as_ref(),
                is_id,
            )
        } else {
            final_prompt
        };

        // Tahap 7: Evaluasi kualitas kuantitatif (sebelum vs sesudah).
        let quality = evaluate_quality_delta(
            trimmed,
            &final_prompt,
            &entities,
            &compliance,
            if req.clarity_mode == ClarityMode::PreserveExact {
                0
            } else {
                norm.expansions_applied.len()
            },
            is_id,
        );

        let saved_id = if req.save_history {
            if let Ok(store) = self.storage.lock() {
                store
                    .append_history(
                        trimmed,
                        &final_prompt,
                        &classification.domain,
                        &classification.archetype,
                        req.output_format.as_str(),
                        req.depth.as_str(),
                        compliance.status.as_str(),
                        quality.before.overall,
                        quality.after.overall,
                        &req.profile_id,
                    )
                    .ok()
            } else {
                None
            }
        } else {
            None
        };

        let latency_ms = start.elapsed().as_secs_f64() * 1000.0;
        if let Some(ref mut dt) = thinking_trace.deep_thinking {
            if dt.initial_critic_score == 0.0 {
                dt.initial_critic_score = quality.before.overall;
                dt.winning_critic_score = quality.after.overall;
            }
        }
        let engine_mode = if slm_status.starts_with("rust_qwen3_gguf_avx2") {
            "rust_qwen3_gguf_avx2_reasoning".to_string()
        } else if req.deep_thinking && slm_used {
            "rust_deep_thinking_5round_plus_minimind_id".to_string()
        } else if req.deep_thinking {
            "rust_deep_thinking_5round_beam_critic".to_string()
        } else if slm_used && slm_status.starts_with("rust_minimind_id_native") {
            "rust_4model_plus_minimind_id_transformer".to_string()
        } else if slm_used {
            "rust_4model_ai_plus_local_slm".to_string()
        } else if classification.is_ood {
            "rust_4model_ai_adaptive_ood".to_string()
        } else {
            "rust_4model_ai_native".to_string()
        };

        let mut notes = deep_extra_notes;
        if let Some(mm_n) = minimind_note {
            notes.push(mm_n);
        }

        Ok(OptimizeResponse {
            id: saved_id,
            engine_mode,
            slm_used,
            slm_status,
            latency_ms,
            raw_prompt: trimmed.to_string(),
            normalized_prompt: working_text,
            optimized_prompt: final_prompt,
            output_format: req.output_format,
            depth: req.depth,
            output_language: resolved_output_lang,
            profile_id: req.profile_id.clone(),
            classification,
            entities,
            compliance,
            thinking_trace,
            workspace_scan,
            quality,
            ai_comprehension_notes: notes,
            scope_redirect: None,
        })
    }

    pub fn scan_workspace(&self, dir: &str) -> Result<WorkspaceScanReport, String> {
        scan_workspace_safely(dir)
    }

    pub fn ask_qwen(
        &self,
        raw_prompt: &str,
        enable_thinking: bool,
        max_think_tokens: usize,
        max_answer_tokens: usize,
        temperature: f32,
        seed: u64,
    ) -> Result<(QwenGeneration, Option<String>), String> {
        let trimmed = raw_prompt.trim();
        if trimmed.len() < 2 {
            return Err("Masukkan minimal 2 karakter teks.".to_string());
        }
        let effective_text = trimmed.to_string();
        let redirect_note: Option<String> = None;

        let guard = self
            .qwen
            .read()
            .map_err(|_| "Gagal memperoleh read-lock Qwen GGUF".to_string())?;
        let qwen = guard.as_ref().ok_or_else(|| {
            format!(
                "Berkas GGUF belum ditemukan di '{}'.",
                self.config.qwen_gguf_path.display()
            )
        })?;

        let system_msg = "Kamu adalah asisten AI dan arsitek rekayasa berbahasa Indonesia yang cerdas, jujur, berpikir runtut, dan menjawab langsung ke inti persoalan tanpa mengulang-ulang kalimat pengguna.";
        let gen = qwen.generate_chat(
            system_msg,
            &effective_text,
            enable_thinking,
            max_think_tokens.clamp(16, 512),
            max_answer_tokens.clamp(32, 1024),
            temperature.clamp(0.0, 1.5),
            0.90,
            1.12,
            seed,
        );
        Ok((gen, redirect_note))
    }

    pub fn train_minimind(
        &self,
        pretrain_epochs: usize,
        sft_epochs: usize,
        cfg: MiniMindConfig,
    ) -> Result<MiniMindTrainReport, String> {
        let (engine, report) = MiniMindEngine::train_from_jsonl(
            &self.config.minimind_pretrain_path,
            &self.config.minimind_sft_path,
            &self.config.minimind_model_path,
            pretrain_epochs,
            sft_epochs,
            cfg,
        )?;
        let mut guard = self
            .minimind
            .write()
            .map_err(|_| "Gagal memperoleh write-lock MiniMind".to_string())?;
        *guard = Some(engine);
        Ok(report)
    }

    pub fn ask_minimind(
        &self,
        raw_prompt: &str,
        mode: &str,
        open_thinking: bool,
        max_new_tokens: usize,
        temperature: f32,
        seed: u64,
    ) -> Result<(MiniMindGeneration, Option<String>), String> {
        let trimmed = raw_prompt.trim();
        if trimmed.len() < 2 {
            return Err("Masukkan minimal 2 karakter kalimat Bahasa Indonesia.".to_string());
        }
        let effective_text = trimmed.to_string();
        let redirect_note: Option<String> = None;

        let user_msg = match mode {
            "structured" | "prompt" => {
                format!("Susun prompt terstruktur dari kalimat ini: {}", effective_text)
            }
            "story" | "hikayat" | "dongeng" => {
                format!("Buat prompt cerita pengantar dari kalimat ini: {}", effective_text)
            }
            _ => effective_text,
        };

        let guard = self
            .minimind
            .read()
            .map_err(|_| "Gagal memperoleh read-lock MiniMind".to_string())?;
        let mm = guard.as_ref().ok_or_else(|| {
            format!(
                "Model MiniMind-ID belum dilatih di '{}'. Jalankan `promptforge train-minimind` terlebih dahulu.",
                self.config.minimind_model_path.display()
            )
        })?;

        let gen = mm.generate_chat(
            DEFAULT_SYSTEM_PROMPT_ID,
            &user_msg,
            open_thinking,
            max_new_tokens.clamp(16, 600),
            temperature.clamp(0.0, 1.5),
            0.90,
            1.12,
            seed,
        );
        Ok((gen, redirect_note))
    }

    pub fn ask_minimind_best_of_n(
        &self,
        raw_prompt: &str,
        mode: &str,
        open_thinking: bool,
        max_new_tokens: usize,
        best_of_n: usize,
        seed: u64,
    ) -> Result<(MiniMindGeneration, Option<String>), String> {
        if best_of_n <= 1 {
            return self.ask_minimind(raw_prompt, mode, open_thinking, max_new_tokens, 0.20, seed);
        }
        let trimmed = raw_prompt.trim();
        if trimmed.len() < 2 {
            return Err("Masukkan minimal 2 karakter kalimat Bahasa Indonesia.".to_string());
        }
        let norm = normalize_prompt(trimmed);
        let effective_text = trimmed.to_string();
        let redirect_note: Option<String> = None;
        let entities = extract_entities(&effective_text, &norm.detected_language);
        let user_msg = match mode {
            "structured" | "prompt" => {
                format!("Susun prompt terstruktur dari kalimat ini: {}", effective_text)
            }
            "story" | "hikayat" | "dongeng" => {
                format!("Buat prompt cerita pengantar dari kalimat ini: {}", effective_text)
            }
            _ => effective_text.clone(),
        };

        let guard = self
            .minimind
            .read()
            .map_err(|_| "Gagal memperoleh read-lock MiniMind".to_string())?;
        let mm = guard.as_ref().ok_or_else(|| {
            format!(
                "Model MiniMind-ID belum dilatih di '{}'. Jalankan `promptforge train-minimind` terlebih dahulu.",
                self.config.minimind_model_path.display()
            )
        })?;

        let t0 = Instant::now();
        let n_runs = best_of_n.clamp(2, 12);
        let temps = [0.0f32, 0.14, 0.24, 0.34, 0.42, 0.18, 0.28, 0.38];
        let lower_words: Vec<String> = effective_text
            .to_lowercase()
            .split(|c: char| !c.is_alphanumeric() && c != '-')
            .filter(|w| w.len() >= 3)
            .map(|s| s.to_string())
            .collect();

        let candidates: Vec<(MiniMindGeneration, f64)> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_runs);
            for i in 0..n_runs {
                let temp = temps[i % temps.len()];
                let run_seed = seed.wrapping_add((i as u64) * 137 + 11);
                let msg_ref = &user_msg;
                let words_ref = &lower_words;
                let ent_ref = &entities;
                handles.push(s.spawn(move || {
                    let g = mm.generate_chat(
                        DEFAULT_SYSTEM_PROMPT_ID,
                        msg_ref,
                        open_thinking,
                        max_new_tokens.clamp(32, 600),
                        temp,
                        0.88,
                        1.12,
                        run_seed,
                    );
                    let low_c = g.content.to_lowercase();
                    let hits = words_ref.iter().filter(|w| low_c.contains(w.as_str())).count();
                    let mut sc = if words_ref.is_empty() {
                        30.0
                    } else {
                        50.0 * (hits as f64) / (words_ref.len() as f64)
                    };
                    for st in ["1.", "2.", "3.", "4.", "5."] {
                        if g.thinking.contains(st) {
                            sc += 4.0;
                        }
                    }
                    if g.content.trim().ends_with('.') {
                        sc += 15.0;
                    }
                    let _ = ent_ref;
                    (g, sc)
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let total_toks: usize = candidates.iter().map(|(g, _)| g.generated_tokens).sum();
        let mut winner = candidates
            .into_iter()
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap()
            .0;
        winner.generated_tokens = total_toks;
        winner.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok((winner, redirect_note))
    }

    pub fn retrain(&self) -> Result<TrainMetrics, String> {
        let (new_model, metrics) = LocalMlModel::train_and_save(
            &self.config.corpus_path,
            &self.config.skill_knowledge_path,
            &self.config.custom_samples_path,
            &self.config.model_artifact_path,
        )?;
        let mut guard = self
            .model
            .write()
            .map_err(|_| "Gagal memperoleh write-lock model ML".to_string())?;
        *guard = new_model;
        Ok(metrics)
    }

    pub fn add_sample_and_retrain(
        &self,
        sample: TrainingSample,
    ) -> Result<(usize, TrainMetrics), String> {
        let count = {
            let store = self
                .storage
                .lock()
                .map_err(|_| "Gagal mengunci penyimpanan lokal".to_string())?;
            store.add_custom_sample(sample)?
        };
        let metrics = self.retrain()?;
        Ok((count, metrics))
    }

    pub fn history(&self, limit: usize) -> Vec<HistoryItem> {
        self.storage
            .lock()
            .map(|s| s.list_history(limit))
            .unwrap_or_default()
    }

    pub fn clear_history(&self) -> Result<(), String> {
        let store = self
            .storage
            .lock()
            .map_err(|_| "Gagal mengunci penyimpanan lokal".to_string())?;
        store.clear_history()
    }

    pub fn profiles_json(&self) -> JsonValue {
        let trained_skills = self
            .model
            .read()
            .map(|m| m.trained_skills_count())
            .unwrap_or(0);
        profiles_to_json(
            &self.config.gemini_reference_path,
            &self.config.global_gemini_reference_path,
            trained_skills,
        )
    }

    pub fn health_json(&self, probe_slm: bool) -> JsonValue {
        let (model_ver, vocab_size, domains, archetypes, memory_entries, mlp_hidden, trained_skills) =
            self.model
                .read()
                .map(|m| {
                    (
                        m.version.clone(),
                        m.vocab_total(),
                        m.domain_ensemble.classes.len(),
                        m.archetype_ensemble.classes.len(),
                        m.memory.len(),
                        m.domain_ensemble.mlp.hidden,
                        m.trained_skills_count(),
                    )
                })
                .unwrap_or_else(|_| ("unknown".to_string(), 0, 0, 0, 0, 0, 0));

        let custom_samples = self
            .storage
            .lock()
            .map(|s| s.custom_samples_count())
            .unwrap_or(0);

        let rss_kb = read_linux_rss_kb();
        let qwen_json = self
            .qwen
            .read()
            .ok()
            .and_then(|g| {
                g.as_ref().map(|qw| {
                    JsonValue::obj(vec![
                        ("loaded", JsonValue::Bool(true)),
                        ("model_name", JsonValue::str_val(&qw.config.model_name)),
                        (
                            "artifact_path",
                            JsonValue::str_val(self.config.qwen_gguf_path.display().to_string()),
                        ),
                        ("layers", JsonValue::Number(qw.config.num_layers as f64)),
                        (
                            "hidden_size",
                            JsonValue::Number(qw.config.hidden_size as f64),
                        ),
                        ("vocab_size", JsonValue::Number(qw.config.vocab_size as f64)),
                    ])
                })
            })
            .unwrap_or_else(|| {
                JsonValue::obj(vec![
                    ("loaded", JsonValue::Bool(false)),
                    (
                        "artifact_path",
                        JsonValue::str_val(self.config.qwen_gguf_path.display().to_string()),
                    ),
                ])
            });
        let minimind_json = self
            .minimind
            .read()
            .ok()
            .and_then(|g| {
                g.as_ref().map(|mm| {
                    JsonValue::obj(vec![
                        ("loaded", JsonValue::Bool(true)),
                        (
                            "artifact_path",
                            JsonValue::str_val(self.config.minimind_model_path.display().to_string()),
                        ),
                        ("vocab_size", JsonValue::Number(mm.config.vocab_size as f64)),
                        ("hidden_size", JsonValue::Number(mm.config.hidden_size as f64)),
                        (
                            "layers",
                            JsonValue::Number(mm.config.num_hidden_layers as f64),
                        ),
                        (
                            "parameters",
                            JsonValue::Number(mm.params.num_parameters() as f64),
                        ),
                    ])
                })
            })
            .unwrap_or_else(|| {
                JsonValue::obj(vec![
                    ("loaded", JsonValue::Bool(false)),
                    (
                        "artifact_path",
                        JsonValue::str_val(self.config.minimind_model_path.display().to_string()),
                    ),
                ])
            });

        let slm_json = if probe_slm {
            probe_local_slm(&self.config.ollama_addr, &self.config.llama_cpp_addr).to_json()
        } else {
            JsonValue::obj(vec![
                ("available", JsonValue::Bool(false)),
                ("backend", JsonValue::str_val("lazy_not_probed")),
            ])
        };

        JsonValue::obj(vec![
            ("status", JsonValue::str_val("ok")),
            (
                "engine",
                JsonValue::str_val(
                    "PromptForge Local AI v3.0 (Pure-Rust AVX2 Qwen3-0.6B GGUF Reasoning + Zero-Template Prompt Architect)",
                ),
            ),
            ("version", JsonValue::str_val("3.0.0")),
            (
                "thinking_engine",
                JsonValue::str_val("6-stage-planner-executor-v2.6"),
            ),
            ("safe_workspace_scanner", JsonValue::Bool(true)),
            ("api_key_required", JsonValue::Bool(false)),
            ("offline_ready", JsonValue::Bool(true)),
            ("block_rules_enabled", JsonValue::Bool(false)),
            ("zero_word_blocking", JsonValue::Bool(true)),
            ("scope_redirect_enabled", JsonValue::Bool(true)),
            ("model_version", JsonValue::str_val(model_ver)),
            ("vocab_size", JsonValue::Number(vocab_size as f64)),
            ("mlp_hidden_units", JsonValue::Number(mlp_hidden as f64)),
            ("memory_entries", JsonValue::Number(memory_entries as f64)),
            (
                "trained_skills_count",
                JsonValue::Number(trained_skills as f64),
            ),
            ("domains_count", JsonValue::Number(domains as f64)),
            ("archetypes_count", JsonValue::Number(archetypes as f64)),
            ("custom_samples_count", JsonValue::Number(custom_samples as f64)),
            (
                "memory_rss_mb",
                JsonValue::Number(((rss_kb as f64) / 1024.0 * 100.0).round() / 100.0),
            ),
            ("qwen_gguf", qwen_json),
            ("minimind_rust", minimind_json),
            ("local_slm", slm_json),
        ])
    }
}

fn weave_minimind_synthesis(compiled: &str, mm_text: &str, fmt: PromptFormat) -> String {
    match fmt {
        PromptFormat::Json => {
            if let Ok(JsonValue::Object(mut fields)) = crate::json::parse_json(compiled) {
                fields.push(("minimind_id_synthesis".to_string(), JsonValue::str_val(mm_text)));
                return JsonValue::Object(fields).to_json_pretty();
            }
            compiled.to_string()
        }
        PromptFormat::Xml => {
            let block = format!(
                "  <minimind_id_synthesis>\n{}\n  </minimind_id_synthesis>\n",
                mm_text
                    .lines()
                    .map(|l| format!("    {}", l))
                    .collect::<Vec<_>>()
                    .join("\n")
            );
            if let Some(pos) = compiled.rfind("</prompt_specification>") {
                let mut out = String::with_capacity(compiled.len() + block.len() + 8);
                out.push_str(&compiled[..pos]);
                out.push_str(&block);
                out.push_str(&compiled[pos..]);
                out
            } else {
                format!("{}\n\n{}", compiled, block.trim_end())
            }
        }
        _ => format!(
            "{}\n\n## Rumusan Generatif MiniMind-ID (Rust Lokal)\n{}",
            compiled.trim_end(),
            mm_text
        ),
    }
}

pub fn read_linux_rss_kb() -> u64 {
    let Ok(status) = std::fs::read_to_string("/proc/self/status") else {
        return 0;
    };
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            if let Some(num) = rest.split_whitespace().next() {
                if let Ok(kb) = num.parse::<u64>() {
                    return kb;
                }
            }
        }
    }
    0
}
