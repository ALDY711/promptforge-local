//! Antarmuka baris perintah (CLI + mode interaktif REPL + benchmark + laporan pelatihan v2.0).

use std::io::{self, Read, Write};
use std::sync::Arc;
use std::time::Instant;

use crate::config::AppConfig;
use crate::json::JsonValue;
use crate::knowledge::{all_archetype_ids, all_domain_ids};
use crate::minimind::MiniMindConfig;
use crate::pipeline::{read_linux_rss_kb, PromptForgeEngine};
use crate::server::run_http_server;
use crate::types::{
    ClarityMode, OptimizeRequest, OutputLanguage, PromptDepth, PromptFormat, TargetModelStyle,
    ThinkingLevel, TrainingSample,
};

pub fn run_cli(args: &[String]) -> Result<(), String> {
    let config = AppConfig::load();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_help();
        return Ok(());
    }

    let cmd = args[0].as_str();
    let rest = &args[1..];

    match cmd {
        "serve" | "web" => {
            let mut host = config.host.clone();
            let mut port = config.port;
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--host" if i + 1 < rest.len() => {
                        host = rest[i + 1].clone();
                        i += 2;
                    }
                    "--port" | "-p" if i + 1 < rest.len() => {
                        port = rest[i + 1]
                            .parse::<u16>()
                            .map_err(|_| "Nilai --port tidak valid".to_string())?;
                        i += 2;
                    }
                    _ => i += 1,
                }
            }
            let engine = Arc::new(PromptForgeEngine::init(config)?);
            run_http_server(engine, &host, port)
        }
        "optimize" | "opt" | "analyze" => {
            let save_history = cmd != "analyze";
            let (req, json_out, raw_only, show_thinking) = parse_optimize_args(rest, save_history)?;
            let engine = PromptForgeEngine::init(config)?;
            let resp = engine.optimize(&req)?;
            if json_out {
                println!("{}", resp.to_json().to_json_pretty());
            } else if raw_only {
                println!("{}", resp.optimized_prompt);
            } else {
                print_pretty_response(&resp, show_thinking);
            }
            Ok(())
        }
        "repl" | "interactive" => {
            let engine = PromptForgeEngine::init(config)?;
            run_interactive_repl(&engine)
        }
        "train" => {
            let engine = PromptForgeEngine::init(config)?;
            let m = engine.retrain()?;
            println!("=== PromptForge Local AI v2.8 (4-Model + MiniMind-ID + Dynamic Synthesizer + 128 Skills) — Pelatihan Selesai ===");
            println!("Total sampel       : {} unik", m.samples_total);
            println!("Skill .gemini/MD   : {} skill card terindeks biner", m.trained_skills_count);
            println!("Domain / Arketipe  : {} / {}", m.domains_count, m.archetypes_count);
            println!("Kosakata TF-IDF    : {} fitur", m.vocab_size);
            println!("Neural MLP         : {} hidden neurons | {} total epochs (MLP+LR)", m.mlp_hidden_units, m.epochs_trained);
            println!(
                "Akurasi 5-Fold CV  : Domain {:.1}% | Arketipe {:.1}%",
                m.domain_cv_accuracy * 100.0,
                m.archetype_cv_accuracy * 100.0
            );
            println!("Artefak model      : {} ({:.1} KB)", m.artifact_path, m.artifact_size_kb);
            println!("Waktu latih total  : {:.2} ms (5-fold CV paralel + full train)", m.train_time_ms);
            if !m.per_domain_cv.is_empty() {
                println!("\n--- Akurasi 5-Fold CV Per Domain ---");
                for stat in &m.per_domain_cv {
                    println!(
                        "  {:<26} : {:5.1}% ({} sampel)",
                        stat.domain,
                        stat.accuracy * 100.0,
                        stat.support
                    );
                }
            }
            Ok(())
        }
        "train-minimind" => {
            let mut mm_cfg = MiniMindConfig::default();
            let mut pre_epochs = 3usize;
            let mut sft_epochs = 6usize;
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--pretrain-epochs" if i + 1 < rest.len() => {
                        pre_epochs = rest[i + 1].parse().unwrap_or(pre_epochs);
                        i += 2;
                    }
                    "--sft-epochs" if i + 1 < rest.len() => {
                        sft_epochs = rest[i + 1].parse().unwrap_or(sft_epochs);
                        i += 2;
                    }
                    "--dim" if i + 1 < rest.len() => {
                        mm_cfg.hidden_size = rest[i + 1].parse().unwrap_or(mm_cfg.hidden_size);
                        mm_cfg.head_dim = mm_cfg.hidden_size / mm_cfg.num_attention_heads.max(1);
                        mm_cfg.intermediate_size = ((mm_cfg.hidden_size * 11) / 4).max(64);
                        i += 2;
                    }
                    "--layers" if i + 1 < rest.len() => {
                        mm_cfg.num_hidden_layers =
                            rest[i + 1].parse().unwrap_or(mm_cfg.num_hidden_layers);
                        i += 2;
                    }
                    "--vocab" if i + 1 < rest.len() => {
                        mm_cfg.vocab_size = rest[i + 1].parse().unwrap_or(mm_cfg.vocab_size);
                        i += 2;
                    }
                    "--seq-len" if i + 1 < rest.len() => {
                        mm_cfg.max_seq_len = rest[i + 1].parse().unwrap_or(mm_cfg.max_seq_len);
                        i += 2;
                    }
                    _ => i += 1,
                }
            }
            let engine = PromptForgeEngine::init(config)?;
            let rep = engine.train_minimind(pre_epochs, sft_epochs, mm_cfg)?;
            println!("\n=== MiniMind-ID (100% Pure Rust Transformer) — Pelatihan Selesai ===");
            println!(
                "Kosakata BPE ID    : {} token ({} merge subkata Bahasa Indonesia)",
                rep.vocab_size, rep.merges_learned
            );
            println!(
                "Total Parameter    : {} ({:.2}M parameter, RMSNorm + RoPE + GQA + SwiGLU)",
                rep.param_count,
                (rep.param_count as f64) / 1e6
            );
            println!(
                "Korpus Latih       : {} sekuens Pretrain | {} dialog SFT Bahasa Indonesia",
                rep.pretrain_samples, rep.sft_samples
            );
            println!(
                "Loss Pretrain      : {:.4} -> {:.4}",
                rep.pretrain_initial_loss, rep.pretrain_final_loss
            );
            println!(
                "Loss Full SFT      : {:.4} -> {:.4}",
                rep.sft_initial_loss, rep.sft_final_loss
            );
            println!(
                "Artefak Biner f16  : {} ({:.1} KB)",
                engine.config.minimind_model_path.display(),
                rep.artifact_size_kb
            );
            println!("Total Waktu Latih  : {:.2} detik", rep.elapsed_sec);
            Ok(())
        }
        "ask-qwen" | "qwen" => {
            let mut enable_thinking = true;
            let mut max_think = 160usize;
            let mut max_ans = 380usize;
            let mut temp = 0.55f32;
            let mut seed = 42u64;
            let mut json_out = false;
            let mut parts = Vec::new();
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--no-think" => {
                        enable_thinking = false;
                        i += 1;
                    }
                    "--think-tokens" if i + 1 < rest.len() => {
                        max_think = rest[i + 1].parse().unwrap_or(max_think);
                        i += 2;
                    }
                    "--max-tokens" if i + 1 < rest.len() => {
                        max_ans = rest[i + 1].parse().unwrap_or(max_ans);
                        i += 2;
                    }
                    "--temp" if i + 1 < rest.len() => {
                        temp = rest[i + 1].parse().unwrap_or(temp);
                        i += 2;
                    }
                    "--seed" if i + 1 < rest.len() => {
                        seed = rest[i + 1].parse().unwrap_or(seed);
                        i += 2;
                    }
                    "--json" => {
                        json_out = true;
                        i += 1;
                    }
                    other => {
                        parts.push(other.to_string());
                        i += 1;
                    }
                }
            }
            let prompt = parts.join(" ");
            let engine = PromptForgeEngine::init(config)?;
            let (gen, redirect_note) =
                engine.ask_qwen(&prompt, enable_thinking, max_think, max_ans, temp, seed)?;
            let gen_toks = gen.thinking_tokens + gen.content_tokens;
            let tok_per_sec = (gen_toks as f64) / (gen.decode_ms / 1000.0).max(1e-6);
            if json_out {
                let j = JsonValue::obj(vec![
                    ("thinking", JsonValue::str_val(gen.thinking)),
                    ("content", JsonValue::str_val(gen.content)),
                    ("prompt_tokens", JsonValue::Number(gen.prompt_tokens as f64)),
                    (
                        "thinking_tokens",
                        JsonValue::Number(gen.thinking_tokens as f64),
                    ),
                    (
                        "content_tokens",
                        JsonValue::Number(gen.content_tokens as f64),
                    ),
                    ("prefill_ms", JsonValue::Number(gen.prefill_ms)),
                    ("decode_ms", JsonValue::Number(gen.decode_ms)),
                    ("total_ms", JsonValue::Number(gen.total_ms)),
                    ("tokens_per_sec", JsonValue::Number(tok_per_sec)),
                    (
                        "scope_redirect",
                        match redirect_note {
                            Some(n) => JsonValue::str_val(n),
                            None => JsonValue::Null,
                        },
                    ),
                ]);
                println!("{}", j.to_json_pretty());
            } else {
                println!("────────────────────────────────────────────────────────────");
                println!(
                    "Qwen3-0.6B GGUF (Pure Rust AVX2) | prefill {} tok ({:.0} ms) | think {} tok + jawab {} tok ({:.1} tok/s) | total {:.2} dtk",
                    gen.prompt_tokens,
                    gen.prefill_ms,
                    gen.thinking_tokens,
                    gen.content_tokens,
                    tok_per_sec,
                    gen.total_ms / 1000.0
                );
                if let Some(note) = redirect_note {
                    println!("Pengalihan: {}", note);
                }
                if !gen.thinking.is_empty() {
                    println!("── <think> Penalaran Asli Qwen3 ────────────────────────────");
                    println!("{}", gen.thinking);
                }
                println!("────────────────────────────────────────────────────────────\n");
                println!("{}", gen.content);
                println!("\n────────────────────────────────────────────────────────────");
            }
            Ok(())
        }
        "ask-minimind" | "minimind" => {
            let mut mode = "raw".to_string();
            let mut open_thinking = true;
            let mut max_tokens = 380usize;
            let mut temp = 0.22f32;
            let mut best_of_n = 4usize;
            let mut seed = 42u64;
            let mut json_out = false;
            let mut parts = Vec::new();
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--mode" if i + 1 < rest.len() => {
                        mode = rest[i + 1].clone();
                        i += 2;
                    }
                    "--structured" | "-s" => {
                        mode = "structured".to_string();
                        i += 1;
                    }
                    "--story" | "--hikayat" => {
                        mode = "story".to_string();
                        i += 1;
                    }
                    "--no-think" => {
                        open_thinking = false;
                        i += 1;
                    }
                    "--fast" => {
                        best_of_n = 1;
                        i += 1;
                    }
                    "--deep" => {
                        best_of_n = 6;
                        i += 1;
                    }
                    "--best-of" if i + 1 < rest.len() => {
                        best_of_n = rest[i + 1].parse().unwrap_or(best_of_n);
                        i += 2;
                    }
                    "--max-tokens" if i + 1 < rest.len() => {
                        max_tokens = rest[i + 1].parse().unwrap_or(max_tokens);
                        i += 2;
                    }
                    "--temp" if i + 1 < rest.len() => {
                        temp = rest[i + 1].parse().unwrap_or(temp);
                        best_of_n = 1;
                        i += 2;
                    }
                    "--seed" if i + 1 < rest.len() => {
                        seed = rest[i + 1].parse().unwrap_or(seed);
                        i += 2;
                    }
                    "--json" => {
                        json_out = true;
                        i += 1;
                    }
                    other => {
                        parts.push(other.to_string());
                        i += 1;
                    }
                }
            }
            let prompt = parts.join(" ");
            let engine = PromptForgeEngine::init(config)?;
            let (gen, redirect_note) = if best_of_n > 1 {
                engine.ask_minimind_best_of_n(&prompt, &mode, open_thinking, max_tokens, best_of_n, seed)?
            } else {
                engine.ask_minimind(&prompt, &mode, open_thinking, max_tokens, temp, seed)?
            };
            let tok_per_sec = (gen.generated_tokens as f64) / (gen.elapsed_ms / 1000.0).max(1e-6);
            if json_out {
                let j = JsonValue::obj(vec![
                    ("thinking", JsonValue::str_val(gen.thinking)),
                    ("content", JsonValue::str_val(gen.content)),
                    (
                        "generated_tokens",
                        JsonValue::Number(gen.generated_tokens as f64),
                    ),
                    ("elapsed_ms", JsonValue::Number(gen.elapsed_ms)),
                    ("tokens_per_sec", JsonValue::Number(tok_per_sec)),
                    (
                        "scope_redirect",
                        match redirect_note {
                            Some(n) => JsonValue::str_val(n),
                            None => JsonValue::Null,
                        },
                    ),
                ]);
                println!("{}", j.to_json_pretty());
            } else {
                println!("────────────────────────────────────────────────────────────");
                println!(
                    "MiniMind-ID (Pure Rust Transformer) | {} token | {:.1} ms ({:.1} tok/s)",
                    gen.generated_tokens, gen.elapsed_ms, tok_per_sec
                );
                if let Some(note) = redirect_note {
                    println!("Pengalihan: {}", note);
                }
                if !gen.thinking.is_empty() {
                    println!("── <think> Penalaran Bahasa Indonesia ──────────────────────");
                    println!("{}", gen.thinking);
                }
                println!("────────────────────────────────────────────────────────────\n");
                println!("{}", gen.content);
                println!("\n────────────────────────────────────────────────────────────");
            }
            Ok(())
        }
        "add-sample" => {
            let mut domain = String::new();
            let mut archetype = String::new();
            let mut text_parts = Vec::new();
            let mut i = 0;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--domain" | "-d" if i + 1 < rest.len() => {
                        domain = rest[i + 1].clone();
                        i += 2;
                    }
                    "--archetype" | "-a" if i + 1 < rest.len() => {
                        archetype = rest[i + 1].clone();
                        i += 2;
                    }
                    other => {
                        text_parts.push(other.to_string());
                        i += 1;
                    }
                }
            }
            let text = text_parts.join(" ");
            if text.trim().len() < 4 || domain.is_empty() || archetype.is_empty() {
                return Err(format!(
                    "Pemakaian: promptforge add-sample --domain <domain> --archetype <archetype> \"teks\"\nDomain: {}\nArketipe: {}",
                    all_domain_ids().join(", "),
                    all_archetype_ids().join(", ")
                ));
            }
            let engine = PromptForgeEngine::init(config)?;
            let (count, metrics) = engine.add_sample_and_retrain(TrainingSample {
                text,
                domain,
                archetype,
            })?;
            println!(
                "Sampel kustom #{} ditambahkan & model v2.0 dilatih ulang ({} sampel total, CV domain {:.1}%, CV arketipe {:.1}%).",
                count,
                metrics.samples_total,
                metrics.domain_cv_accuracy * 100.0,
                metrics.archetype_cv_accuracy * 100.0
            );
            Ok(())
        }
        "history" => {
            let limit = rest
                .windows(2)
                .find(|w| w[0] == "--limit" || w[0] == "-n")
                .and_then(|w| w[1].parse::<usize>().ok())
                .unwrap_or(10);
            let engine = PromptForgeEngine::init(config)?;
            let items = engine.history(limit);
            if items.is_empty() {
                println!("Belum ada riwayat optimasi tersimpan.");
                return Ok(());
            }
            for item in items {
                println!(
                    "#{} [{}] ({} | {} | skor {:.1} -> {:.1}) {}",
                    item.id,
                    item.created_at,
                    item.domain,
                    item.output_format,
                    item.score_before,
                    item.score_after,
                    truncate_chars(&item.raw_prompt, 80)
                );
            }
            Ok(())
        }
        "profiles" => {
            let engine = PromptForgeEngine::init(config)?;
            println!("{}", engine.profiles_json().to_json_pretty());
            Ok(())
        }
        "scan" => {
            let dir = rest.first().map(|s| s.as_str()).unwrap_or(".");
            let json_out = rest.iter().any(|a| a == "--json");
            let engine = PromptForgeEngine::init(config)?;
            let rep = engine.scan_workspace(dir)?;
            if json_out {
                println!("{}", rep.to_json().to_json_pretty());
            } else {
                println!("=== Safe Workspace Pre-Scanner v2.4 ===");
                println!("Root             : {}", rep.root_dir);
                println!("Ringkasan        : {}", rep.summary);
                if !rep.detected_stacks.is_empty() {
                    println!("Stack Terdeteksi : {}", rep.detected_stacks.join(", "));
                }
                if !rep.quarantine_categories.is_empty() {
                    println!("Kategori Saring  : {}", rep.quarantine_categories.join(", "));
                }
                println!("\n--- Berkas Bersih Terverifikasi (maks 30 ditampilkan) ---");
                for f in rep.safe_files.iter().take(30) {
                    println!("  [{:<11} | {:<13}] {:<36} ({} B)", f.language, f.role, f.rel_path, f.size_bytes);
                }
            }
            Ok(())
        }
        "health" | "doctor" => {
            let probe = rest.iter().any(|a| a == "--probe-slm");
            let engine = PromptForgeEngine::init(config)?;
            println!("{}", engine.health_json(probe).to_json_pretty());
            Ok(())
        }
        "bench" => {
            let runs = rest
                .windows(2)
                .find(|w| w[0] == "--runs" || w[0] == "-n")
                .and_then(|w| w[1].parse::<usize>().ok())
                .unwrap_or(100)
                .max(1);
            let engine = PromptForgeEngine::init(config)?;
            let sample_prompts = [
                "buatin api rust ringan tanpa api key buat optimasi prompt panjang yg jelas",
                "buatkan resep nasi goreng kambing autentik untuk 5 porsi beserta takaran bumbu",
                "bantu saya menyusun strategi pemasaran tiktok untuk toko kopi rumahan modal 2 juta",
                "rancang rangkaian arduino esp32 sensor suhu dht22 dengan lcd i2c dan alarm buzzer",
                "teknik budidaya anggrek bulan hidroponik di dataran rendah untuk pemula",
            ];

            let start = Instant::now();
            let mut total_words = 0usize;
            for i in 0..runs {
                let req = OptimizeRequest {
                    raw_prompt: sample_prompts[i % sample_prompts.len()].to_string(),
                    save_history: false,
                    ..OptimizeRequest::default()
                };
                let resp = engine.optimize(&req)?;
                total_words += resp.quality.after.word_count;
            }
            let total_ms = start.elapsed().as_secs_f64() * 1000.0;
            let avg_ms = total_ms / (runs as f64);
            let rss_mb = (read_linux_rss_kb() as f64) / 1024.0;
            println!("=== PromptForge v2.3 Pure Rust 4-Model + 6-Stage Thinking + 125-Skill AI Benchmark ===");
            println!("Iterasi           : {} prompt (lintas IT, kuliner, bisnis, IoT & OOD)", runs);
            println!("Total waktu       : {:.2} ms", total_ms);
            println!("Rata-rata latensi : {:.3} ms / prompt", avg_ms);
            println!("Throughput        : {:.0} prompt / detik", 1000.0 / avg_ms.max(0.001));
            println!("Rata-rata panjang : {} kata / prompt", total_words / runs);
            println!("Memori fisik RSS  : {:.2} MB", rss_mb);
            Ok(())
        }
        _ => {
            let (req, json_out, raw_only, show_thinking) = parse_optimize_args(args, true)?;
            let engine = PromptForgeEngine::init(config)?;
            let resp = engine.optimize(&req)?;
            if json_out {
                println!("{}", resp.to_json().to_json_pretty());
            } else if raw_only {
                println!("{}", resp.optimized_prompt);
            } else {
                print_pretty_response(&resp, show_thinking);
            }
            Ok(())
        }
    }
}

fn parse_optimize_args(
    args: &[String],
    default_save: bool,
) -> Result<(OptimizeRequest, bool, bool, bool), String> {
    let mut req = OptimizeRequest {
        save_history: default_save,
        deep_thinking: true,
        depth: PromptDepth::Mega,
        ..OptimizeRequest::default()
    };
    let mut explicit_fast = false;
    let mut json_out = false;
    let mut raw_only = false;
    let mut show_thinking = false;
    let mut prompt_parts = Vec::new();
    let mut read_stdin = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--format" | "-f" if i + 1 < args.len() => {
                req.output_format = PromptFormat::from_str_opt(&args[i + 1]);
                i += 2;
            }
            "--depth" | "-d" if i + 1 < args.len() => {
                req.depth = PromptDepth::from_str_opt(&args[i + 1]);
                i += 2;
            }
            "--min-lines" | "--lines" if i + 1 < args.len() => {
                req.min_lines = args[i + 1].parse::<usize>().unwrap_or(1080).min(5000);
                i += 2;
            }
            "--lang" | "-l" if i + 1 < args.len() => {
                req.output_language = OutputLanguage::from_str_opt(&args[i + 1]);
                i += 2;
            }
            "--model" | "-m" if i + 1 < args.len() => {
                req.target_model = TargetModelStyle::from_str_opt(&args[i + 1]);
                i += 2;
            }
            "--profile" | "-p" if i + 1 < args.len() => {
                req.profile_id = args[i + 1].clone();
                i += 2;
            }
            "--context" | "-c" if i + 1 < args.len() => {
                req.extra_context = args[i + 1].clone();
                i += 2;
            }
            "--scan-dir" | "--workspace" | "-w" if i + 1 < args.len() => {
                req.workspace_dir = Some(args[i + 1].clone());
                i += 2;
            }
            "--effort" | "--thinking" | "-e" if i + 1 < args.len() => {
                req.thinking_level = ThinkingLevel::from_str_opt(&args[i + 1]);
                if matches!(req.thinking_level, ThinkingLevel::Minimal | ThinkingLevel::Low)
                    && !explicit_fast
                {
                    req.deep_thinking = false;
                }
                i += 2;
            }
            "--deep-think" | "-T" => {
                req.deep_thinking = true;
                i += 1;
            }
            "--fast-think" | "--fast" => {
                req.deep_thinking = false;
                explicit_fast = true;
                i += 1;
            }
            "--show-thinking" => {
                show_thinking = true;
                i += 1;
            }
            "--clarity" if i + 1 < args.len() => {
                req.clarity_mode = ClarityMode::from_str_opt(&args[i + 1]);
                i += 2;
            }
            "--soothing" => {
                req.clarity_mode = ClarityMode::DefensiveSoothing;
                i += 1;
            }
            "--exact" => {
                req.clarity_mode = ClarityMode::PreserveExact;
                i += 1;
            }
            "--seed" if i + 1 < args.len() => {
                req.variation_seed = args[i + 1].parse::<u64>().unwrap_or(1);
                i += 2;
            }
            "--vary" => {
                req.variation_seed = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| (d.as_nanos() as u64) | 1)
                    .unwrap_or(7);
                i += 1;
            }
            "--slm" => {
                req.use_local_slm = true;
                i += 1;
            }
            "--no-save" => {
                req.save_history = false;
                i += 1;
            }
            "--json" => {
                json_out = true;
                i += 1;
            }
            "--raw" => {
                raw_only = true;
                i += 1;
            }
            "-" => {
                read_stdin = true;
                i += 1;
            }
            other => {
                prompt_parts.push(other.to_string());
                i += 1;
            }
        }
    }

    if read_stdin {
        let mut buf = String::new();
        io::stdin()
            .read_to_string(&mut buf)
            .map_err(|e| format!("Gagal membaca stdin: {}", e))?;
        req.raw_prompt = buf.trim().to_string();
    } else {
        req.raw_prompt = prompt_parts.join(" ").trim().to_string();
    }

    if req.raw_prompt.len() < 2 {
        return Err("Masukkan teks prompt mentah (atau gunakan '-' untuk membaca dari stdin).".to_string());
    }

    Ok((req, json_out, raw_only, show_thinking))
}

fn run_interactive_repl(engine: &PromptForgeEngine) -> Result<(), String> {
    println!("=== PromptForge Local AI v2.5 (Pure Rust 4-Model REPL — Nol API Key, Tanpa Block Rules) ===");
    println!("Perintah: :format xml|hikayat|markdown|costar|system_user|json, :depth standard|detailed|comprehensive, :clarity auto|exact, :profile <id>, :quit");

    let mut fmt = PromptFormat::Xml;
    let mut depth = PromptDepth::Comprehensive;
    let mut profile = "universal_engineer".to_string();
    let mut clarity = ClarityMode::Auto;

    let stdin = io::stdin();
    loop {
        print!("\npromptforge[{}/{}/{}]> ", fmt.as_str(), depth.as_str(), clarity.as_str());
        let _ = io::stdout().flush();
        let mut line = String::new();
        if stdin.read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if matches!(trimmed, ":quit" | ":exit" | "exit" | "quit") {
            break;
        }
        if let Some(rest) = trimmed.strip_prefix(":format ") {
            fmt = PromptFormat::from_str_opt(rest);
            println!("Format diatur ke: {}", fmt.as_str());
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix(":depth ") {
            depth = PromptDepth::from_str_opt(rest);
            println!("Kedalaman diatur ke: {}", depth.as_str());
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix(":clarity ") {
            clarity = ClarityMode::from_str_opt(rest);
            println!("Mode kejelasan diatur ke: {}", clarity.as_str());
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix(":profile ") {
            profile = rest.trim().to_string();
            println!("Profil diatur ke: {}", profile);
            continue;
        }

        let req = OptimizeRequest {
            raw_prompt: trimmed.to_string(),
            output_format: fmt,
            depth,
            profile_id: profile.clone(),
            clarity_mode: clarity,
            ..OptimizeRequest::default()
        };
        match engine.optimize(&req) {
            Ok(resp) => print_pretty_response(&resp, true),
            Err(e) => eprintln!("Error: {}", e),
        }
    }
    Ok(())
}

fn print_pretty_response(resp: &crate::types::OptimizeResponse, show_thinking: bool) {
    println!("────────────────────────────────────────────────────────────");
    println!(
        "Domain    : {} ({:.1}%{}) | Arketipe: {} ({:.1}%)",
        resp.classification.domain_label,
        resp.classification.domain_confidence * 100.0,
        if resp.classification.is_ood { " • OOD ADAPTIF" } else { "" },
        resp.classification.archetype_label,
        resp.classification.archetype_confidence * 100.0
    );
    println!(
        "Thinking  : {} (kompleksitas {:.1}/10 | {} | kompaksi {})",
        resp.thinking_trace.resolved_level.as_str().to_uppercase(),
        resp.thinking_trace.complexity_score,
        resp.thinking_trace.provider_spec.api_level_label,
        resp.thinking_trace.compaction_strategy
    );
    let votes: Vec<String> = resp
        .classification
        .ensemble_votes
        .iter()
        .map(|v| format!("{}={}({:.0}%)", v.model_name, v.top_domain, v.confidence * 100.0))
        .collect();
    if !votes.is_empty() {
        println!("Ensemble  : {}", votes.join(" | "));
    }
    println!(
        "Kualitas  : {:.1} -> {:.1} (+{:.1}) | {} baris | {} kata (~{} token) | {:.2} ms | sim {:.3}",
        resp.quality.before.overall,
        resp.quality.after.overall,
        resp.quality.improvement_delta,
        resp.quality.after.line_count,
        resp.quality.after.word_count,
        resp.quality.after.estimated_tokens,
        resp.latency_ms,
        resp.classification.similarity_score
    );
    if resp.scope_redirect.is_some() {
        println!(
            "Kejelasan : [REDIRECTED] Permintaan di luar cakupan dialihkan secara terbuka ke arsitektur & pertahanan sisi penyedia layanan."
        );
    } else {
        println!(
            "Kejelasan : [{}] {}",
            resp.compliance.status.as_str().to_uppercase(),
            resp.compliance.summary
        );
    }
    println!("Judul Sesi: {}", resp.compliance.clean_session_title);
    if let Some(note) = &resp.scope_redirect {
        println!("Pengalihan: {}", note);
    }
    if !resp.classification.matched_skills.is_empty() {
        let sks: Vec<String> = resp
            .classification
            .matched_skills
            .iter()
            .map(|s| format!("{} ({:.0}%)", truncate_chars(&s.title, 48), s.score * 100.0))
            .collect();
        println!("Skill AI  : {}", sks.join(" | "));
    }
    if let Some(ref reason) = resp.classification.ood_reason {
        println!("OOD Note  : {}", reason);
    }
    if !resp.entities.languages_and_tech.is_empty() {
        println!("Bidang    : {}", resp.entities.languages_and_tech.join(", "));
    }
    if let Some(ref ws) = resp.workspace_scan {
        println!("Workspace : {}", ws.summary);
    }
    if let Some(ref dt) = resp.thinking_trace.deep_thinking {
        if resp.engine_mode == "rust_qwen3_gguf_avx2_reasoning" {
            println!(
                "Qwen3 AI  : {} | total {:.2} detik",
                dt.decomposed_clauses.first().map(|s| s.as_str()).unwrap_or("Qwen3 GGUF Reasoning"),
                dt.elapsed_ms / 1000.0
            );
            if !dt.minimind_thinking.is_empty() {
                println!("── <think> Penalaran Mendalam Qwen3 ────────────────────────");
                for line in dt.minimind_thinking.lines() {
                    println!("  {}", line);
                }
            }
        } else {
            println!(
                "DeepThink : {} putaran | {} kandidat struktur | {} rollout MiniMind-ID | kritik {:.1} -> {:.1} | {:.1} ms",
                dt.rounds_executed,
                dt.candidates_evaluated,
                dt.minimind_rollouts,
                dt.initial_critic_score,
                dt.winning_critic_score,
                dt.elapsed_ms
            );
            if !dt.minimind_thinking.is_empty() {
                println!("── <think> Penalaran 5-Tahap MiniMind-ID ──────────────────");
                for line in dt.minimind_thinking.lines() {
                    println!("  {}", line);
                }
            }
        }
    }
    if show_thinking {
        println!("── Jejak Thinking Lokal (6-Tahap Planner -> Executor) ─────");
        for st in &resp.thinking_trace.steps {
            println!("  [{}:{}] {} — {}", st.step, st.phase, st.title, st.detail);
        }
    }
    println!("────────────────────────────────────────────────────────────\n");
    println!("{}", resp.optimized_prompt);
    println!("\n────────────────────────────────────────────────────────────");
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for (idx, ch) in s.chars().enumerate() {
        if idx >= max_chars {
            out.push_str("...");
            break;
        }
        out.push(ch);
    }
    out
}

fn print_help() {
    println!(
        r#"PromptForge Local AI v3.0 — Pure-Rust AVX2 Qwen3-0.6B GGUF Reasoning + Mega Blueprint 1000+ Baris (Nol API Key, 100% Offline)

PEMAKAIAN:
  promptforge serve [--host 127.0.0.1] [--port 8765]
      Menjalankan Web UI offline & REST API lokal.

  promptforge optimize "<prompt mentah>" [OPSI]
      Mengompilasi prompt mentah menjadi spesifikasi panjang terstruktur (default CLI: Mega 1000+ baris + Qwen3).
      Gunakan '-' untuk membaca prompt dari stdin.

  promptforge analyze "<prompt mentah>" [OPSI]
      Menganalisis domain, 4-model ensemble, OOD, entitas, dan skor tanpa menyimpan ke riwayat.

  promptforge ask-qwen "<pertanyaan>" [--no-think] [--think-tokens N] [--max-tokens N] [--temp 0.55] [--seed N] [--json]
      Berinteraksi langsung dengan mesin inferensi Qwen3 GGUF (AVX2/FMA Rust murni).

  promptforge train-minimind [--pretrain-epochs 3] [--sft-epochs 6] [--dim 128] [--layers 4]
      Melatih model Transformer kausal MiniMind-ID (BPE + Pretrain + Full SFT Bahasa Indonesia) 100% di Rust.

  promptforge ask-minimind "<kalimat bahasa indonesia>" [--structured | --story] [--max-tokens 320] [--temp 0.25]
      Menghasilkan penalaran <think> dan teks Bahasa Indonesia langsung dari model Transformer MiniMind-ID.

  promptforge repl | train | scan <dir> | add-sample | history | profiles | health (alias: doctor) [--probe-slm] | bench [--runs 100]

OPSI OPTIMASI:
  -f, --format    xml | hikayat (dongeng) | system_user | markdown | costar | json
  -d, --depth     standard | detailed | comprehensive | mega    (default CLI: mega 1000+ baris)
  --min-lines N   Target baris minimum eksplisit (120..5000; alias: --lines)
  -l, --lang      auto | id | en                                (default: auto)
  -m, --model     universal | gemini | claude | gpt | local_slm
  -e, --effort    auto | minimal | low | medium | high | xhigh | max  (alias: --thinking)
  -T, --deep-think Aktifkan penalaran Qwen3 GGUF multi-tahap (default aktif; pakai --fast-think untuk ~0.2 dtk)
  -w, --scan-dir <path>  Pra-telusur aman direktori proyek (saring nama & isi SEBELUM baca)
  --show-thinking Cetak jejak <think> Qwen3 & 6-tahap Thinking lokal (Planner -> Executor)
  -p, --profile   universal_engineer | hikayat_storyteller | rebase_technical | core_autonomous_deliberation | software_architect | defensive_auditor | academic_researcher
  -c, --context   "<konteks tambahan>"
  --clarity       auto | soothing | preserve_exact              (default: auto; --soothing / --exact)
  --vary | --seed <n>  Hasilkan variasi kerangka & sudut pandang baru (tidak seragam)
  --slm           Aktifkan penulisan ulang generatif via SLM lokal (Ollama / llama.cpp / LM Studio)
  --no-save       Jangan simpan ke data/history.json
  --raw           Cetak hanya teks prompt hasil
  --json          Cetak keluaran JSON lengkap"#
    );
}
