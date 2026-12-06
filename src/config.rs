//! Konfigurasi terpusat PromptForge Local AI (100% lokal, tanpa API key).

use std::env;
use std::fs;
#[cfg(test)]
use std::path::Path;
use std::path::PathBuf;

#[derive(Debug, Clone)]
pub struct AppConfig {
    #[cfg(test)]
    pub base_dir: PathBuf,
    pub web_dir: PathBuf,
    pub corpus_path: PathBuf,
    pub skill_knowledge_path: PathBuf,
    pub custom_samples_path: PathBuf,
    pub model_artifact_path: PathBuf,
    pub minimind_pretrain_path: PathBuf,
    pub minimind_sft_path: PathBuf,
    pub minimind_model_path: PathBuf,
    pub qwen_gguf_path: PathBuf,
    pub history_path: PathBuf,
    pub gemini_reference_path: PathBuf,
    pub global_gemini_reference_path: PathBuf,
    pub host: String,
    pub port: u16,
    pub ollama_addr: String,
    pub llama_cpp_addr: String,
    pub max_input_chars: usize,
}

impl AppConfig {
    pub fn load() -> Self {
        let base_dir = resolve_base_dir();
        let data_dir = base_dir.join("data");
        let models_dir = base_dir.join("models");
        let web_dir = base_dir.join("web");

        let _ = fs::create_dir_all(&data_dir);
        let _ = fs::create_dir_all(&models_dir);

        let host = env::var("PROMPTFORGE_HOST").unwrap_or_else(|_| "127.0.0.1".to_string());
        let port = env::var("PROMPTFORGE_PORT")
            .ok()
            .and_then(|v| v.parse::<u16>().ok())
            .unwrap_or(8765);
        let ollama_addr =
            env::var("PROMPTFORGE_OLLAMA_ADDR").unwrap_or_else(|_| "127.0.0.1:11434".to_string());
        let llama_cpp_addr =
            env::var("PROMPTFORGE_LLAMACPP_ADDR").unwrap_or_else(|_| "127.0.0.1:8080".to_string());
        let global_gemini_reference_path = env::var("HOME")
            .map(|h| PathBuf::from(h).join(".gemini").join("GEMINI.md"))
            .unwrap_or_else(|_| PathBuf::from(".gemini").join("GEMINI.md"));

        let qwen_gguf_path = env::var("PROMPTFORGE_GGUF_PATH")
            .map(PathBuf::from)
            .unwrap_or_else(|_| {
                let q8 = models_dir.join("Qwen3-0.6B-Q8_0.gguf");
                let q4 = models_dir.join("Qwen3-0.6B-Q4_0.gguf");
                if q8.exists() {
                    q8
                } else if q4.exists() {
                    q4
                } else {
                    q8
                }
            });

        Self {
            corpus_path: data_dir.join("training_corpus.json"),
            skill_knowledge_path: data_dir.join("skill_knowledge.json"),
            custom_samples_path: data_dir.join("custom_samples.json"),
            model_artifact_path: models_dir.join("prompt_model.pfbin"),
            minimind_pretrain_path: data_dir.join("minimind_pretrain_id.jsonl"),
            minimind_sft_path: data_dir.join("minimind_sft_id.jsonl"),
            minimind_model_path: models_dir.join("minimind_id.mmbin"),
            qwen_gguf_path,
            history_path: data_dir.join("history.json"),
            gemini_reference_path: base_dir.join("GEMINi.md"),
            global_gemini_reference_path,
            #[cfg(test)]
            base_dir,
            web_dir,
            host,
            port,
            ollama_addr,
            llama_cpp_addr,
            max_input_chars: 16_000,
        }
    }

    #[cfg(test)]
    pub fn from_base_dir<P: AsRef<Path>>(dir: P) -> Self {
        let base_dir = dir.as_ref().to_path_buf();
        let data_dir = base_dir.join("data");
        let models_dir = base_dir.join("models");
        let web_dir = base_dir.join("web");
        let _ = fs::create_dir_all(&data_dir);
        let _ = fs::create_dir_all(&models_dir);
        let global_gemini_reference_path = env::var("HOME")
            .map(|h| PathBuf::from(h).join(".gemini").join("GEMINI.md"))
            .unwrap_or_else(|_| PathBuf::from(".gemini").join("GEMINI.md"));
        let qwen_gguf_path = models_dir.join("Qwen3-0.6B-Q8_0.gguf");

        Self {
            corpus_path: data_dir.join("training_corpus.json"),
            skill_knowledge_path: data_dir.join("skill_knowledge.json"),
            custom_samples_path: data_dir.join("custom_samples.json"),
            model_artifact_path: models_dir.join("prompt_model.pfbin"),
            minimind_pretrain_path: data_dir.join("minimind_pretrain_id.jsonl"),
            minimind_sft_path: data_dir.join("minimind_sft_id.jsonl"),
            minimind_model_path: models_dir.join("minimind_id.mmbin"),
            qwen_gguf_path,
            history_path: data_dir.join("history.json"),
            gemini_reference_path: base_dir.join("GEMINi.md"),
            global_gemini_reference_path,
            base_dir,
            web_dir,
            host: "127.0.0.1".to_string(),
            port: 8765,
            ollama_addr: "127.0.0.1:11434".to_string(),
            llama_cpp_addr: "127.0.0.1:8080".to_string(),
            max_input_chars: 16_000,
        }
    }
}

fn resolve_base_dir() -> PathBuf {
    if let Ok(explicit) = env::var("PROMPTFORGE_HOME") {
        let p = PathBuf::from(explicit);
        if p.exists() {
            return p;
        }
    }
    if let Ok(cwd) = env::current_dir() {
        if cwd.join("data").join("training_corpus.json").exists() || cwd.join("Cargo.toml").exists()
        {
            return cwd;
        }
    }
    if let Ok(exe) = env::current_exe() {
        // Jika dijalankan dari target/release/promptforge, naik 2 tingkat ke root proyek.
        if let Some(parent) = exe.parent() {
            if parent.join("data").join("training_corpus.json").exists() {
                return parent.to_path_buf();
            }
            if let Some(grand) = parent.parent().and_then(|p| p.parent()) {
                if grand.join("data").join("training_corpus.json").exists() {
                    return grand.to_path_buf();
                }
            }
        }
    }
    env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}
