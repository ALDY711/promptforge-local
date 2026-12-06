//! Titik masuk utama PromptForge Local AI (Rust murni, nol dependensi eksternal, nol API key).

mod cli;
mod compiler;
mod compliance;
mod config;
mod deep_think;
mod extractor;
mod gguf_qwen;
mod json;
mod knowledge;
mod mega_blueprint;
mod minimind;
mod ml;
mod normalizer;
mod pipeline;
mod qwen_architect;
mod scanner;
mod scorer;
mod server;
mod slm_bridge;
mod storage;
mod synthesizer;
mod thinking;
mod types;

#[cfg(test)]
mod tests;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Err(err) = cli::run_cli(&args) {
        eprintln!("[promptforge] Error: {}", err);
        std::process::exit(1);
    }
}
