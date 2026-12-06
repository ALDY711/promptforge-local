//! Jembatan opsional untuk SLM lokal (Ollama atau llama.cpp server di localhost) TANPA API key.
//! Menggunakan TCP murni dengan timeout ketat; jika tidak aktif, mesin langsung memakai
//! kompilator Rust ML lokal secara instan tanpa error.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::time::Duration;

use crate::json::{parse_json, JsonValue};

#[derive(Debug, Clone)]
pub struct SlmProbeStatus {
    pub available: bool,
    pub backend: String,
    pub model_name: Option<String>,
    pub endpoint: String,
}

impl SlmProbeStatus {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("available", JsonValue::Bool(self.available)),
            ("backend", JsonValue::str_val(&self.backend)),
            (
                "model_name",
                match &self.model_name {
                    Some(m) => JsonValue::str_val(m),
                    None => JsonValue::Null,
                },
            ),
            ("endpoint", JsonValue::str_val(&self.endpoint)),
        ])
    }
}

fn http_request(
    addr_str: &str,
    method: &str,
    path: &str,
    body: Option<&str>,
    connect_timeout_ms: u64,
    io_timeout_ms: u64,
) -> Result<(u16, String), String> {
    let addr: SocketAddr = addr_str
        .to_socket_addrs()
        .map_err(|e| format!("Alamat tidak valid '{}': {}", addr_str, e))?
        .next()
        .ok_or_else(|| format!("Alamat '{}' tidak menghasilkan socket", addr_str))?;

    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_millis(connect_timeout_ms))
        .map_err(|e| format!("Tidak dapat terhubung ke {}: {}", addr_str, e))?;
    let io_timeout = Duration::from_millis(io_timeout_ms);
    let _ = stream.set_read_timeout(Some(io_timeout));
    let _ = stream.set_write_timeout(Some(io_timeout));

    let payload = body.unwrap_or("");
    let req = if body.is_some() {
        format!(
            "{} {} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            method,
            path,
            addr_str,
            payload.len(),
            payload
        )
    } else {
        format!(
            "{} {} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n",
            method, path, addr_str
        )
    };

    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("Gagal mengirim permintaan HTTP lokal: {}", e))?;

    let mut raw_resp = Vec::new();
    let _ = stream.read_to_end(&mut raw_resp);
    let text = String::from_utf8_lossy(&raw_resp).to_string();

    let (head, resp_body) = text
        .split_once("\r\n\r\n")
        .ok_or_else(|| "Respons HTTP tidak lengkap".to_string())?;
    let status_code = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(500);

    // Tangani chunked transfer encoding sederhana bila Ollama/server mengirim chunked.
    let body_clean = if head.to_lowercase().contains("transfer-encoding: chunked") {
        decode_chunked(resp_body)
    } else {
        resp_body.to_string()
    };

    Ok((status_code, body_clean))
}

fn decode_chunked(raw: &str) -> String {
    let mut out = String::new();
    let mut rest = raw;
    while let Some((size_hex, after_size)) = rest.split_once("\r\n") {
        let size = usize::from_str_radix(size_hex.trim(), 16).unwrap_or(0);
        if size == 0 || size > after_size.len() {
            break;
        }
        out.push_str(&after_size[..size]);
        rest = after_size
            .get(size..)
            .unwrap_or("")
            .trim_start_matches("\r\n");
    }
    if out.is_empty() {
        raw.to_string()
    } else {
        out
    }
}

pub fn probe_local_slm(ollama_addr: &str, llama_cpp_addr: &str) -> SlmProbeStatus {
    // 1. Cek Ollama lokal (127.0.0.1:11434) tanpa API key.
    if let Ok((200, body)) = http_request(ollama_addr, "GET", "/api/tags", None, 250, 600) {
        if let Ok(json) = parse_json(&body) {
            let model_name = json
                .get("models")
                .and_then(|m| m.as_array())
                .and_then(|arr| arr.first())
                .and_then(|first| first.get("name"))
                .and_then(|n| n.as_str())
                .map(|s| s.to_string());
            if model_name.is_some() {
                return SlmProbeStatus {
                    available: true,
                    backend: "ollama_local".to_string(),
                    model_name,
                    endpoint: format!("http://{}", ollama_addr),
                };
            }
        }
    }

    // 2. Cek llama.cpp server lokal (127.0.0.1:8080) tanpa API key.
    if let Ok((200, _)) = http_request(llama_cpp_addr, "GET", "/health", None, 250, 600) {
        return SlmProbeStatus {
            available: true,
            backend: "llama_cpp_local".to_string(),
            model_name: Some("local-gguf".to_string()),
            endpoint: format!("http://{}", llama_cpp_addr),
        };
    }

    // 3. Cek server OpenAI-compatible lokal (mis. LM Studio / llamafile / vLLM di 127.0.0.1:1234 atau PROMPTFORGE_OPENAI_LOCAL_ADDR).
    let oai_local = std::env::var("PROMPTFORGE_OPENAI_LOCAL_ADDR")
        .unwrap_or_else(|_| "127.0.0.1:1234".to_string());
    if let Ok((200, body)) = http_request(&oai_local, "GET", "/v1/models", None, 200, 500) {
        let model_name = parse_json(&body)
            .ok()
            .and_then(|j| {
                j.get("data")
                    .and_then(|d| d.as_array())
                    .and_then(|arr| arr.first())
                    .and_then(|m| m.get("id"))
                    .and_then(|s| s.as_str())
                    .map(|s| s.to_string())
            })
            .or_else(|| Some("local-openai-slm".to_string()));
        return SlmProbeStatus {
            available: true,
            backend: "openai_compatible_local".to_string(),
            model_name,
            endpoint: format!("http://{}", oai_local),
        };
    }

    SlmProbeStatus {
        available: false,
        backend: "none (using built-in Rust ML engine)".to_string(),
        model_name: None,
        endpoint: String::new(),
    }
}

/// Memoles prompt hasil kompilasi menggunakan SLM lokal jika aktif; mengembalikan None bila tidak tersedia.
pub fn try_polish_with_local_slm(
    compiled_prompt: &str,
    lang: &str,
    ollama_addr: &str,
    llama_cpp_addr: &str,
) -> (Option<String>, String) {
    let probe = probe_local_slm(ollama_addr, llama_cpp_addr);
    if !probe.available {
        return (
            None,
            "slm_offline_fallback_to_rust_ml".to_string(),
        );
    }

    let instruction = if lang == "en" {
        format!(
            "You are a precision prompt editor. Polish the wording of the following structured prompt for maximum AI clarity while keeping EVERY tag/section, constraint, and detail intact. Return ONLY the polished prompt:\n\n{}",
            compiled_prompt
        )
    } else {
        format!(
            "Anda adalah editor prompt presisi. Haluskan kalimat pada prompt terstruktur berikut agar makin jernih dipahami AI dengan TETAP mempertahankan seluruh tag/bagian, kendala, dan detailnya. Kembalikan HANYA teks prompt final:\n\n{}",
            compiled_prompt
        )
    };

    if probe.backend == "ollama_local" {
        if let Some(model) = probe.model_name {
            let body = JsonValue::obj(vec![
                ("model", JsonValue::str_val(&model)),
                ("prompt", JsonValue::str_val(&instruction)),
                ("stream", JsonValue::Bool(false)),
            ])
            .to_json_string();
            if let Ok((200, resp)) =
                http_request(ollama_addr, "POST", "/api/generate", Some(&body), 500, 30_000)
            {
                if let Ok(parsed) = parse_json(&resp) {
                    if let Some(text) = parsed.get("response").and_then(|v| v.as_str()) {
                        let trimmed = text.trim();
                        if trimmed.len() >= compiled_prompt.len() / 2 {
                            return (
                                Some(trimmed.to_string()),
                                format!("polished_via_ollama:{}", model),
                            );
                        }
                    }
                }
            }
        }
    } else if probe.backend == "llama_cpp_local" || probe.backend == "openai_compatible_local" {
        let target_addr = probe.endpoint.trim_start_matches("http://");
        let model_id = probe.model_name.unwrap_or_else(|| "local-model".to_string());
        let chat_body = JsonValue::obj(vec![
            ("model", JsonValue::str_val(&model_id)),
            (
                "messages",
                JsonValue::Array(vec![JsonValue::obj(vec![
                    ("role", JsonValue::str_val("user")),
                    ("content", JsonValue::str_val(&instruction)),
                ])]),
            ),
            ("temperature", JsonValue::Number(0.35)),
            ("max_tokens", JsonValue::Number(2048.0)),
        ])
        .to_json_string();

        if let Ok((200, resp)) =
            http_request(target_addr, "POST", "/v1/chat/completions", Some(&chat_body), 500, 35_000)
        {
            if let Ok(parsed) = parse_json(&resp) {
                if let Some(text) = parsed
                    .get("choices")
                    .and_then(|c| c.as_array())
                    .and_then(|arr| arr.first())
                    .and_then(|f| f.get("message"))
                    .and_then(|m| m.get("content"))
                    .and_then(|v| v.as_str())
                {
                    let trimmed = text.trim();
                    if trimmed.len() >= compiled_prompt.len() / 2 {
                        return (
                            Some(trimmed.to_string()),
                            format!("polished_via_{}:{}", probe.backend, model_id),
                        );
                    }
                }
            }
        }

        if probe.backend == "llama_cpp_local" {
            let body = JsonValue::obj(vec![
                ("prompt", JsonValue::str_val(&instruction)),
                ("n_predict", JsonValue::Number(1536.0)),
                ("temperature", JsonValue::Number(0.35)),
            ])
            .to_json_string();
            if let Ok((200, resp)) =
                http_request(llama_cpp_addr, "POST", "/completion", Some(&body), 500, 35_000)
            {
                if let Ok(parsed) = parse_json(&resp) {
                    if let Some(text) = parsed.get("content").and_then(|v| v.as_str()) {
                        let trimmed = text.trim();
                        if trimmed.len() >= compiled_prompt.len() / 2 {
                            return (
                                Some(trimmed.to_string()),
                                "polished_via_llama_cpp".to_string(),
                            );
                        }
                    }
                }
            }
        }
    }

    (None, "slm_timeout_fallback_to_rust_ml".to_string())
}
