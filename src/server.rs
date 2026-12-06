//! Peladen HTTP/1.1 lokal multi-thread (Rust std murni, tanpa dependensi eksternal).
//! Menyajikan REST API JSON serta antarmuka Web UI 100% offline.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use crate::json::{parse_json, JsonValue};
use crate::pipeline::PromptForgeEngine;
use crate::types::{OptimizeRequest, TrainingSample};

const MAX_BODY_BYTES: usize = 131_072; // 128 KiB batas aman payload lokal

pub fn run_http_server(
    engine: Arc<PromptForgeEngine>,
    host: &str,
    port: u16,
) -> Result<(), String> {
    let bind_addr = format!("{}:{}", host, port);
    let listener = TcpListener::bind(&bind_addr)
        .map_err(|e| format!("Gagal membuka port {}: {}", bind_addr, e))?;

    println!("============================================================");
    println!("  PromptForge Local AI (Pure Rust) — 100% Lokal, Nol API Key");
    println!("  Web UI & API : http://{}/", bind_addr);
    println!("  Health Check : http://{}/api/v1/health", bind_addr);
    println!("  Tekan Ctrl+C untuk berhenti.");
    println!("============================================================");
    let _ = std::io::stdout().flush();

    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => {
                let eng = Arc::clone(&engine);
                thread::spawn(move || {
                    handle_connection(stream, &eng);
                });
            }
            Err(e) => {
                eprintln!("[server] Koneksi gagal diterima: {}", e);
            }
        }
    }
    Ok(())
}

pub fn handle_connection(mut stream: TcpStream, engine: &PromptForgeEngine) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(900)));

    let mut reader = BufReader::new(match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    });

    let mut request_line = String::new();
    if reader.read_line(&mut request_line).unwrap_or(0) == 0 {
        return;
    }

    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_uppercase();
    let full_target = parts.next().unwrap_or("/");
    let (path, query) = full_target.split_once('?').unwrap_or((full_target, ""));

    let mut content_length: usize = 0;
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).unwrap_or(0);
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse::<usize>().unwrap_or(0);
            }
        }
    }

    if content_length > MAX_BODY_BYTES {
        write_json_response(
            &mut stream,
            413,
            "Payload Too Large",
            &JsonValue::obj(vec![("error", JsonValue::str_val("Body melebihi batas 128 KiB"))]),
        );
        return;
    }

    let mut body_bytes = vec![0u8; content_length];
    if content_length > 0 && reader.read_exact(&mut body_bytes).is_err() {
        write_json_response(
            &mut stream,
            400,
            "Bad Request",
            &JsonValue::obj(vec![("error", JsonValue::str_val("Body HTTP tidak lengkap"))]),
        );
        return;
    }
    let body_str = String::from_utf8_lossy(&body_bytes).to_string();

    if method == "OPTIONS" {
        let resp = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type\r\nConnection: close\r\n\r\n";
        let _ = stream.write_all(resp.as_bytes());
        return;
    }

    route_request(&mut stream, &method, path, query, &body_str, engine);
}

fn route_request(
    stream: &mut TcpStream,
    method: &str,
    path: &str,
    query: &str,
    body: &str,
    engine: &PromptForgeEngine,
) {
    match (method, path) {
        ("GET", "/") | ("GET", "/index.html") => {
            serve_static(stream, &engine.config.web_dir.join("index.html"), "text/html; charset=utf-8");
        }
        ("GET", "/styles.css") => {
            serve_static(stream, &engine.config.web_dir.join("styles.css"), "text/css; charset=utf-8");
        }
        ("GET", "/app.js") => {
            serve_static(
                stream,
                &engine.config.web_dir.join("app.js"),
                "application/javascript; charset=utf-8",
            );
        }
        ("GET", "/api/v1/health") => {
            let probe = query.contains("probe_slm=true") || query.contains("probe=1");
            write_json_response(stream, 200, "OK", &engine.health_json(probe));
        }
        ("GET", "/api/v1/profiles") => {
            write_json_response(stream, 200, "OK", &engine.profiles_json());
        }
        ("GET", "/api/v1/history") => {
            let limit = parse_query_usize(query, "limit").unwrap_or(25).min(200);
            let items = engine.history(limit);
            let payload = JsonValue::obj(vec![
                ("count", JsonValue::Number(items.len() as f64)),
                (
                    "items",
                    JsonValue::Array(items.iter().map(|i| i.to_json()).collect()),
                ),
            ]);
            write_json_response(stream, 200, "OK", &payload);
        }
        ("DELETE", "/api/v1/history") => match engine.clear_history() {
            Ok(()) => write_json_response(
                stream,
                200,
                "OK",
                &JsonValue::obj(vec![("status", JsonValue::str_val("cleared"))]),
            ),
            Err(e) => write_json_response(
                stream,
                500,
                "Internal Server Error",
                &JsonValue::obj(vec![("error", JsonValue::str_val(e))]),
            ),
        },
        ("POST", "/api/v1/optimize") | ("POST", "/api/v1/analyze") => {
            let parsed = match parse_json(body) {
                Ok(v) => v,
                Err(e) => {
                    write_json_response(
                        stream,
                        400,
                        "Bad Request",
                        &JsonValue::obj(vec![("error", JsonValue::str_val(format!("JSON tidak valid: {}", e)))]),
                    );
                    return;
                }
            };
            let mut req = match OptimizeRequest::from_json(&parsed) {
                Ok(r) => r,
                Err(e) => {
                    write_json_response(
                        stream,
                        400,
                        "Bad Request",
                        &JsonValue::obj(vec![("error", JsonValue::str_val(e))]),
                    );
                    return;
                }
            };
            if path == "/api/v1/analyze" {
                req.save_history = false;
            }
            match engine.optimize(&req) {
                Ok(resp) => write_json_response(stream, 200, "OK", &resp.to_json()),
                Err(e) => write_json_response(
                    stream,
                    400,
                    "Bad Request",
                    &JsonValue::obj(vec![("error", JsonValue::str_val(e))]),
                ),
            }
        }
        ("POST", "/api/v1/minimind/ask") => {
            let parsed = match parse_json(body) {
                Ok(v) => v,
                Err(e) => {
                    write_json_response(
                        stream,
                        400,
                        "Bad Request",
                        &JsonValue::obj(vec![(
                            "error",
                            JsonValue::str_val(format!("JSON tidak valid: {}", e)),
                        )]),
                    );
                    return;
                }
            };
            let prompt = parsed
                .get("prompt")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let mode = parsed
                .get("mode")
                .and_then(|v| v.as_str())
                .unwrap_or("raw");
            let open_thinking = parsed
                .get("open_thinking")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            let max_tokens = parsed
                .get("max_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(320) as usize;
            let temperature = parsed
                .get("temperature")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.25) as f32;
            let seed = parsed.get("seed").and_then(|v| v.as_u64()).unwrap_or(42);

            match engine.ask_minimind(prompt, mode, open_thinking, max_tokens, temperature, seed) {
                Ok((gen, redirect_note)) => {
                    let resp = JsonValue::obj(vec![
                        ("thinking", JsonValue::str_val(gen.thinking)),
                        ("content", JsonValue::str_val(gen.content)),
                        (
                            "generated_tokens",
                            JsonValue::Number(gen.generated_tokens as f64),
                        ),
                        ("elapsed_ms", JsonValue::Number(gen.elapsed_ms)),
                        (
                            "scope_redirect",
                            match redirect_note {
                                Some(n) => JsonValue::str_val(n),
                                None => JsonValue::Null,
                            },
                        ),
                    ]);
                    write_json_response(stream, 200, "OK", &resp);
                }
                Err(e) => write_json_response(
                    stream,
                    400,
                    "Bad Request",
                    &JsonValue::obj(vec![("error", JsonValue::str_val(e))]),
                ),
            }
        }
        ("POST", "/api/v1/scan") => {
            let parsed = match parse_json(body) {
                Ok(v) => v,
                Err(e) => {
                    write_json_response(
                        stream,
                        400,
                        "Bad Request",
                        &JsonValue::obj(vec![("error", JsonValue::str_val(format!("JSON tidak valid: {}", e)))]),
                    );
                    return;
                }
            };
            let dir = parsed
                .get("workspace_dir")
                .or_else(|| parsed.get("dir"))
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim();
            match engine.scan_workspace(dir) {
                Ok(report) => write_json_response(stream, 200, "OK", &report.to_json()),
                Err(e) => write_json_response(
                    stream,
                    400,
                    "Bad Request",
                    &JsonValue::obj(vec![("error", JsonValue::str_val(e))]),
                ),
            }
        }
        ("POST", "/api/v1/train") => match engine.retrain() {
            Ok(metrics) => write_json_response(stream, 200, "OK", &metrics.to_json()),
            Err(e) => write_json_response(
                stream,
                500,
                "Internal Server Error",
                &JsonValue::obj(vec![("error", JsonValue::str_val(e))]),
            ),
        },
        ("POST", "/api/v1/samples") => {
            let parsed = match parse_json(body) {
                Ok(v) => v,
                Err(e) => {
                    write_json_response(
                        stream,
                        400,
                        "Bad Request",
                        &JsonValue::obj(vec![("error", JsonValue::str_val(format!("JSON tidak valid: {}", e)))]),
                    );
                    return;
                }
            };
            let text = parsed.get("text").and_then(|v| v.as_str()).unwrap_or("").trim();
            let domain = parsed.get("domain").and_then(|v| v.as_str()).unwrap_or("").trim();
            let archetype = parsed.get("archetype").and_then(|v| v.as_str()).unwrap_or("").trim();
            if text.len() < 4 || domain.is_empty() || archetype.is_empty() {
                write_json_response(
                    stream,
                    400,
                    "Bad Request",
                    &JsonValue::obj(vec![(
                        "error",
                        JsonValue::str_val("Field 'text' (min 4 huruf), 'domain', dan 'archetype' wajib diisi"),
                    )]),
                );
                return;
            }
            let sample = TrainingSample {
                text: text.to_string(),
                domain: domain.to_string(),
                archetype: archetype.to_string(),
            };
            match engine.add_sample_and_retrain(sample) {
                Ok((custom_count, metrics)) => {
                    let payload = JsonValue::obj(vec![
                        ("status", JsonValue::str_val("added_and_retrained")),
                        ("custom_samples_count", JsonValue::Number(custom_count as f64)),
                        ("train_metrics", metrics.to_json()),
                    ]);
                    write_json_response(stream, 200, "OK", &payload);
                }
                Err(e) => write_json_response(
                    stream,
                    500,
                    "Internal Server Error",
                    &JsonValue::obj(vec![("error", JsonValue::str_val(e))]),
                ),
            }
        }
        _ => {
            write_json_response(
                stream,
                404,
                "Not Found",
                &JsonValue::obj(vec![("error", JsonValue::str_val("Endpoint tidak ditemukan"))]),
            );
        }
    }
}

fn parse_query_usize(query: &str, key: &str) -> Option<usize> {
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            if k == key {
                return v.parse::<usize>().ok();
            }
        }
    }
    None
}

fn serve_static(stream: &mut TcpStream, file_path: &std::path::Path, content_type: &str) {
    match fs::read(file_path) {
        Ok(bytes) => {
            let header = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: {}\r\nContent-Length: {}\r\nX-Content-Type-Options: nosniff\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n",
                content_type,
                bytes.len()
            );
            let _ = stream.write_all(header.as_bytes());
            let _ = stream.write_all(&bytes);
        }
        Err(_) => {
            write_json_response(
                stream,
                404,
                "Not Found",
                &JsonValue::obj(vec![(
                    "error",
                    JsonValue::str_val(format!("Aset statis tidak ditemukan: {}", file_path.display())),
                )]),
            );
        }
    }
}

fn write_json_response(stream: &mut TcpStream, code: u16, reason: &str, payload: &JsonValue) {
    let body = payload.to_json_string();
    let header = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n\r\n",
        code,
        reason,
        body.len()
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(body.as_bytes());
}
