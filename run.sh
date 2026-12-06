#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="$ROOT_DIR/target/release/promptforge"

ensure_built() {
  if [[ -x "$BIN" ]]; then
    return
  fi
  if [[ -x "$ROOT_DIR/promptforge" ]]; then
    BIN="$ROOT_DIR/promptforge"
    return
  fi
  echo "[run.sh] Membangun biner rilis Rust..."
  (cd "$ROOT_DIR" && cargo build --release)
}

download_qwen_model() {
  local out_final="$ROOT_DIR/models/Qwen3-0.6B-Q8_0.gguf"
  local out_part="$ROOT_DIR/models/Qwen3-0.6B-Q8_0.gguf.part"
  mkdir -p "$ROOT_DIR/models"

  python3 -u - "$out_part" "$out_final" <<'PY'
import hashlib, os, sys, time, urllib.request

out_part, out_final = sys.argv[1], sys.argv[2]
url = "https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf"
expected_size = 639446688
expected_sha256 = "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031"
chunk_size = 4 * 1024 * 1024

def verify_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            return None
        h.update(magic)
        while True:
            b = f.read(4 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

if os.path.exists(out_final) and os.path.getsize(out_final) == expected_size:
    print("[download-model] Memeriksa integritas SHA-256 berkas yang sudah ada...")
    if verify_sha256(out_final) == expected_sha256:
        print(f"[download-model] Sudah lengkap & terverifikasi: {out_final}")
        sys.exit(0)
    print("[download-model] Hash tidak cocok, mengunduh ulang...")

fd = os.open(out_part, os.O_CREAT | os.O_RDWR, 0o644)
os.ftruncate(fd, expected_size)

missing = []
pos = 0
idx = 0
while pos < expected_size:
    end = min(pos + chunk_size - 1, expected_size - 1)
    data = os.pread(fd, end - pos + 1, pos)
    if not any(data):
        missing.append((idx, pos, end))
    pos += chunk_size
    idx += 1

print(f"[download-model] Mengunduh {len(missing)}/{idx} chunk (Qwen3-0.6B-Q8_0.gguf, 609.82 MB)...")
t0 = time.time()
done_bytes = 0
for n, (cidx, start, end) in enumerate(missing, 1):
    expected = end - start + 1
    ok = False
    for attempt in range(25):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "Range": f"bytes={start}-{end}",
                    "User-Agent": "Mozilla/5.0",
                    "Connection": "close",
                },
            )
            with urllib.request.urlopen(req, timeout=45) as resp:
                buf = bytearray()
                while len(buf) < expected:
                    part = resp.read(min(262144, expected - len(buf)))
                    if not part:
                        break
                    buf.extend(part)
            if len(buf) != expected:
                raise IOError(f"Short read {len(buf)}/{expected}")
            os.pwrite(fd, buf, start)
            done_bytes += expected
            if n % 4 == 0 or n == len(missing):
                dt = max(0.001, time.time() - t0)
                rate = (done_bytes / 1048576.0) / dt
                pct = ((idx - len(missing) + n) * 100.0) / idx
                print(f"  [{n}/{len(missing)}] {pct:.1f}% | {rate:.2f} MB/s")
            ok = True
            break
        except Exception as e:
            wait = min(12.0, 1.5 * (attempt + 1))
            if attempt >= 2:
                print(f"  [chunk {cidx}] retry {attempt+1}/25 ({e}), tidur {wait:.1f}s")
            time.sleep(wait)
    if not ok:
        os.close(fd)
        raise SystemExit(f"Gagal mengunduh chunk {cidx} setelah 25 percobaan.")

os.fsync(fd)
os.close(fd)
print("[download-model] Memverifikasi SHA-256 penuh...")
actual = verify_sha256(out_part)
if actual != expected_sha256:
    raise SystemExit(f"SHA-256 tidak cocok! expected={expected_sha256}, actual={actual}")
os.replace(out_part, out_final)
print(f"[download-model] SELESAI & TERVERIFIKASI: {out_final} ({expected_size} byte)")
PY
}

CMD="${1:-help}"
shift || true

case "$CMD" in
  build)
    (cd "$ROOT_DIR" && cargo build --release)
    ;;
  test)
    (cd "$ROOT_DIR" && cargo test --release "$@")
    ;;
  download-model|pull-model)
    download_qwen_model
    ;;
  web|serve)
    ensure_built
    exec "$BIN" serve "$@"
    ;;
  cli|opt|optimize)
    ensure_built
    exec "$BIN" optimize "$@"
    ;;
  repl|interactive)
    ensure_built
    exec "$BIN" repl
    ;;
  slm-info)
    echo "=== Panduan Mesin Generatif Lokal (Rust Murni) ==="
    echo "1. Utama — Qwen3-0.6B-Q8_0.gguf (609.82 MB, AVX2/FMA Rust murni):"
    echo "   - Unduh otomatis + SHA-256    : ./run.sh download-model"
    echo "   - Tanya langsung Qwen3        : ./run.sh ask-qwen \"jelaskan bedanya SQLite WAL dan rollback journal\""
    echo "   - Susun prompt 1000+ baris    : ./run.sh cli \"...\" -f markdown -d mega"
    echo "2. Ringan bawaan — MiniMind-ID (models/minimind_id.mmbin, ~1.8 MB f16):"
    echo "   - Latih ulang dari korpus ID  : ./run.sh train-minimind"
    echo "   - Tanya MiniMind-ID           : ./run.sh ask-minimind \"buatkan jadwal belajar rust 14 hari\" --structured"
    echo "3. Opsional eksternal (bila aktif di localhost):"
    echo "   - Ollama (:11434) / llama.cpp (:8080)"
    ensure_built
    exec "$BIN" health --probe-slm
    ;;
  train-minimind|ask-qwen|qwen|ask-minimind|minimind|train|bench|history|profiles|health|doctor|analyze|add-sample|scan)
    ensure_built
    exec "$BIN" "$CMD" "$@"
    ;;
  *)
    ensure_built
    exec "$BIN" "$CMD" "$@"
    ;;
esac
