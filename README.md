# PromptForge Local AI (`promptforge-local`)

[![Pure Rust](https://img.shields.io/badge/Rust-100%25%20std%20only-orange?logo=rust)](#spesifikasi-arsitektur)
[![Dependencies](https://img.shields.io/badge/External%20Crates-0-brightgreen)](Cargo.toml)
[![Offline](https://img.shields.io/badge/Mode-100%25%20Offline%20%7C%20Zero%20API%20Key-blue)](#mulai-cepat)
[![GGUF AVX2](https://img.shields.io/badge/Inference-Qwen3%20GGUF%20AVX2%2FFMA-purple)](#mesin-inferensi-qwen3-gguf-murni-rust)
[![Tests](https://img.shields.io/badge/Release%20Tests-17%2F17%20Passing-success)](#pengujian--benchmark-terukur)

**PromptForge Local AI (`v3.0.0`)** adalah arsitek prompt dan mesin penalaran lokal berbasis **100% Rust murni (`std` + POSIX `mmap` + `x86_64 AVX2/FMA`)** dengan **nol crate eksternal di `Cargo.toml`**, **nol API key**, **nol server Python/C++ eksternal**, dan **100% berjalan offline** di mesin lokal.

Aplikasi ini mengubah kalimat singkat atau santai (Bahasa Indonesia maupun Inggris, domain IT maupun non-IT) menjadi spesifikasi prompt siap pakai untuk AI besar (Gemini, Claude, ChatGPT, atau SLM lokal) — mulai dari prompt ringkas hingga **Mega Blueprint `1.000+` baris** (mendukung sampai `5.000` baris) yang adaptif lintas domain, bebas pengulangan kalimat mentah pengguna, dan tidak seragam antar topik.

> **English summary:** A zero-dependency, 100% offline Pure-Rust local AI prompt architect featuring a hand-written `AVX2/FMA` `Qwen3` GGUF v3 inference engine, a 4-model local ensemble classifier across 20 domains and 128 trained skills, a Pure-Rust `MiniMind-ID` causal transformer fallback, and a domain-adaptive `1,000+` line Mega Blueprint generator with CLI, REPL, REST API, and offline Web UI.

---

## Daftar Isi

- [Fitur Utama](#fitur-utama)
- [Arsitektur Pipeline](#arsitektur-pipeline)
- [Mulai Cepat](#mulai-cepat)
- [Mengunduh Model Qwen3 GGUF (609,82 MB)](#mengunduh-model-qwen3-gguf-60982-mb)
- [Panduan CLI](#panduan-cli)
- [Antarmuka Web UI & REST API](#antarmuka-web-ui--rest-api)
- [Tingkat Kedalaman, Format & Waktu Berpikir](#tingkat-kedalaman-format--waktu-berpikir)
- [Variabel Lingkungan & Ganti Model Lebih Besar](#variabel-lingkungan--ganti-model-lebih-besar)
- [Pengujian & Benchmark Terukur](#pengujian--benchmark-terukur)
- [Struktur Repositori & Modul Rust](#struktur-repositori--modul-rust)
- [Rilis Otomatis di GitHub](#rilis-otomatis-di-github)

---

## Fitur Utama

### 1. Mesin Inferensi `Qwen3` GGUF v3 Murni Rust (`src/gguf_qwen.rs`)
- **Nol crate eksternal**: parser GGUF v2/v3, `mmap` *zero-copy* dengan RAII `Drop` (`munmap`), *persistent worker thread pool*, *batched prompt prefill*, `GQA` (`16` Q heads / `8` KV heads), per-head `Q/K RMSNorm`, NeoX `RoPE` (`theta = 1e6`), `SwiGLU`, dan *tied embeddings* ditulis penuh dalam Rust `std`.
- **Akselerasi SIMD `AVX2 + FMA`**: mendukung kuantisasi `F32`, `F16`, `Q4_0`, `Q4_1`, `Q6_K`, dan `Q8_0` (`dot_q8_0_q8_0_avx2` & `dot_q4_0_q8_0_avx2`).
- **Pretokenizer & Byte-Level BPE `Qwen2/Qwen3`**: membaca langsung `151.936` kosakata dan `151.387` aturan merge dari metadata GGUF secara *lossless*.
- **Pengendali Penalaran `<think>`**: memisahkan jendela penalti pengulangan fase `<think>` (`>= 1.09`) dari jendela penulisan jawaban (`1.04`), memblokir token `<think>`/`</think>` ganda setelah fase berpikir usai, serta memutus loop n-gram panjang maupun pengulangan pendek 3x beruntun.

### 2. Arsitek Multi-Bab `Qwen3` + Mega Blueprint `1.000+` Baris (`src/qwen_architect.rs` & `src/mega_blueprint.rs`)
- **Deliberasi Multi-Tahap**:
  - **Tahap 1**: Analis kebutuhan yang membedah peran pakar, fakta kunci, angka/alat, dan kasus tepi di dalam `<think>...</think>`.
  - **Tahap 2A + 2B**: Penulisan multi-bab orisinal dari nol (tanpa templat kaku `compiler.rs` dan tanpa mengulang mentah kalimat pengguna).
  - **Tahap 3 (Audit Kritis Otomatis)**: berjalan pada level `XHigh`/`Max` atau otomatis bila draf masih menyerupai jawaban langsung alih-alih prompt instruksi.
- **Mega Blueprint `1.000+` Baris Anti-Seragam (`-d mega` / `--min-lines N`)**:
  - Memetakan topik ke **8 Keluarga Domain yang berbeda total** kosakata, lensa arsitektural, judul bab, dimensi komponen, skenario tepi, fase kerja, dan metrik buktinya (`AppMobileWeb`, `SystemsBackendSec`, `CulinaryLifestyle`, `BusinessFinance`, `AiDataScience`, `HardwareEmbedded`, `CreativeGameMedia`, `KnowledgeOpsGeneral`).
  - Mengikat komponen langsung ke konsep nyata hasil penalaran `Qwen3`, frasa kunci topik, entitas, `EvidenceLedger`, dan skill lokal terlatih, disertai sidik jari variasi 64-bit (`FNV-1a` + `variation_seed`) dan penjaga deduplikasi baris (`UniqueLineWriter`).
  - Mendukung penuh seluruh 6 format keluaran: `Markdown`, `XML` (tag terstruktur valid), `Hikayat`, `System + User`, `CO-STAR`, dan `JSON` (100% lolos `parse_json()`).

### 3. Mesin AI Lokal Bawaan (Bekerja Instan Bahkan Tanpa `.gguf`)
- **4-Model Ensemble Lokal (`src/ml.rs`)**: gabungan `Neural MLP` + `Softmax Logistic Regression` + `Log-Odds Naive Bayes` + `Cosine k-NN` melintasi **20 domain**, **8 arketipe**, dan **128 skill lokal terlatih** (`models/prompt_model.pfbin`, `7,1 MB`) dengan deteksi *Out-of-Distribution* (OOD) adaptif.
- **MiniMind-ID Pure-Rust Transformer (`src/minimind.rs`)**: Transformer kausal Bahasa Indonesia (`0,94M` parameter, `models/minimind_id.mmbin`, `1,8 MB`) lengkap dengan pelatihan BPE + Pretrain + Full SFT di Rust.
- **6-Stage Planner -> Executor Thinking (`src/thinking.rs`)** & **Safe Workspace Pre-Scanner (`src/scanner.rs`)** yang otomatis menyaring `.env`, kunci privat, biner, dan berkas sensitif sebelum dibaca.
- **Web UI Offline + REST API (`src/server.rs`, `web/`)**: server HTTP/1.1 multi-thread Rust murni dengan batas waktu tulis `900` detik untuk sesi berpikir mendalam.

---

## Arsitektur Pipeline

```text
Input Mentah Pengguna (CLI / Web UI / REST API / REPL)
  │
  ├─► [Tahap 0] Safe Workspace Pre-Scanner (opsional, saring file sensitif & biner)
  ├─► [Tahap 1] Normalisasi Bilingual (ID/EN) & Ekstraksi Frasa Kunci
  ├─► [Tahap 2] Penyelarasan Kejelasan (auto | soothing | preserve_exact, 0 blokir kata)
  ├─► [Tahap 3] Ekstraksi Entitas (teknologi, alat, angka, batasan negatif, celah)
  ├─► [Tahap 4] Klasifikasi 4-Model Ensemble (20 Domain × 8 Arketipe × 128 Skill + OOD)
  ├─► [Tahap 4.5] 6-Stage Local Thinking (Kalibrasi Effort & Evidence Ledger)
  ├─► [Tahap 5–6] Sintesis Prompt:
  │      ├── Prioritas 1 (default): Qwen3-0.6B-Q8_0 GGUF AVX2 Multi-Tahap (<think> + Bab 2A/2B/3)
  │      ├── Prioritas 2 (tanpa GGUF): 5-Round Deep Thinking Beam Critic + MiniMind-ID
  │      └── Prioritas 3 (--fast-think): Kompilator Cepat 1-Lintasan (~0,2 detik)
  ├─► [Tahap 6.5] Mega Blueprint Expander (bila depth=mega atau --min-lines N → 1.000+ baris unik)
  └─► [Tahap 7] Evaluasi Kualitas Kuantitatif (Skor, Baris, Kata, Token) & Riwayat Lokal
```

---

## Mulai Cepat

### Prasyarat
- **Rust toolchain** (`rustc` + `cargo`, edisi 2021 — stabil terbaru).
- **Python 3** (hanya dipakai sekali oleh `./run.sh download-model` untuk mengunduh bobot `.gguf` dan memverifikasi SHA-256).
- **CPU x86_64 dengan AVX2/FMA** disarankan untuk kecepatan optimal inferensi `Qwen3` (fallback skalar otomatis tersedia untuk arsitektur non-AVX2).

### Instalasi dari Sumber

```bash
git clone https://github.com/ALDY711/promptforge-local.git
cd promptforge-local

# 1. Kompilasi biner rilis (nol unduhan crate eksternal!)
cargo build --release

# 2. (Disarankan) Unduh model Qwen3-0.6B-Q8_0.gguf (609,82 MB) + verifikasi SHA-256
./run.sh download-model

# 3. Verifikasi kesehatan sistem & model yang termuat
./run.sh doctor
```

> **Catatan:** Tanpa menjalankan `./run.sh download-model`, PromptForge tetap langsung berjalan 100% offline memakai 4-Model Ensemble + MiniMind-ID + Mega Blueprint `1.000+` baris (`~0,2` detik). Mengunduh `Qwen3-0.6B-Q8_0.gguf` mengaktifkan penalaran `<think>` mendalam multi-tahap penuh.

---

## Mengunduh Model Qwen3 GGUF (609,82 MB)

File bobot `models/Qwen3-0.6B-Q8_0.gguf` tidak disimpan di riwayat git karena melebihi batas `100 MB` per berkas GitHub. Jalankan:

```bash
./run.sh download-model
```

Skrip ini mengunduh secara bertahap (*resumable* per chunk `4 MB` dengan retry otomatis bila koneksi terputus) dari repositori resmi Hugging Face `Qwen/Qwen3-0.6B-GGUF` lalu memverifikasi ukuran (`639.446.688` byte) serta checksum penuh:

```text
SHA-256: 9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031
```

---

## Panduan CLI

Semua perintah dapat dijalankan lewat `./run.sh <perintah>` atau langsung melalui `./target/release/promptforge <perintah>`.

```bash
# 1. Susun Mega Blueprint 1.000+ baris dengan penalaran Qwen3 (default CLI)
./run.sh cli "aku pengen bikin sistem catatan hutang pelanggan warung kelontong di hp android biar ga lupa siapa yg belum bayar" -f markdown --show-thinking

# 2. Target baris kustom (misalnya 1.500 baris) format Hikayat / XML / JSON
./run.sh analyze "buatin resep nasi kebuli kambing pakai rice cooker di rumah buat 5 orang yang rempahnya berasa banget" -f hikayat --min-lines 1500
./run.sh analyze "rancang api backend rust untuk antrean cetak struk kasir" -f json -d mega --fast-think --raw

# 3. Mode cepat (~0,2 detik) tetap 1.000+ baris tanpa Qwen3 decode
./run.sh analyze "rancang rangkaian esp32 sensor suhu dht22 dengan layar oled dan alarm overheat" -f markdown -d mega --fast-think

# 4. Mode lebih ringkas (tidak 1.000 baris)
./run.sh analyze "audit query sql lambat pada tabel transaksi 10 juta baris" -f xml -d comprehensive -e medium

# 5. Variasi sudut pandang & urutan baru pada topik yang sama
./run.sh analyze "strategi pemasaran tiktok untuk kedai kopi rumahan modal 2 juta" -f markdown -d mega --fast-think --vary

# 6. Tanya langsung ke Qwen3-0.6B GGUF di Rust murni
./run.sh ask-qwen "jelaskan perbedaan SQLite WAL dan rollback journal secara singkat"

# 7. Jalankan Web UI offline di http://127.0.0.1:8765
./run.sh web

# 8. Pra-telusur direktori proyek secara aman, diagnostik & benchmark
./run.sh scan .
./run.sh doctor
./run.sh bench --runs 50
```

### Tabel Opsi CLI (`optimize` / `analyze`)

| Flag | Nilai / Deskripsi | Default |
| --- | --- | --- |
| `-f`, `--format` | `xml`, `markdown`, `hikayat`, `system_user`, `costar`, `json` | `xml` |
| `-d`, `--depth` | `standard`, `detailed`, `comprehensive`, `mega` (`1000+` baris) | `mega` (CLI) |
| `--min-lines`, `--lines` | Target baris minimum eksplisit (`120`..`5000`) | `0` (otomatis) |
| `-e`, `--effort`, `--thinking` | `auto`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max` | `auto` |
| `-T`, `--deep-think` | Paksa aktifkan penalaran mendalam `Qwen3` multi-tahap | Aktif |
| `--fast-think`, `--fast` | Lewati decode `Qwen3` (kompilasi + Mega Blueprint `~0,2` dtk) | Nonaktif |
| `--show-thinking` | Tampilkan isi `<think>` `Qwen3` & jejak 6-tahap lokal | Nonaktif |
| `-l`, `--lang` | `auto`, `id`, `en` | `auto` |
| `-m`, `--model` | `universal`, `gemini`, `claude`, `gpt`, `local_slm` | `universal` |
| `-p`, `--profile` | `universal_engineer`, `hikayat_storyteller`, `rebase_technical`, `core_autonomous_deliberation`, `software_architect`, `defensive_auditor`, `academic_researcher` | `universal_engineer` |
| `-c`, `--context` | Konteks tambahan bebas | Kosong |
| `-w`, `--scan-dir` | Direktori workspace yang dipindai aman sebelum penyusunan | Tidak aktif |
| `--clarity` | `auto`, `soothing` (`--soothing`), `preserve_exact` (`--exact`) | `auto` |
| `--vary` / `--seed <n>` | Hasilkan variasi sidik jari & lensa baru | `0` |
| `--raw` / `--json` / `--no-save` | Keluaran teks saja / JSON lengkap / jangan simpan riwayat | Format tabel |

---

## Antarmuka Web UI & REST API

Jalankan server lokal:

```bash
./run.sh web --host 127.0.0.1 --port 8765
```

Lalu buka `http://127.0.0.1:8765/` di browser. Web UI menyediakan pilihan format, kedalaman (`Mega Blueprint 1000+ Baris` sebagai default), input `Target Baris Minimum`, pemilih tingkat thinking, penghitung waktu berpikir *real-time*, tombol **Variasi Baru**, diagnostik 4-Model Ensemble, riwayat lokal, serta tab pelatihan ulang lokal.

### Endpoint REST API (`src/server.rs`)

| Metode | Endpoint | Fungsi |
| --- | --- | --- |
| `GET` | `/api/v1/health[?probe_slm=true]` | Status mesin, RAM RSS, status model `Qwen3` & `MiniMind-ID` |
| `GET` | `/api/v1/profiles` | Daftar 20 domain, 8 arketipe, 7 profil gaya, dan 128 skill |
| `POST` | `/api/v1/optimize` | Optimasi prompt + simpan ke `data/history.json` |
| `POST` | `/api/v1/analyze` | Optimasi prompt tanpa menyimpan ke riwayat |
| `POST` | `/api/v1/minimind/ask` | Tanya langsung ke Transformer `MiniMind-ID` lokal |
| `POST` | `/api/v1/scan` | Pra-telusur aman direktori workspace |
| `GET` | `/api/v1/history?limit=20` | Ambil daftar riwayat optimasi lokal |
| `DELETE` | `/api/v1/history` | Bersihkan riwayat lokal |
| `POST` | `/api/v1/train` | Latih ulang 4-Model Ensemble dari korpus lokal |
| `POST` | `/api/v1/samples` | Tambah sampel latih kustom lalu latih ulang otomatis |

Contoh pemanggilan API via `curl`:

```bash
curl -s http://127.0.0.1:8765/api/v1/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "raw_prompt": "buatkan sistem catatan hutang pelanggan warung kelontong di hp android",
    "output_format": "markdown",
    "depth": "mega",
    "min_lines": 1080,
    "deep_thinking": false
  }' | head -c 600
```

---

## Tingkat Kedalaman, Format & Waktu Berpikir

Pengukuran nyata dilakukan pada laptop **AMD Ryzen 5 7430U** (CPU-only `AVX2/FMA`, ~6–7 token/detik saat RAM bebas sempit `~380–750 MiB`):

| Mode / Level | Putaran `Qwen3` | Perkiraan / Terukur Waktu | Status |
| --- | --- | --- | --- |
| `--fast-think` (termasuk `-d mega` `1.080+` baris) | 0 | **~0,2 detik** | Terukur langsung |
| `-T -e minimal` / `-e low` | 1 tahap | **~1 – 1,5 menit** | Perkiraan anggaran token |
| `-T -e high` (`Comprehensive`) | 2–3 putaran | **3,7 – 5 menit** (`224–297 dtk`) | Terukur langsung |
| `-T -e medium` / `-e high` + `-d mega` (`1.079` baris) | 3 putaran (Analis + Bab 2A + Bab 2B) | **~6,9 menit** (`413 dtk`) | Terukur langsung |
| `-T -e xhigh` / `-e max` + `-d mega` | 4 putaran (+ Audit Kritis Tahap 3) | **~8 – 13 menit** (timeout server `15 menit`) | Perkiraan anggaran token |

> **Tips kecepatan:** Semakin lega RAM bebas (> 1 GB) agar seluruh file `610 MB` tetap hangat di *page cache* `mmap`, semakin cepat kecepatan decode CPU. Gunakan `--fast-think` saat ingin hasil `1.000+` baris seketika (`~0,2 dtk`), atau aktifkan mode `Qwen3` saat ingin penalaran `<think>` mendalam.

---

## Variabel Lingkungan & Ganti Model Lebih Besar

Mesin [src/gguf_qwen.rs](src/gguf_qwen.rs) membaca dimensi layer, head, hidden size, dan vocab secara dinamis dari header GGUF. Jika mesin kamu memiliki RAM kosong `>= 2–4 GB`, kamu bisa langsung memakai model `Qwen3-1.7B` atau `Qwen3-4B` (kuantisasi `Q4_0`, `Q4_1`, `Q6_K`, atau `Q8_0`):

```bash
export PROMPTFORGE_GGUF_PATH=/path/ke/Qwen3-1.7B-Q4_0.gguf
export PROMPTFORGE_HOST=127.0.0.1
export PROMPTFORGE_PORT=8765
export PROMPTFORGE_OLLAMA_ADDR=127.0.0.1:11434
export PROMPTFORGE_LLAMACPP_ADDR=127.0.0.1:8080
./run.sh web
```

---

## Pengujian & Benchmark Terukur

Jalankan seluruh 17 pengujian unit dan integrasi rilis:

```bash
cargo test --release
```

Hasil verifikasi nyata pada build `v3.0.0`:
- **Kompilasi**: `cargo build --release` → **0 error, 0 warning** (`~39–44 dtk`, biner tunggal ter-strip).
- **Suite Tes**: `17 passed; 0 failed; 0 ignored` (mencakup JSON round-trip, normalisasi, ekstraksi entitas, 4-Model CV + OOD, 6 format, server HTTP E2E, Safe Workspace Scanner, MiniMind-ID BPE + backprop, 5-Round Deep Thinking, `Qwen3` GGUF AVX2 non-echo reasoning, dan **Test #17 Mega Blueprint `1.000+` baris anti-seragam**).
- **RAM RSS Awal (`./run.sh doctor`)**: **`77,26 MB`** saat `Qwen3-0.6B-Q8_0.gguf` (`609,82 MB`) sudah di-`mmap`.
- **Uji Anti-Seragam `1.000+` Baris**:
  - Topik A (aplikasi catatan hutang warung Android): **`1.082` baris**, `39.809` kata, keunikan baris internal **`100,0%` (`942/942`)**.
  - Topik B (resep nasi kebuli kambing rice cooker 5 orang): **`1.080` baris**, `41.258` kata, keunikan baris internal **`100,0%` (`941/941`)**.
  - Overlap baris isi antar kedua topik: **`4,46%` (`42/941`)** — `95,54%` berbeda.

---

## Struktur Repositori & Modul Rust

```text
promptforge-local/
├── Cargo.toml                  # 100% Rust std murni, nol dependensi crate eksternal
├── run.sh                      # Wrapper build, test, download-model (SHA-256), CLI & Web UI
├── .github/workflows/
│   ├── ci.yml                  # CI build & cargo test --release pada push/PR
│   └── release.yml             # Auto-build & publikasi arsip Linux x86_64 pada tag v*
├── data/                       # Korpus latih 20 domain, 128 skill & korpus ID MiniMind
├── models/                     # Model lokal ringan (.pfbin 7.1 MB, .mmbin 1.8 MB); .gguf diunduh terpisah
├── web/                        # Antarmuka Web UI offline (index.html, app.js, styles.css)
└── src/
    ├── main.rs                 # Titik masuk biner tunggal
    ├── cli.rs                  # Parser CLI, REPL interaktif, subperintah doctor/ask-qwen/analyze
    ├── config.rs               # Konfigurasi jalur berkas & variabel lingkungan
    ├── types.rs                # Struktur permintaan/respons, PromptDepth::Mega, JSON codec
    ├── json.rs                 # Parser & serializer JSON murni Rust (zero-dependency)
    ├── normalizer.rs           # Normalisasi slang ID/EN & ekstraksi frasa kunci
    ├── compliance.rs           # Penyelarasan istilah ambigu tanpa pemblokiran kata
    ├── extractor.rs            # Ekstraksi entitas teknis, kuantitas, alat & batasan negatif
    ├── knowledge.rs            # 20 Domain Blueprint, 8 Arketipe & 7 Profil Gaya
    ├── ml.rs                   # 4-Model Ensemble (Neural MLP, Softmax LR, NB, k-NN) + OOD
    ├── thinking.rs             # 6-Stage Planner->Executor Thinking & Evidence Ledger
    ├── scanner.rs              # Safe Workspace Pre-Scanner (anti-baca berkas sensitif/biner)
    ├── gguf_qwen.rs            # Mesin inferensi Qwen3 GGUF v2/v3 AVX2/FMA + BPE + anti-loop
    ├── qwen_architect.rs       # Arsitek Prompt Multi-Tahap & Multi-Bab Qwen3
    ├── mega_blueprint.rs       # Generator Cetak Biru 1.000+ Baris (8 Keluarga Domain, anti-seragam)
    ├── minimind.rs             # Transformer kausal MiniMind-ID (train + inference murni Rust)
    ├── deep_think.rs           # Pipeline Deep Thinking 5-putaran (fallback tanpa GGUF)
    ├── compiler.rs             # Kompilator cepat 1-lintasan lintas 6 format
    ├── synthesizer.rs          # Sintesis kontekstual dinamis bebas boilerplate
    ├── slm_bridge.rs           # Jembatan opsional ke Ollama / llama.cpp lokal
    ├── scorer.rs               # Evaluator kuantitatif kualitas prompt (skor, baris, kata, token)
    ├── storage.rs              # Penyimpanan riwayat lokal & sampel kustom
    ├── server.rs               # Server HTTP/1.1 multi-thread murni std::net (timeout 900 dtk)
    ├── pipeline.rs             # Orkestrator utama 7-tahap thread-safe
    └── tests.rs                # 17 uji unit & integrasi end-to-end
```

---

## Rilis Otomatis di GitHub

Workflow [`.github/workflows/release.yml`](.github/workflows/release.yml) akan otomatis membangun biner rilis Linux `x86_64`, menjalankan `cargo test --release`, membuat `SHA256SUMS.txt`, dan menerbitkannya ke halaman **GitHub Releases** setiap kali kamu mendorong tag `v*`:

```bash
git push -u origin main
git tag -a v3.0.0 -m "PromptForge Local AI v3.0.0 — Pure-Rust AVX2 Qwen3 + 1000+ Line Mega Blueprint"
git push origin v3.0.0
```

> Opsional: Jika ingin bobot `models/Qwen3-0.6B-Q8_0.gguf` (`609,82 MB`) juga tersedia langsung di tab Releases GitHub selain dari Hugging Face, kamu dapat mengunggahnya sebagai aset tambahan pada halaman Release `v3.0.0` (batas aset GitHub Releases adalah `2 GB` per file).
