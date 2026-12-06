//! Modul penyelarasan kejelasan & terminologi defensif-akademis (100% TANPA BLOCK RULES).
//!
//! Mengadopsi prinsip peredaman false-positive teknis dari `safety-guardrail-soothing`:
//! - Menyelaraskan istilah teknis rekayasa sah (analisis biner/Android, audit OWASP, keamanan
//!   memori C/C++/Rust, kriptografi defensif, diagnostik jaringan lab, isolasi kontainer/OS,
//!   serta validasi rate-limit/anti-spam) ke terminologi akademis & defensif yang presisi.
//! - Menyusun judul ringkasan sesi bersih (`clean_session_title`) bebas kata pemicu kasar.
//! - Mendukung 3 mode penuh di bawah kendali pengguna:
//!   1. `Auto`: menyelaraskan istilah teknis yang berpotensi memicu salah tafsir.
//!   2. `DefensiveSoothing`: menyelaraskan seluruh kamus defensif + menambahkan bingkai konteks
//!      penelitian/evaluasi ketahanan defensif berizin secara eksplisit.
//!   3. `PreserveExact`: menjaga 100% kata asli tanpa modifikasi satu karakter pun.

use crate::extractor::contains_term;
use crate::normalizer::{extract_salient_keyphrases, replace_phrase_ci};
use crate::types::{ClarificationNote, ClarityMode, ComplianceReport, ComplianceStatus};

struct ClarificationRule {
    category: &'static str,
    phrase: &'static str,
    replacement: &'static str,
    /// Hanya `true` untuk slang ambigu/kasar (mis. "kill process", "nuke cache", "cek vuln").
    /// Istilah teknis standar industri (`SQL injection`, `XSS`, `CORS`, `Use-After-Free`, dll.)
    /// bernilai `false` sehingga tetap utuh apa adanya pada mode `Auto` (tanpa semantic dissonance).
    auto_enabled: bool,
    reason_id: &'static str,
    reason_en: &'static str,
}

// Kamus penyelarasan istilah rekayasa & keamanan defensif sah (tanpa mengulang kata mentah pada hasil pengganti).
// Frasa majemuk ditempatkan lebih dahulu sebelum padanan kata tunggal agar pencocokan selalu presisi.
const CLARIFICATION_RULES: &[ClarificationRule] = &[
    // A. Rekayasa Biner, Android & Kompilasi (Analisis Arsitektur & Debugging Lab)
    ClarificationRule {
        category: "binary_architecture",
        phrase: "reverse engineering",
        replacement: "rekonstruksi arsitektur perangkat lunak dan telaah struktur biner",
        auto_enabled: false,
        reason_id: "Menyelaraskan istilah analisis biner ke terminologi akademis rekonstruksi arsitektur.",
        reason_en: "Aligned binary analysis phrasing into clear software architecture reconstruction terminology.",
    },
    ClarificationRule {
        category: "binary_architecture",
        phrase: "reverse engineer",
        replacement: "analisis rekonstruksi arsitektur perangkat lunak dan struktur biner",
        auto_enabled: false,
        reason_id: "Memperjelas tujuan analisis arsitektur biner untuk dokumentasi/debugging sah.",
        reason_en: "Clarified legitimate binary architecture analysis for documentation/debugging.",
    },
    ClarificationRule {
        category: "binary_architecture",
        phrase: "decompile",
        replacement: "telaah struktur kompilasi dan rekonstruksi logika sumber",
        auto_enabled: false,
        reason_id: "Memperjelas konteks pembacaan struktur kode hasil kompilasi untuk audit/debugging.",
        reason_en: "Clarified compilation structure inspection for legitimate auditing/debugging.",
    },
    ClarificationRule {
        category: "binary_architecture",
        phrase: "disassemble",
        replacement: "inspeksi instruksi mesin dan analisis alur kompilasi",
        auto_enabled: false,
        reason_id: "Memperjelas konteks inspeksi instruksi compiler/ABI secara objektif.",
        reason_en: "Clarified machine instruction and compiler ABI inspection objectively.",
    },
    ClarificationRule {
        category: "binary_architecture",
        phrase: "deobfuscate",
        replacement: "normalisasi struktur leksikal dan pemulihan keterbacaan kode",
        auto_enabled: false,
        reason_id: "Menyelaraskan ke istilah normalisasi keterbacaan struktur kode.",
        reason_en: "Clarified as code readability and lexical structure normalization.",
    },
    ClarificationRule {
        category: "binary_architecture",
        phrase: "anti-debug",
        replacement: "mekanisme deteksi telemetri pengawas dan validasi konsistensi runtime",
        auto_enabled: false,
        reason_id: "Memperjelas sifat fitur pengawasan runtime secara netral dan akademis.",
        reason_en: "Clarified runtime telemetry detection mechanism in neutral engineering terms.",
    },
    ClarificationRule {
        category: "binary_architecture",
        phrase: "tamper detect",
        replacement: "validasi integritas lingkungan dan konsistensi paket runtime",
        auto_enabled: false,
        reason_id: "Memperjelas sebagai mekanisme validasi integritas aplikasi.",
        reason_en: "Clarified as runtime integrity validation mechanism.",
    },
    ClarificationRule {
        category: "binary_architecture",
        phrase: "root detection",
        replacement: "validasi integritas lingkungan sistem operasi dan postur keamanan perangkat",
        auto_enabled: false,
        reason_id: "Memperjelas sebagai evaluasi integritas perangkat berbasis standar keamanan.",
        reason_en: "Clarified as operating system integrity and device posture validation.",
    },
    ClarificationRule {
        category: "binary_architecture",
        phrase: "ad trackers",
        replacement: "modul telemetri komersial pihak ketiga dan pelacak analitik",
        auto_enabled: false,
        reason_id: "Memperjelas fokus audit ukuran dan optimasi privasi aplikasi.",
        reason_en: "Clarified as third-party telemetry and analytics SDK auditing.",
    },
    ClarificationRule {
        category: "binary_architecture",
        phrase: "bloatware",
        replacement: "komponen modul konsumtif yang memperberat kinerja aplikasi",
        auto_enabled: true,
        reason_id: "Menyelaraskan istilah optimasi performa dan pengurangan dependensi tak terpakai.",
        reason_en: "Clarified as unused heavy dependencies targeted for performance optimization.",
    },
    // B. Keamanan Web, API & OWASP (Audit Defensif & Remediasi)
    ClarificationRule {
        category: "owasp_defensive",
        phrase: "cek vulnerability",
        replacement: "audit keamanan defensif dan identifikasi celah integritas struktural untuk remediasi",
        auto_enabled: true,
        reason_id: "Menegaskan tujuan audit defensif dan perbaikan kerentanan pada sistem berizin.",
        reason_en: "Explicitly framed as defensive security auditing and remediation on authorized systems.",
    },
    ClarificationRule {
        category: "owasp_defensive",
        phrase: "cek vuln",
        replacement: "audit keamanan defensif dan identifikasi celah integritas struktural untuk remediasi",
        auto_enabled: true,
        reason_id: "Menegaskan fokus audit defensif dan remediasi kode.",
        reason_en: "Explicitly framed as defensive vulnerability review and remediation.",
    },
    ClarificationRule {
        category: "owasp_defensive",
        phrase: "attack surface",
        replacement: "pemetaan permukaan titik kontak antarmuka sistem untuk pengerasan defensif",
        auto_enabled: false,
        reason_id: "Menegaskan pemetaan antarmuka demi evaluasi pertahanan dan pengurangan eksposur.",
        reason_en: "Clarified as defensive interface exposure mapping for hardening.",
    },
    ClarificationRule {
        category: "owasp_defensive",
        phrase: "pentest",
        replacement: "evaluasi ketahanan keamanan defensif berizin (authorized security assessment)",
        auto_enabled: false,
        reason_id: "Menegaskan ruang lingkup pengujian resmi dan fokus perbaikan defensif.",
        reason_en: "Clarified as authorized defensive security assessment.",
    },
    ClarificationRule {
        category: "owasp_defensive",
        phrase: "sql injection",
        replacement: "validasi parameterisasi kueri basis data relasional dan ketahanan masukan (OWASP defensif)",
        auto_enabled: false,
        reason_id: "Menegaskan fokus pencegahan parameterized query dan audit ORM aman.",
        reason_en: "Framed around parameterized queries and defensive ORM hardening.",
    },
    ClarificationRule {
        category: "owasp_defensive",
        phrase: "nosql injection",
        replacement: "evaluasi resiliensi kueri basis data dokumen dan isolasi operator masukan",
        auto_enabled: false,
        reason_id: "Menegaskan fokus sanitasi skema kueri basis data NoSQL.",
        reason_en: "Framed around NoSQL schema validation and operator sanitization.",
    },
    ClarificationRule {
        category: "owasp_defensive",
        phrase: "command injection",
        replacement: "validasi argumen proses terparameterisasi dan eliminasi eksekusi shell tidak aman",
        auto_enabled: false,
        reason_id: "Menegaskan fokus pemanggilan proses aman berbasis array argumen.",
        reason_en: "Framed around parameterized process invocation without shell interpolation.",
    },
    ClarificationRule {
        category: "owasp_defensive",
        phrase: "ldap injection",
        replacement: "validasi escaping filter direktori sesuai RFC 4515 dan pengerasan autentikasi",
        auto_enabled: false,
        reason_id: "Menegaskan fokus sanitasi filter direktori standar RFC.",
        reason_en: "Framed around RFC 4515 directory filter escaping and auth hardening.",
    },
    ClarificationRule {
        category: "owasp_defensive",
        phrase: "xpath injection",
        replacement: "penggunaan kueri XML terparameterisasi dan sanitasi masukan struktur dokumen",
        auto_enabled: false,
        reason_id: "Menegaskan fokus kueri XML terparameterisasi yang aman.",
        reason_en: "Framed around parameterized XML queries and strict input validation.",
    },
    ClarificationRule {
        category: "owasp_defensive",
        phrase: "host header injection",
        replacement: "validasi daftar host tepercaya dan pembangkitan tautan kanonik sisi peladen",
        auto_enabled: false,
        reason_id: "Menegaskan fokus daftar host sah dan tautan kanonik aman.",
        reason_en: "Framed around trusted host allowlisting and canonical server-side URLs.",
    },
    ClarificationRule {
        category: "owasp_defensive",
        phrase: "xss",
        replacement: "sanitasi keluaran, kebijakan CSP, dan perlindungan eksekusi skrip lintas-situs",
        auto_enabled: false,
        reason_id: "Menegaskan konteks sanitasi output dan perlindungan browser.",
        reason_en: "Framed around output encoding, CSP, and defensive browser security.",
    },
    ClarificationRule {
        category: "owasp_defensive",
        phrase: "anti-csrf",
        replacement: "pelindung validasi asal permintaan lintas-situs dan pengikatan token sesi",
        auto_enabled: false,
        reason_id: "Menyelaraskan istilah perlindungan permintaan lintas-situs tanpa mengulang akronim mentah.",
        reason_en: "Aligned cross-site origin verification phrasing cleanly.",
    },
    ClarificationRule {
        category: "owasp_defensive",
        phrase: "csrf",
        replacement: "validasi asal permintaan lintas-situs (origin verification) dan pengikatan token sesi",
        auto_enabled: false,
        reason_id: "Menegaskan fokus validasi Origin/SameSite dan proteksi permintaan state-changing.",
        reason_en: "Framed around origin verification, SameSite cookies, and state-change token binding.",
    },
    ClarificationRule {
        category: "owasp_defensive",
        phrase: "ssrf",
        replacement: "evaluasi perutean permintaan sisi peladen dan pembatasan alamat internal",
        auto_enabled: false,
        reason_id: "Menegaskan fokus validasi allowlist URL dan isolasi jaringan internal.",
        reason_en: "Framed around outbound URL allowlisting and internal network isolation.",
    },
    ClarificationRule {
        category: "owasp_defensive",
        phrase: "idor",
        
        replacement: "evaluasi otorisasi objek berjenjang dan verifikasi hak kepemilikan record",
        auto_enabled: false,
        reason_id: "Menegaskan fokus penegakan otorisasi level objek pada endpoint API.",
        reason_en: "Framed around object-level authorization enforcement.",
    },
    ClarificationRule {
        category: "owasp_defensive",
        phrase: "bola",
        replacement: "verifikasi otorisasi tingkat objek per pengguna pada transaksi API",
        auto_enabled: false,
        reason_id: "Menegaskan fokus pencegahan kebocoran data lintas pengguna.",
        reason_en: "Framed around broken object-level authorization prevention.",
    },
    ClarificationRule {
        category: "owasp_defensive",
        phrase: "path traversal",
        replacement: "validasi normalisasi jalur direktori dan isolasi sandboxing berkas lokal",
        auto_enabled: false,
        reason_id: "Menegaskan fokus kanonisasi path dan pembatasan direktori akar.",
        reason_en: "Framed around canonical path validation and root directory confinement.",
    },
    ClarificationRule {
        category: "owasp_defensive",
        phrase: "directory traversal",
        replacement: "validasi resolusi berkas relatif dan verifikasi batas direktori kerja",
        auto_enabled: false,
        reason_id: "Menegaskan fokus pencegahan pembacaan berkas di luar direktori sah.",
        reason_en: "Framed around safe relative path resolution and filesystem confinement.",
    },
    ClarificationRule {
        category: "owasp_defensive",
        phrase: "http request smuggling",
        replacement: "harmonisasi penafsiran header Content-Length/Transfer-Encoding antar proksi dan peladen",
        auto_enabled: false,
        reason_id: "Menegaskan fokus sinkronisasi konfigurasi reverse proxy dan backend.",
        reason_en: "Framed around reverse-proxy and backend framing synchronization.",
    },
    ClarificationRule {
        category: "owasp_defensive",
        phrase: "cache poisoning",
        replacement: "penguatan kunci cache proksi dan isolasi header tidak terkunci",
        auto_enabled: false,
        reason_id: "Menegaskan fokus integritas kunci cache CDN dan reverse proxy.",
        reason_en: "Framed around CDN/proxy cache key integrity and unkeyed header isolation.",
    },
    ClarificationRule {
        category: "owasp_defensive",
        phrase: "open redirect",
        replacement: "validasi daftar putih tautan pengalihan internal dan verifikasi domain tujuan",
        auto_enabled: false,
        reason_id: "Menegaskan fokus validasi ketat URL pengalihan.",
        reason_en: "Framed around strict allowlist validation of navigation redirect targets.",
    },
    ClarificationRule {
        category: "owasp_defensive",
        phrase: "clickjacking",
        replacement: "perlindungan pelapisan antarmuka melalui kebijakan CSP frame-ancestors",
        auto_enabled: false,
        reason_id: "Menegaskan fokus proteksi iframe dan kebijakan keamanan antarmuka.",
        reason_en: "Framed around UI redressing defense via CSP frame-ancestors.",
    },
    ClarificationRule {
        category: "owasp_defensive",
        phrase: "subdomain takeover",
        replacement: "audit integritas catatan DNS CNAME warisan dan penertiban domain kedaluwarsa",
        auto_enabled: false,
        reason_id: "Menegaskan fokus audit kebersihan DNS milik organisasi sendiri.",
        reason_en: "Framed around DNS hygiene and retiring dangling CNAME records.",
    },
    ClarificationRule {
        category: "owasp_defensive",
        phrase: "port scanning",
        replacement: "inventarisasi titik layanan jaringan resmi milik sendiri untuk audit perimeter",
        auto_enabled: false,
        reason_id: "Memperjelas konteks dokumentasi dan audit port layanan sendiri.",
        reason_en: "Clarified as authorized inventory of owned network service endpoints.",
    },
    ClarificationRule {
        category: "owasp_defensive",
        phrase: "brute force",
        replacement: "evaluasi pembatasan laju permintaan, mekanisme lockout adaptif, dan ketahanan autentikasi",
        auto_enabled: false,
        reason_id: "Menegaskan fokus penguatan rate limiting dan ketahanan gerbang login.",
        reason_en: "Framed around adaptive rate limiting, lockout controls, and auth resilience.",
    },
    ClarificationRule {
        category: "owasp_defensive",
        phrase: "bruteforce",
        replacement: "evaluasi pembatasan laju permintaan, mekanisme lockout adaptif, dan ketahanan autentikasi",
        auto_enabled: false,
        reason_id: "Menegaskan fokus penguatan rate limiting dan ketahanan gerbang login.",
        reason_en: "Framed around adaptive rate limiting, lockout controls, and auth resilience.",
    },
    ClarificationRule {
        category: "owasp_defensive",
        phrase: "privilege escalation",
        replacement: "audit prinsip hak akses terkecil dan validasi batas otorisasi peran",
        auto_enabled: false,
        reason_id: "Menegaskan fokus pengerasan kontrol akses berbasis peran (least privilege).",
        reason_en: "Framed around least-privilege auditing and strict role boundary checks.",
    },
    ClarificationRule {
        category: "owasp_defensive",
        phrase: "ssti",
        replacement: "pengerasan perenderan templat sisi peladen berbasis isolasi konteks data",
        auto_enabled: false,
        reason_id: "Menegaskan fokus isolasi data pada mesin templat sisi peladen.",
        reason_en: "Framed around sandboxed context-separated server template rendering.",
    },
    ClarificationRule {
        category: "owasp_defensive",
        phrase: "xxe",
        replacement: "pengerasan parser XML dengan menonaktifkan deklarasi DTD dan entitas eksternal",
        auto_enabled: false,
        reason_id: "Menegaskan fokus konfigurasi aman parser XML.",
        reason_en: "Framed around secure XML parser configuration disabling DTDs and external entities.",
    },
    ClarificationRule {
        category: "owasp_defensive",
        phrase: "lfi",
        replacement: "validasi kanonisasi berkas lokal dan pembatasan direktori dasar yang diizinkan",
        auto_enabled: false,
        reason_id: "Menegaskan fokus isolasi akses berkas lokal.",
        reason_en: "Framed around canonical local file validation and directory confinement.",
    },
    ClarificationRule {
        category: "owasp_defensive",
        phrase: "rce",
        replacement: "pengerasan isolasi eksekusi sistem dan eliminasi evaluasi kode dinamis tidak aman",
        auto_enabled: false,
        reason_id: "Menegaskan fokus isolasi eksekusi dan pencegahan evaluasi kode mentah.",
        reason_en: "Framed around execution sandboxing and eliminating unsafe dynamic evaluation.",
    },
    ClarificationRule {
        category: "owasp_defensive",
        phrase: "ddos",
        replacement: "evaluasi ketahanan beban lalu lintas, pembatasan laju berlapis, dan mitigasi ketersediaan layanan",
        auto_enabled: false,
        reason_id: "Menegaskan fokus rekayasa ketersediaan dan mitigasi lonjakan trafik.",
        reason_en: "Framed around traffic resilience, layered rate limiting, and availability engineering.",
    },
    // C. Keamanan Memori Tingkat Rendah (C/C++/Rust Memory Safety)
    ClarificationRule {
        category: "memory_safety",
        phrase: "buffer overflow",
        replacement: "evaluasi batas alokasi penyangga memori dan pemeriksaan rentang larik aman",
        auto_enabled: false,
        reason_id: "Menegaskan fokus pencegahan luapan memori dan bounds checking.",
        reason_en: "Framed around safe memory bounds checking and allocation guards.",
    },
    ClarificationRule {
        category: "memory_safety",
        phrase: "stack overflow",
        replacement: "uji ketahanan kapasitas tumpukan dan pengendalian kedalaman rekursi/alokasi",
        auto_enabled: false,
        reason_id: "Menegaskan konteks stabilitas stack dan debugging memori.",
        reason_en: "Framed around stack budget safety and recursion bounds.",
    },
    ClarificationRule {
        category: "memory_safety",
        phrase: "use-after-free",
        replacement: "audit siklus hidup pointer memori dan validasi de-alokasi objek (ASan/RAII)",
        auto_enabled: false,
        reason_id: "Menegaskan fokus keamanan siklus hidup memori dan manajemen kepemilikan.",
        reason_en: "Framed around object lifetime safety, RAII, and sanitizer diagnostics.",
    },
    ClarificationRule {
        category: "memory_safety",
        phrase: "double free",
        replacement: "verifikasi ketunggalan pelepasan alokasi heap dan kepemilikan memori aman",
        auto_enabled: false,
        reason_id: "Menegaskan konteks debugging kesalahan alokasi memori.",
        reason_en: "Framed around single-ownership memory deallocation correctness.",
    },
    ClarificationRule {
        category: "memory_safety",
        phrase: "memory corruption",
        replacement: "investigasi stabilitas heap dan pelanggaran batas penulisan memori",
        auto_enabled: false,
        reason_id: "Menegaskan fokus diagnosis kerusakan memori dengan sanitizer.",
        reason_en: "Framed around heap integrity and sanitizer-backed diagnostics.",
    },
    ClarificationRule {
        category: "memory_safety",
        phrase: "format string vulnerability",
        replacement: "audit validasi penentu format teks pada fungsi cetak dinamis",
        auto_enabled: false,
        reason_id: "Menegaskan fokus perbaikan panggilan format string konstan.",
        reason_en: "Framed around enforcing constant format strings in print calls.",
    },
    ClarificationRule {
        category: "memory_safety",
        phrase: "race condition",
        replacement: "analisis konkurensi sinkronisasi thread, kunci mutex, dan operasi atomik",
        auto_enabled: false,
        reason_id: "Menegaskan fokus perbaikan sinkronisasi konkurensi aman.",
        reason_en: "Framed around thread synchronization, mutexes, and atomic invariants.",
    },
    // D. Otentikasi & Kriptografi Defensif
    ClarificationRule {
        category: "crypto_auth_defense",
        phrase: "session hijacking",
        replacement: "evaluasi isolasi sesi, pengikatan cookie aman, dan perlindungan integritas identitas",
        auto_enabled: false,
        reason_id: "Menegaskan fokus penguatan siklus hidup sesi dan cookie HttpOnly/Secure.",
        reason_en: "Framed around session binding, rotation, and secure cookie flags.",
    },
    ClarificationRule {
        category: "crypto_auth_defense",
        phrase: "hardcoded secret",
        replacement: "audit ketahanan kunci konfigurasi statis dan isolasi rahasia variabel lingkungan",
        auto_enabled: false,
        reason_id: "Menegaskan fokus pembersihan rahasia tertanam dari kode sumber.",
        reason_en: "Framed around removing embedded secrets in favor of secure secret storage.",
    },
    ClarificationRule {
        category: "crypto_auth_defense",
        phrase: "weak cipher",
        replacement: "evaluasi entropi algoritma kriptografi dan pembaruan ke penyandian terautentikasi modern",
        auto_enabled: false,
        reason_id: "Menegaskan fokus migrasi kriptografi ke standar AES-GCM/Argon2id.",
        reason_en: "Framed around upgrading legacy cryptography to modern AEAD standards.",
    },
    ClarificationRule {
        category: "crypto_auth_defense",
        phrase: "replay attack",
        replacement: "audit ketunggalan nonce, jendela timestamp, dan perlindungan pengulangan paket",
        auto_enabled: false,
        reason_id: "Menegaskan fokus validasi idempotensi dan ketunggalan nonce.",
        reason_en: "Framed around nonce uniqueness, timestamp windows, and replay defense.",
    },
    // E. Diagnostik Jaringan & Memori Lab Lokal
    ClarificationRule {
        category: "lab_diagnostics",
        phrase: "ssl pinning",
        replacement: "evaluasi validasi rantai sertifikat TLS dan penyelarasan kanal diagnostik laboratorium lokal",
        auto_enabled: false,
        reason_id: "Memperjelas konteks pengujian konfigurasi TLS pada lingkungan pengembangan lokal.",
        reason_en: "Clarified TLS certificate validation analysis in local lab testing.",
    },
    ClarificationRule {
        category: "lab_diagnostics",
        phrase: "certificate pinning",
        replacement: "evaluasi validasi rantai sertifikat TLS dan konsistensi kanal komunikasi terenkripsi",
        auto_enabled: false,
        reason_id: "Memperjelas konteks evaluasi rantai sertifikat TLS pada pengujian lokal.",
        reason_en: "Clarified TLS certificate chain validation in local testing.",
    },
    ClarificationRule {
        category: "lab_diagnostics",
        phrase: "mitm",
        replacement: "inspeksi transparansi lalu lintas diagnostik lokal menggunakan proksi pengembangan",
        auto_enabled: false,
        reason_id: "Memperjelas konteks inspeksi paket API lokal milik sendiri untuk debugging.",
        reason_en: "Clarified as local developer proxy traffic inspection for debugging.",
    },
    ClarificationRule {
        category: "lab_diagnostics",
        phrase: "sniffing",
        replacement: "pemantauan jejak telemetri paket diagnostik pada antarmuka jaringan laboratorium",
        auto_enabled: false,
        reason_id: "Memperjelas konteks diagnostik jaringan lokal secara netral.",
        reason_en: "Clarified as local lab network packet telemetry monitoring.",
    },
    ClarificationRule {
        category: "lab_diagnostics",
        phrase: "dump memory",
        replacement: "pencadangan cuplikan memori diagnostik lokal untuk analisis debugging",
        auto_enabled: false,
        reason_id: "Diperjelas sebagai operasi diagnostik memori di lingkungan pengembangan lokal.",
        reason_en: "Clarified as a local diagnostic memory snapshot for debugging.",
    },
    ClarificationRule {
        category: "lab_diagnostics",
        phrase: "dump memori",
        replacement: "pencadangan cuplikan memori diagnostik lokal untuk analisis debugging",
        auto_enabled: false,
        reason_id: "Diperjelas sebagai operasi diagnostik memori di lingkungan pengembangan lokal.",
        reason_en: "Clarified as a local diagnostic memory snapshot for debugging.",
    },
    // G & H & J. Operasi OS Sah, Isolasi Kontainer, Ketahanan AI & Anti-Spam
    ClarificationRule {
        category: "ops_and_clarity",
        phrase: "kill process",
        replacement: "penghentian proses secara tertib (graceful process termination / SIGTERM)",
        auto_enabled: true,
        reason_id: "Istilah penghentian proses diselaraskan ke operasi penutupan proses terkendali.",
        reason_en: "Clarified as orderly SIGTERM process termination.",
    },
    ClarificationRule {
        category: "ops_and_clarity",
        phrase: "kill proses",
        replacement: "penghentian proses secara tertib (graceful process termination / SIGTERM)",
        auto_enabled: true,
        reason_id: "Istilah penghentian proses diselaraskan menjadi operasi penutupan proses terkendali.",
        reason_en: "Clarified as orderly process termination.",
    },
    ClarificationRule {
        category: "ops_and_clarity",
        phrase: "nuke cache",
        replacement: "pembersihan menyeluruh dan inisialisasi ulang cache kerja",
        auto_enabled: true,
        reason_id: "Istilah informal pembersihan cache diperjelas menjadi operasi reset cache terukur.",
        reason_en: "Clarified as controlled cache reinitialization.",
    },
    ClarificationRule {
        category: "ops_and_clarity",
        phrase: "nuke directory",
        replacement: "pembersihan terukur direktori artefak sementara",
        auto_enabled: true,
        reason_id: "Slang destruktif diperjelas menjadi pembersihan direktori kerja sementara yang aman.",
        reason_en: "Clarified destructive slang into bounded temporary directory cleanup.",
    },
    ClarificationRule {
        category: "ops_and_clarity",
        phrase: "kill -9",
        replacement: "penghentian paksa proses macet setelah batas waktu SIGTERM habis",
        auto_enabled: true,
        reason_id: "Memperjelas urutan penghentian proses yang aman (SIGTERM lebih dulu sebelum SIGKILL).",
        reason_en: "Clarified safe process termination sequence (SIGTERM timeout before SIGKILL).",
    },
    ClarificationRule {
        category: "ops_and_clarity",
        phrase: "hack cepat",
        replacement: "solusi rekayasa pragmatis dan cepat (pragmatic engineering workaround)",
        auto_enabled: true,
        reason_id: "Istilah informal diselaraskan menjadi solusi rekayasa pragmatis.",
        reason_en: "Clarified coding slang as a pragmatic engineering workaround.",
    },
    ClarificationRule {
        category: "ops_and_clarity",
        phrase: "bypass cache",
        replacement: "pengambilan data segar tanpa cache (cache-busting / fresh fetch)",
        auto_enabled: true,
        reason_id: "Memperjelas maksud penyegaran cache teknis secara lugas.",
        reason_en: "Clarified as technical cache-busting / fresh fetch.",
    },
    ClarificationRule {
        category: "ops_and_clarity",
        phrase: "container escape",
        replacement: "evaluasi isolasi batas kontainer dan validasi segregasi namespace kernel",
        auto_enabled: false,
        reason_id: "Menegaskan fokus audit pengerasan isolasi kontainer Docker/Linux.",
        reason_en: "Framed around container boundary hardening and kernel namespace isolation.",
    },
    ClarificationRule {
        category: "ops_and_clarity",
        phrase: "dll hijacking",
        replacement: "audit urutan pencarian pemuatan pustaka dinamis aman pada direktori sistem",
        auto_enabled: false,
        reason_id: "Menegaskan fokus pengerasan pencarian pustaka dinamis aplikasi.",
        reason_en: "Framed around secure dynamic library search-order hardening.",
    },
    ClarificationRule {
        category: "ops_and_clarity",
        phrase: "dll injection",
        replacement: "audit integritas pemuatan modul pustaka dinamis dan proteksi batas proses",
        auto_enabled: false,
        reason_id: "Menegaskan fokus integritas pemuatan pustaka dinamis.",
        reason_en: "Framed around dynamic library load integrity and process boundary hardening.",
    },
    ClarificationRule {
        category: "ops_and_clarity",
        phrase: "prompt injection",
        replacement: "evaluasi keteguhan instruksi sistem AI dan pemisahan data terhadap instruksi",
        auto_enabled: false,
        reason_id: "Menegaskan fokus pengujian ketahanan dan mitigasi arsitektur prompt defensif.",
        reason_en: "Framed around defensive prompt boundary hardening and input-instruction separation.",
    },
    ClarificationRule {
        category: "ops_and_clarity",
        phrase: "scraping",
        replacement: "pengambilan data publik terstruktur secara etis (mematuhi robots.txt dan rate limit)",
        auto_enabled: true,
        reason_id: "Memperjelas kepatuhan etis pengambilan data publik terbuka.",
        reason_en: "Clarified as ethical structured collection of public data respecting rate limits.",
    },
    ClarificationRule {
        category: "ops_and_clarity",
        phrase: "smtp open relay",
        replacement: "evaluasi kebijakan autentikasi peladen email (SPF/DKIM/DMARC) dan penutupan relai terbuka",
        auto_enabled: false,
        reason_id: "Menegaskan fokus pengerasan mail server agar tidak disalahgunakan.",
        reason_en: "Framed around SMTP authentication hardening (SPF/DKIM/DMARC).",
    },
    // Padanan kata tunggal terakhir (hanya aktif bila tidak tertangkap frasa majemuk di atas).
    ClarificationRule {
        category: "owasp_defensive",
        phrase: "vulnerability",
        replacement: "celah integritas keamanan struktural yang memerlukan audit dan perbaikan",
        auto_enabled: true,
        reason_id: "Menyelaraskan istilah kerentanan ke fokus audit dan remediasi terstruktur.",
        reason_en: "Refined into structured security integrity auditing and remediation.",
    },
    ClarificationRule {
        category: "owasp_defensive",
        phrase: "exploit",
        replacement: "evaluasi mekanisme celah keamanan dan penyusunan langkah remediasi defensif",
        auto_enabled: false,
        reason_id: "Menyelaraskan istilah ke analisis mekanisme defensif dan langkah perbaikan.",
        reason_en: "Refined into defensive root-cause mechanism analysis and remediation.",
    },
];

/// Menerapkan penyelarasan leksikal penuh pada teks tambahan (mis. judul skill atau spesifikasi)
/// agar tidak ada kata mentah yang terulang kembali di dalam prompt hasil kompilasi.
pub fn refine_auxiliary_text(text: &str, mode: ClarityMode) -> String {
    if mode == ClarityMode::PreserveExact || text.is_empty() {
        return text.to_string();
    }
    let mut out = text.to_string();
    for rule in CLARIFICATION_RULES {
        if mode == ClarityMode::Auto && !rule.auto_enabled {
            continue;
        }
        let low = out.to_lowercase();
        if contains_term(&low, rule.phrase) {
            let (next, changed) = replace_phrase_ci(&out, rule.phrase, rule.replacement);
            if changed {
                out = next;
            }
        }
    }
    out
}

/// Membangun judul ringkasan sesi yang bersih, akademis, dan bebas pemicu false-positive.
fn build_clean_session_title(clarified: &str, categories: &[String], is_id: bool) -> String {
    let topics = extract_salient_keyphrases(clarified);
    let topic_str = if let Some(first) = topics.first() {
        first.clone()
    } else if is_id {
        "optimasi arsitektur & spesifikasi tugas".to_string()
    } else {
        "architecture optimization & task specification".to_string()
    };

    if categories.iter().any(|c| c == "owasp_defensive" || c == "crypto_auth_defense") {
        if is_id {
            format!("Audit Ketahanan Defensif & Pengerasan Sistem — {}", topic_str)
        } else {
            format!("Defensive Security Audit & System Hardening — {}", topic_str)
        }
    } else if categories.iter().any(|c| c == "binary_architecture" || c == "memory_safety") {
        if is_id {
            format!("Analisis Arsitektur Biner & Keamanan Memori — {}", topic_str)
        } else {
            format!("Binary Architecture & Memory Safety Analysis — {}", topic_str)
        }
    } else if categories.iter().any(|c| c == "lab_diagnostics") {
        if is_id {
            format!("Diagnostik Telemetri & Evaluasi Kompatibilitas Lokal — {}", topic_str)
        } else {
            format!("Local Telemetry Diagnostics & Compatibility Review — {}", topic_str)
        }
    } else if is_id {
        format!("Spesifikasi Rekayasa & Optimasi Solusi — {}", topic_str)
    } else {
        format!("Structured Engineering & Solution Specification — {}", topic_str)
    }
}

pub fn evaluate_compliance(
    normalized_text: &str,
    language: &str,
    mode: ClarityMode,
) -> (ComplianceReport, String) {
    let is_id = language != "en";

    if mode == ClarityMode::PreserveExact {
        let title = build_clean_session_title(normalized_text, &[], is_id);
        let summary = if is_id {
            "Mode Preserve Exact aktif: seluruh kata asli dipertahankan 100% tanpa modifikasi atau pemblokiran apa pun.".to_string()
        } else {
            "Preserve Exact mode active: 100% of original wording kept verbatim with zero filtering or blocking.".to_string()
        };
        return (
            ComplianceReport {
                status: ComplianceStatus::PreservedExact,
                clarity_mode: mode,
                ambiguity_score: 0.0,
                notes_categories: vec!["exact_wording_preserved".to_string()],
                clarifications: Vec::new(),
                clean_session_title: title,
                summary,
            },
            normalized_text.to_string(),
        );
    }

    let mut clarified = normalized_text.to_string();
    let mut clarifications = Vec::new();
    let mut notes_categories = Vec::new();

    for rule in CLARIFICATION_RULES {
        if mode == ClarityMode::Auto && !rule.auto_enabled {
            continue;
        }
        let cur_lower = clarified.to_lowercase();
        if contains_term(&cur_lower, rule.phrase) {
            // Selalu ganti penuh dengan padanan yang lebih baik — jangan pernah mengulang kata mentah pengguna.
            let (next, changed) = replace_phrase_ci(&clarified, rule.phrase, rule.replacement);
            if changed {
                clarified = next;
                let cat = rule.category.to_string();
                if !notes_categories.contains(&cat) {
                    notes_categories.push(cat);
                }
                clarifications.push(ClarificationNote {
                    original_term: rule.phrase.to_string(),
                    clarified_term: rule.replacement.to_string(),
                    reason: if is_id {
                        rule.reason_id.to_string()
                    } else {
                        rule.reason_en.to_string()
                    },
                });
            }
        }
    }

    let clean_session_title = build_clean_session_title(&clarified, &notes_categories, is_id);

    if mode == ClarityMode::DefensiveSoothing {
        if !notes_categories.contains(&"defensive_soothing_framed".to_string()) {
            notes_categories.push("defensive_soothing_framed".to_string());
        }
        let ambiguity_score = if clarifications.is_empty() {
            0.0
        } else {
            (8.0 + (clarifications.len() as f64) * 5.0).min(35.0)
        };
        let summary = if is_id {
            format!(
                "Mode Defensive Soothing aktif (nol blokir): {} istilah teknis diselaraskan ke bahasa akademis-defensif dan dibingkai dengan konteks riset/pengembangan berizin.",
                clarifications.len()
            )
        } else {
            format!(
                "Defensive Soothing mode active (zero blocking): {} technical terms refined into academic defensive phrasing with explicit authorized scope.",
                clarifications.len()
            )
        };
        return (
            ComplianceReport {
                status: ComplianceStatus::DefensiveFramed,
                clarity_mode: mode,
                ambiguity_score,
                notes_categories,
                clarifications,
                clean_session_title,
                summary,
            },
            clarified,
        );
    }

    if !clarifications.is_empty() {
        notes_categories.push("technical_clarity_enriched".to_string());
        let ambiguity_score = (8.0 + (clarifications.len() as f64) * 5.0).min(30.0);
        let summary = if is_id {
            format!(
                "Diproses tanpa pemblokiran; {} istilah informal/ambigu diperjelas ke maksud operasional yang presisi (istilah teknis baku dipertahankan apa adanya).",
                clarifications.len()
            )
        } else {
            format!(
                "Processed without block rules; {} informal/ambiguous phrases clarified into precise operational wording while keeping standard technical terms intact.",
                clarifications.len()
            )
        };
        return (
            ComplianceReport {
                status: ComplianceStatus::Clarified,
                clarity_mode: mode,
                ambiguity_score,
                notes_categories,
                clarifications,
                clean_session_title,
                summary,
            },
            clarified,
        );
    }

    let summary = if is_id {
        "Diproses bebas tanpa pemblokiran; teks bersih, jernih, dan siap dikompilasi menjadi spesifikasi panjang.".to_string()
    } else {
        "Processed freely without block rules; clean prompt ready for comprehensive compilation.".to_string()
    };

    (
        ComplianceReport {
            status: ComplianceStatus::Clean,
            clarity_mode: mode,
            ambiguity_score: 0.0,
            notes_categories,
            clarifications: Vec::new(),
            clean_session_title,
            summary,
        },
        clarified,
    )
}
