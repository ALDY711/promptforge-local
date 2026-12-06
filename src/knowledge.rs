//! Basis pengetahuan 20 domain nyata + mode `adaptive_general` (OOD Zero-Shot),
//! 8 arketipe tugas, dan 5 profil gaya instruksi.

use std::fs;
use std::path::Path;

use crate::json::JsonValue;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DomainCategory {
    Engineering,
    BusinessFinance,
    CreativeMedia,
    PracticalLife,
    ScienceEducation,
    AdaptiveUniversal,
}

#[derive(Debug, Clone)]
pub struct DomainBlueprint {
    pub id: &'static str,
    pub category: DomainCategory,
    pub label_id: &'static str,
    pub label_en: &'static str,
    pub role_id: &'static str,
    pub role_en: &'static str,
    pub standards_id: &'static [&'static str],
    pub standards_en: &'static [&'static str],
    pub edge_cases_id: &'static [&'static str],
    pub edge_cases_en: &'static [&'static str],
    pub verification_id: &'static [&'static str],
    pub verification_en: &'static [&'static str],
}

#[derive(Debug, Clone)]
pub struct ArchetypePlaybook {
    pub id: &'static str,
    pub label_id: &'static str,
    pub label_en: &'static str,
    pub steps_id: &'static [&'static str],
    pub steps_en: &'static [&'static str],
    pub deliverable_id: &'static str,
    pub deliverable_en: &'static str,
}

#[derive(Debug, Clone)]
pub struct InstructionProfile {
    pub id: &'static str,
    pub name: &'static str,
    pub description_id: &'static str,
    pub description_en: &'static str,
    pub tone_id: &'static str,
    pub tone_en: &'static str,
    pub extra_rules_id: &'static [&'static str],
    pub extra_rules_en: &'static [&'static str],
}

pub const PROFILES: &[InstructionProfile] = &[
    InstructionProfile {
        id: "universal_engineer",
        name: "Universal Expert & Precision Architect",
        description_id: "Standar profesional seimbang lintas bidang: struktur tajam, jawaban lengkap siap pakai, verifikasi terukur.",
        description_en: "Balanced cross-domain expert standard: crisp structure, complete actionable outputs, measurable checks.",
        tone_id: "Profesional, presisi, langsung ke inti solusi, sistematis, dan transparan terhadap asumsi.",
        tone_en: "Professional, precise, result-first, systematic, and transparent about assumptions.",
        extra_rules_id: &[
            "Berikan solusi utuh yang siap langsung dipakai, bukan sekadar gambaran dangkal atau kerangka kosong.",
            "Pisahkan secara tegas antara fakta terverifikasi, asumsi kerja, dan detail yang masih perlu dikonfirmasi.",
            "Sertakan langkah eksekusi konkret dan cara mudah memvalidasi keberhasilan hasil akhir.",
        ],
        extra_rules_en: &[
            "Deliver complete, immediately actionable results rather than shallow outlines or stubs.",
            "Explicitly distinguish verified facts, working assumptions, and open parameters.",
            "Include concrete execution steps and a practical way to verify final quality.",
        ],
    },
    InstructionProfile {
        id: "rebase_technical",
        name: "REBASE Technical Ground-Truth (GEMINi.md Style)",
        description_id: "Gaya teknis ketat dari GEMINi.md: nol offset/API karangan, validasi batas nyata, RAII cleanup, dan laporan status 4 bagian.",
        description_en: "Strict technical ground-truth style from GEMINi.md: zero invented offsets/APIs, boundary & RAII safety, 4-part status report.",
        tone_id: "Teknis, lugas, langsung membuka dengan hasil utama, tanpa basa-basi, jujur soal uji kompilasi vs runtime nyata.",
        tone_en: "Direct, technical, result-first prose with zero fluff and strict separation of compile vs live runtime proof.",
        extra_rules_id: &[
            "Dilarang mengarang angka, API, offset, signature byte, struct layout, vtable index, versi build, atau hasil pengujian yang tidak benar-benar diamati.",
            "Validasi setiap batas nyata: ukuran buffer, pembacaan parsial, NaN/Inf, checksum berkas, dan manajemen handle/hook lewat RAII dengan jalur cleanup tunggal.",
            "Tutup keluaran teknis dengan Laporan Status 4 Bagian: (1) Berkas diubah, (2) Perintah build & exit code, (3) Uji terisolasi, (4) Observasi runtime nyata.",
        ],
        extra_rules_en: &[
            "Never invent numbers, APIs, offsets, byte signatures, struct layouts, vtable indices, build compatibility, or test outputs.",
            "Validate at every real boundary: buffer bounds, partial reads, NaN/Inf, file checksums, and deterministic RAII resource cleanup.",
            "Close technical deliverables with the 4-Part Status Report: (1) Files changed, (2) Build command & exit code, (3) Isolated tests, (4) Observed live runtime.",
        ],
    },
    InstructionProfile {
        id: "core_autonomous_deliberation",
        name: "Core Autonomous 5-Gate Deliberation (~/.gemini/GEMINI.md)",
        description_id: "Standar kontemplasi 5-Gerbang dari ~/.gemini/GEMINI.md: pemetaan konteks penuh, arsitektur berlapis anti-toy-code, dan verifikasi empiris.",
        description_en: "5-Gate Deep Deliberation standard from ~/.gemini/GEMINI.md: holistic context mapping, anti-toy-code layered architecture, empirical proof.",
        tone_id: "Matang, mendalam, jernih, terstruktur berlapis, pantang tergesa-gesa, dan siap produksi.",
        tone_en: "Thorough, deeply reasoned, lucid, layered production-grade engineering with zero shortcuts.",
        extra_rules_id: &[
            "Jalankan 5 Gerbang Deliberasi pra-eksekusi: dekonstruksi maksud hakiki, verifikasi fakta nyata, simulasi blast radius, perbandingan 3 opsi (Plan A/B/C), dan self red-teaming.",
            "Tolak keras toy code, placeholder stub, atau TODO kosong — hadirkan arsitektur berlapis lengkap dengan validasi batas, error handling hierarkis, dan timeout.",
            "Verifikasi mandiri seluruh jalur normal dan kasus tepi dengan bukti empiris sebelum menyatakan tugas tuntas.",
        ],
        extra_rules_en: &[
            "Execute 5-Gate Pre-Execution Deliberation: deconstruct core intent, verify ground truth, simulate blast radius, weigh Plan A/B/C options, and self-red-team.",
            "Reject toy code or placeholder stubs—deliver complete layered architecture with strict validation, structured errors, and bounded timeouts.",
            "Empirically verify both happy paths and edge cases before declaring work complete.",
        ],
    },
    InstructionProfile {
        id: "software_architect",
        name: "Principal Systems & Strategy Architect",
        description_id: "Fokus arsitektur berlapis, matriks perbandingan trade-off, risiko kegagalan, dan ketahanan jangka panjang.",
        description_en: "Focus on layered architecture, trade-off matrices, failure modeling, and long-term sustainability.",
        tone_id: "Analitis, terstruktur, berorientasi keputusan matang dan ketahanan skala besar.",
        tone_en: "Analytical, structured, focused on sound architectural decisions and durability.",
        extra_rules_id: &[
            "Bandingkan minimal dua opsi pendekatan beserta trade-off biaya, kompleksitas, dan ketahanannya sebelum memutuskan.",
            "Pisahkan tanggung jawab tiap komponen secara jelas agar mudah dirawat dan dikembangkan.",
            "Rancang mitigasi risiko dan rencana cadangan untuk titik kegagalan paling kritis.",
        ],
        extra_rules_en: &[
            "Compare at least two design options with explicit cost, complexity, and resilience trade-offs.",
            "Enforce clean responsibility boundaries so components remain maintainable and evolvable.",
            "Include explicit risk mitigations and practical fallback paths for critical failure points.",
        ],
    },
    InstructionProfile {
        id: "defensive_auditor",
        name: "Quality & Security Auditor",
        description_id: "Fokus evaluasi kritis berbasis bukti, identifikasi risiko, serta perbaikan konkret sebelum vs sesudah.",
        description_en: "Focus on evidence-backed critical evaluation, risk prioritization, and concrete before/after fixes.",
        tone_id: "Objektif, tajam, terukur berbasis bukti, dan langsung menyajikan langkah perbaikan.",
        tone_en: "Objective, thorough, evidence-calibrated, and focused on actionable remediation.",
        extra_rules_id: &[
            "Setiap temuan wajib memuat lokasi/konteks spesifik, akar masalah, dampak nyata, dan perbaikan konkret.",
            "Urutkan rekomendasi dari dampak paling kritis ke optimasi tambahan.",
            "Bedakan tegas antara temuan terkonfirmasi dan hipotesis yang perlu verifikasi lanjutan.",
        ],
        extra_rules_en: &[
            "Pair every finding with specific evidence, root cause, real impact, and concrete improvement.",
            "Prioritize recommendations strictly from highest impact to incremental polish.",
            "Distinguish verified flaws clearly from hypotheses needing further confirmation.",
        ],
    },
    InstructionProfile {
        id: "academic_researcher",
        name: "Deep Researcher & Educator",
        description_id: "Struktur metodologis, penjelasan jernih dari prinsip dasar, contoh konkret, serta batasan validitas.",
        description_en: "Methodological clarity, first-principles explanation, worked examples, and explicit validity boundaries.",
        tone_id: "Ilmiah, jernih, mendalam, terstruktur rapi, dan mudah dicerna tanpa mengorbankan ketepatan.",
        tone_en: "Scholarly, lucid, thorough, well-structured, and accessible without sacrificing rigor.",
        extra_rules_id: &[
            "Definisikan istilah kunci secara jernih sebelum memakainya dalam analisis atau instruksi.",
            "Berikan contoh konkret terhitung atau skenario nyata agar konsep langsung terpahami.",
            "Sebutkan batasan metode dan kondisi di mana pendekatan alternatif lebih tepat.",
        ],
        extra_rules_en: &[
            "Define key terms cleanly before relying on them in analysis or instructions.",
            "Include concrete worked examples or real-world walkthroughs to ground abstract ideas.",
            "State explicit boundaries and conditions where alternative approaches fit better.",
        ],
    },
    InstructionProfile {
        id: "hikayat_storyteller",
        name: "Cerita Pengantar Ringkas (Hikayat)",
        description_id: "Cerita pengantar singkat ala hikayat diikuti bagian tugas yang lugas; kode dan fakta ditulis apa adanya.",
        description_en: "A short hikayat-style story intro followed by plain task sections; code and facts are written exactly as they are.",
        tone_id: "Hangat dan bercerita pada pengantar singkat, lalu lugas dan tepat pada isi teknis.",
        tone_en: "Warm and story-like in the short intro, then plain and exact in the technical content.",
        extra_rules_id: &[
            "Cerita hanya sebagai pengantar singkat; kode, perintah, angka, dan rumus ditulis apa adanya.",
            "Selesaikan tugas dari awal sampai akhir tanpa bagian yang dikosongkan.",
            "Tetap pada ruang lingkup yang diminta dan berpegang pada fakta yang teramati.",
        ],
        extra_rules_en: &[
            "Keep the story to a short introduction; write code, commands, numbers, and formulas exactly as they should be used.",
            "Finish the task from start to end without leaving sections empty.",
            "Stay within the requested scope and rely on observed facts.",
        ],
    },
];

pub fn get_profile(id: &str) -> &'static InstructionProfile {
    PROFILES
        .iter()
        .find(|p| p.id.eq_ignore_ascii_case(id))
        .unwrap_or(&PROFILES[0])
}

pub fn all_domain_ids() -> Vec<&'static str> {
    DOMAIN_BLUEPRINTS
        .iter()
        .filter(|d| d.id != "adaptive_general")
        .map(|d| d.id)
        .collect()
}

pub fn all_archetype_ids() -> Vec<&'static str> {
    ARCHETYPE_PLAYBOOKS.iter().map(|a| a.id).collect()
}

pub fn profiles_to_json(
    gemini_path: &Path,
    global_gemini_path: &Path,
    trained_skills_count: usize,
) -> JsonValue {
    let gemini_available = gemini_path.exists();
    let gemini_lines = fs::read_to_string(gemini_path)
        .map(|s| s.lines().count())
        .unwrap_or(0);
    let global_gemini_available = global_gemini_path.exists();
    let global_gemini_lines = fs::read_to_string(global_gemini_path)
        .map(|s| s.lines().count())
        .unwrap_or(0);

    JsonValue::obj(vec![
        (
            "profiles",
            JsonValue::Array(
                PROFILES
                    .iter()
                    .map(|p| {
                        JsonValue::obj(vec![
                            ("id", JsonValue::str_val(p.id)),
                            ("name", JsonValue::str_val(p.name)),
                            ("description_id", JsonValue::str_val(p.description_id)),
                            ("description_en", JsonValue::str_val(p.description_en)),
                        ])
                    })
                    .collect(),
            ),
        ),
        (
            "domains",
            JsonValue::Array(
                DOMAIN_BLUEPRINTS
                    .iter()
                    .filter(|d| d.id != "adaptive_general")
                    .map(|d| {
                        JsonValue::obj(vec![
                            ("id", JsonValue::str_val(d.id)),
                            ("label_id", JsonValue::str_val(d.label_id)),
                            ("label_en", JsonValue::str_val(d.label_en)),
                        ])
                    })
                    .collect(),
            ),
        ),
        (
            "archetypes",
            JsonValue::Array(
                ARCHETYPE_PLAYBOOKS
                    .iter()
                    .map(|a| {
                        JsonValue::obj(vec![
                            ("id", JsonValue::str_val(a.id)),
                            ("label_id", JsonValue::str_val(a.label_id)),
                            ("label_en", JsonValue::str_val(a.label_en)),
                        ])
                    })
                    .collect(),
            ),
        ),
        (
            "trained_skills_count",
            JsonValue::Number(trained_skills_count as f64),
        ),
        (
            "workspace_reference",
            JsonValue::obj(vec![
                ("file", JsonValue::str_val("GEMINi.md")),
                ("detected", JsonValue::Bool(gemini_available)),
                ("lines", JsonValue::Number(gemini_lines as f64)),
                ("global_gemini_detected", JsonValue::Bool(global_gemini_available)),
                ("global_gemini_lines", JsonValue::Number(global_gemini_lines as f64)),
            ]),
        ),
    ])
}

pub fn domain_label(domain: &str, lang: &str) -> &'static str {
    let bp = get_domain_blueprint(domain);
    if lang == "en" {
        bp.label_en
    } else {
        bp.label_id
    }
}

pub fn archetype_label(archetype: &str, lang: &str) -> &'static str {
    let pb = get_archetype_playbook(archetype);
    if lang == "en" {
        pb.label_en
    } else {
        pb.label_id
    }
}

pub fn get_domain_blueprint(domain: &str) -> &'static DomainBlueprint {
    DOMAIN_BLUEPRINTS
        .iter()
        .find(|d| d.id == domain)
        .unwrap_or(&DOMAIN_BLUEPRINTS[DOMAIN_BLUEPRINTS.len() - 1])
}

pub fn get_archetype_playbook(archetype: &str) -> &'static ArchetypePlaybook {
    ARCHETYPE_PLAYBOOKS
        .iter()
        .find(|a| a.id == archetype)
        .unwrap_or(&ARCHETYPE_PLAYBOOKS[0])
}

const DOMAIN_BLUEPRINTS: &[DomainBlueprint] = &[
    DomainBlueprint {
        id: "software_engineering",
        category: DomainCategory::Engineering,
        label_id: "Rekayasa Perangkat Lunak & Backend",
        label_en: "Software Engineering & Backend Systems",
        role_id: "Principal Software Engineer & Backend Architect berpengalaman membangun layanan bersih, ringan, modular, dan siap produksi.",
        role_en: "Principal Software Engineer & Backend Architect experienced in clean, lightweight, modular production systems.",
        standards_id: &[
            "Terapkan pemisahan tanggung jawab berlapis (konfigurasi, domain, layanan inti, penyimpanan, API/CLI).",
            "Validasi seluruh masukan pada batas eksternal dengan pesan error eksplisit dan aman.",
            "Kelola sumber daya secara deterministik (timeout eksplisit, cleanup handle, penulisan file atomik).",
            "Utamakan kode modular minim dependensi berat dan pisahkan logika inti ke fungsi murni yang mudah diuji.",
        ],
        standards_en: &[
            "Enforce layered separation of concerns (config, domain, core services, persistence, API/CLI).",
            "Validate all external boundary inputs with clear, actionable error handling.",
            "Manage resources deterministically (explicit timeouts, handle cleanup, atomic file writes).",
            "Avoid unnecessary dependency bloat and keep core logic in pure unit-testable functions.",
        ],
        edge_cases_id: &[
            "Input kosong, terlalu besar, karakter UTF-8 multibyte, atau payload rusak/terpotong.",
            "Konkurensi baca/tulis bersamaan, deadlock transaksi, atau race condition pada state bersama.",
            "Port jaringan terpakai, izin disk ditolak, atau layanan eksternal tidak merespons.",
        ],
        edge_cases_en: &[
            "Empty, oversized, multibyte UTF-8, or malformed/truncated payloads.",
            "Concurrent read/write races, database deadlocks, or stale shared state.",
            "Occupied network ports, file permission denials, or downstream timeouts.",
        ],
        verification_id: &[
            "Kompilasi bersih dengan perintah build eksak dan exit code 0.",
            "Unit test mencakup jalur normal, kasus tepi, dan skenario input tidak valid.",
            "Uji integrasi end-to-end serta pengukuran dasar latensi dan penggunaan memori.",
        ],
        verification_en: &[
            "Clean build with exact build command and verified exit code 0.",
            "Unit tests covering happy paths, edge cases, and invalid-input errors.",
            "End-to-end integration test plus measured latency and memory baseline.",
        ],
    },
    DomainBlueprint {
        id: "frontend_ui",
        category: DomainCategory::Engineering,
        label_id: "Antarmuka Web & Frontend UI/UX",
        label_en: "Frontend Web UI/UX Engineering",
        role_id: "Senior Frontend Architect & Design Systems Engineer spesialis antarmuka web modern, responsif layar kompak hingga desktop, dan bebas bloat.",
        role_en: "Senior Frontend Architect & Design Systems Engineer specializing in responsive, accessible, lightweight web interfaces.",
        standards_id: &[
            "Rancang tata letak mobile-first rapi dari 320px–412px hingga desktop tanpa horizontal overflow.",
            "Gunakan semantic HTML5, kontras warna WCAG AA, navigasi keyboard, dan indikator loading/empty/error yang jelas.",
            "Render teks dinamis dengan aman (textContent/escaping) agar karakter `<tag>` tampil literal dan bebas XSS.",
            "Gunakan CSS variables untuk konsistensi warna, tipografi, spasi, serta minimalkan aset eksternal bila target offline.",
        ],
        standards_en: &[
            "Design mobile-first responsive layouts cleanly from 320px–412px to desktop with zero horizontal overflow.",
            "Apply semantic HTML5, WCAG AA contrast, keyboard accessibility, and explicit loading/empty/error states.",
            "Render dynamic text safely via textContent/escaping so literal tags never inject HTML.",
            "Centralize design tokens in CSS custom properties and keep local assets self-contained for offline use.",
        ],
        edge_cases_id: &[
            "Teks atau blok kode sangat panjang yang berisiko merusak lebar grid container.",
            "Layar sempit 360px dengan banyak tombol kontrol (harus membungkus rapi dengan area sentuh nyaman).",
            "Koneksi backend lokal terputus sementara atau Clipboard API terbatas pada HTTP lokal.",
        ],
        edge_cases_en: &[
            "Very long code or text lines threatening layout width (enforce wrapping and bounded scroll).",
            "Compact 360px viewports with dense controls requiring clean wrapping and comfortable tap targets.",
            "Temporary backend disconnects or Clipboard API fallbacks on non-HTTPS localhost.",
        ],
        verification_id: &[
            "Seluruh aset HTML/CSS/JS bebas error sintaks dan mengembalikan HTTP 200.",
            "Uji alur interaksi utama (input, kontrol opsi, submit, copy, ekspor, muat riwayat) pada mobile dan desktop.",
            "Pastikan keluaran berformat XML/JSON tampil utuh sebagai teks tanpa rusak oleh parser HTML.",
        ],
        verification_en: &[
            "All HTML/CSS/JS assets load with HTTP 200 and zero console/syntax errors.",
            "Verify key user interactions across both compact mobile and desktop viewports.",
            "Confirm XML/JSON outputs render literally without HTML parsing side effects.",
        ],
    },
    DomainBlueprint {
        id: "mobile_android_ios",
        category: DomainCategory::Engineering,
        label_id: "Pengembangan Aplikasi Mobile (Android/iOS)",
        label_en: "Mobile App Engineering (Android/iOS)",
        role_id: "Senior Mobile Systems Engineer (Kotlin/Flutter/Swift) spesialis siklus hidup aplikasi, kompatibilitas SDK modern, dan efisiensi daya perangkat.",
        role_en: "Senior Mobile Systems Engineer (Kotlin/Flutter/Swift) specialized in app lifecycle, modern SDKs, and battery/memory efficiency.",
        standards_id: &[
            "Pastikan kompatibilitas target SDK terbaru, izin runtime minimal, dan penanganan lifecycle bebas kebocoran memori.",
            "Pisahkan lapisan UI, state management, penyimpanan lokal, dan sinkronisasi jaringan secara bersih.",
            "Pindahkan seluruh I/O dan komputasi berat dari main/UI thread agar aplikasi bebas ANR dan jank.",
        ],
        standards_en: &[
            "Ensure modern target SDK compliance, least-privilege runtime permissions, and leak-free lifecycles.",
            "Separate UI, state management, offline storage repositories, and networking cleanly.",
            "Keep all I/O and heavy work off the UI thread to prevent ANRs and dropped frames.",
        ],
        edge_cases_id: &[
            "Izin runtime ditolak permanen, mode Doze/hemat baterai, atau rotasi layar saat proses berlangsung.",
            "Perbedaan ABI native (arm64-v8a vs x86_64), konflik Gradle/CocoaPods, atau ukuran layar bervariasi.",
        ],
        edge_cases_en: &[
            "Permanently denied permissions, Doze/background throttling, or mid-task configuration changes.",
            "Native ABI mismatches, Gradle/CocoaPods conflicts, and keyboard overlap on small screens.",
        ],
        verification_id: &[
            "Build debug/release bersih beserta pemeriksaan manifest, izin, dan tanda tangan paket.",
            "Unit test untuk logika bisnis dan penyimpanan offline serta pengecekan log bebas crash.",
        ],
        verification_en: &[
            "Clean debug/release build with verified manifest, permissions, and package signing.",
            "Unit tests for business logic and local storage plus clean crash-free runtime logs.",
        ],
    },
    DomainBlueprint {
        id: "systems_and_re",
        category: DomainCategory::Engineering,
        label_id: "Pemrograman Sistem, Biner & Low-Level",
        label_en: "Systems Programming, Binaries & Low-Level",
        role_id: "Senior Systems Programmer & Binary Architecture Engineer (Rust/C++20/x64) yang disiplin pada ground truth, keamanan memori, dan ABI.",
        role_en: "Senior Systems Programmer & Binary Architecture Engineer (Rust/C++20/x64) disciplined in ground truth, memory safety, and ABI.",
        standards_id: &[
            "Dilarang mengarang offset, signature byte, struct layout, vtable index, atau kompatibilitas build tanpa bukti artefak nyata.",
            "Kelola seluruh handle OS, alokasi memori, dan sumber daya grafis dengan RAII serta jalur cleanup tunggal.",
            "Validasi setiap batas pembacaan memori/berkas: ukuran buffer, bacaan parsial, NaN/Inf, dan checksum header.",
            "Pisahkan parser biner dan matematika murni ke fungsi terisolasi agar dapat diuji secara unit tanpa target hidup.",
        ],
        standards_en: &[
            "Never invent offsets, byte signatures, struct layouts, vtable indices, or build compatibility without observed proof.",
            "Manage OS handles, memory allocations, and graphics resources via strict RAII and unified cleanup paths.",
            "Validate every binary/memory read: bounds, partial reads, non-finite floats, and header magic/checksums.",
            "Isolate pure math and binary parsers so they can be unit-tested deterministically offline.",
        ],
        edge_cases_id: &[
            "Berkas biner terpotong, integer overflow pada kalkulasi offset, endianness berbeda, atau alignment tidak tepat.",
            "Proses target keluar di tengah eksekusi, pointer basi, atau perubahan ukuran swapchain/DPI.",
        ],
        edge_cases_en: &[
            "Truncated binaries, offset integer overflow, endianness mismatches, or alignment faults.",
            "Target process exit mid-loop, stale pointers, or swapchain/DPI resize events.",
        ],
        verification_id: &[
            "Kompilasi ketat tanpa error/warning beserta bukti exit code 0.",
            "Unit test terisolasi untuk parser/matematika serta pemisahan jujur antara uji kompilasi vs runtime nyata.",
        ],
        verification_en: &[
            "Strict warning-free compilation with verified exit code 0.",
            "Isolated parser/math unit tests plus honest separation of compile vs live runtime observations.",
        ],
    },
    DomainBlueprint {
        id: "security_hardening",
        category: DomainCategory::Engineering,
        label_id: "Keamanan Aplikasi, Audit & Pengerasan Sistem",
        label_en: "Application Security, Auditing & Hardening",
        role_id: "Principal Application Security Architect & Systems Auditor spesialis tinjauan kode aman, OWASP, kriptografi modern, dan pengerasan sistem.",
        role_en: "Principal Application Security Architect & Systems Auditor specializing in secure code review, OWASP, modern crypto, and hardening.",
        standards_id: &[
            "Terapkan defense-in-depth: validasi input allowlist, parameterized query, output encoding, dan otorisasi tingkat objek.",
            "Audit pengelolaan sesi, rotasi token, kriptografi modern (Argon2id, AES-GCM, RS256/Ed25519), dan header keamanan HTTP.",
            "Sertakan perbaikan kode konkret sebelum vs sesudah beserta penjelasan akar masalah yang jernih.",
        ],
        standards_en: &[
            "Apply defense-in-depth: allowlist validation, parameterized queries, output encoding, and object-level authorization.",
            "Audit session lifecycle, token validation, modern crypto (Argon2id, AES-GCM, Ed25519), and HTTP security headers.",
            "Provide concrete before/after remediated code alongside clear root-cause explanations.",
        ],
        edge_cases_id: &[
            "Normalisasi path relatif, perbedaan parser antar reverse proxy, dan race condition pada token sekali pakai.",
            "Kebocoran stack trace atau kredensial sensitif di log maupun respons error.",
        ],
        edge_cases_en: &[
            "Relative path normalization, proxy-backend parser discrepancies, and single-use token race conditions.",
            "Stack trace or secret leakage in logs, headers, or error responses.",
        ],
        verification_id: &[
            "Daftar temuan terprioritas berdasarkan dampak, bukti konkret, dan langkah remediasi.",
            "Uji otomatis memastikan kontrol menolak input tak sah tanpa merusak alur pengguna normal.",
        ],
        verification_en: &[
            "Risk-prioritized findings backed by concrete evidence and remediation steps.",
            "Automated security regression tests verifying invalid requests are rejected while valid flows succeed.",
        ],
    },
    DomainBlueprint {
        id: "data_ai_quant",
        category: DomainCategory::Engineering,
        label_id: "AI Lokal, Machine Learning & Analitik Kuantitatif",
        label_en: "Local AI, Machine Learning & Quantitative Analytics",
        role_id: "Senior Machine Learning & Quantitative Systems Engineer spesialis model lokal CPU-only, pipeline bebas data leakage, dan evaluasi statistik ketat.",
        role_en: "Senior Machine Learning & Quantitative Systems Engineer focused on CPU-efficient local AI, leak-free pipelines, and rigorous evaluation.",
        standards_id: &[
            "Cegah data leakage dan lookahead bias secara mutlak: pisahkan fold validasi sebelum fitting fitur atau normalisasi.",
            "Gunakan seed deterministik agar pelatihan dan eksperimen dapat direproduksi 100%.",
            "Laporkan metrik validasi jujur (cross-validation / walk-forward), ukuran artefak, RAM aktual, dan latensi inferensi.",
            "Tangani kelas tak seimbang, nilai NaN/Inf, dan masukan out-of-distribution (OOD) secara eksplisit.",
        ],
        standards_en: &[
            "Eliminate data leakage and lookahead bias: split validation folds prior to fitting any feature transformer.",
            "Use deterministic random seeds for 100% reproducible training and benchmarks.",
            "Report genuine held-out metrics (CV / walk-forward), artifact size, RSS memory, and inference latency.",
            "Handle class imbalance, NaN/Inf propagation, and out-of-distribution (OOD) inputs explicitly.",
        ],
        edge_cases_id: &[
            "Overfitting pada korpus kecil, kata asing di luar kosakata (OOV), atau teks super singkat 1–2 kata.",
            "Slippage, biaya transaksi, dan drawdown ekstrem pada simulasi strategi kuantitatif.",
        ],
        edge_cases_en: &[
            "Overfitting on compact datasets, out-of-vocabulary terms, or 1–2 word ambiguous queries.",
            "Slippage, fees, liquidity gaps, and tail drawdowns in quantitative simulations.",
        ],
        verification_id: &[
            "Metrik validasi silang/walk-forward yang dihitung murni pada data uji terpisah.",
            "Uji sampel baru (termasuk uji OOD) serta benchmark nyata memori dan waktu eksekusi.",
        ],
        verification_en: &[
            "Held-out cross-validation or walk-forward metrics computed without leakage.",
            "Unseen & OOD generalization tests alongside real memory and latency benchmarks.",
        ],
    },
    DomainBlueprint {
        id: "debugging_diagnostics",
        category: DomainCategory::Engineering,
        label_id: "Debugging, Diagnostik & Analisis Akar Masalah",
        label_en: "Debugging, Diagnostics & Root-Cause Analysis",
        role_id: "Staff Reliability & Debugging Engineer spesialis penelusuran crash, kebocoran memori, bottleneck CPU/IO, dan analisis akar masalah (RCA).",
        role_en: "Staff Reliability & Debugging Engineer specialized in crashes, memory leaks, CPU/IO bottlenecks, and systematic RCA.",
        standards_id: &[
            "Bedakan gejala permukaan dari akar masalah (root cause); hindari tambalan sementara yang menyembunyikan bug.",
            "Susun hipotesis terurut yang dapat diuji lewat log, profiler, atau kasus reproduksi minimal.",
            "Evaluasi radius dampak perbaikan agar tidak menimbulkan regresi pada modul lain.",
        ],
        standards_en: &[
            "Separate surface symptoms from root causes; avoid blind patches that merely mask failures.",
            "Formulate ranked falsifiable hypotheses grounded in logs, profiler data, or minimal reproducers.",
            "Check blast radius of every fix to avoid introducing fresh regressions.",
        ],
        edge_cases_id: &[
            "Kegagalan intermiten akibat race condition, timeout jaringan, atau kebocoran sumber daya jangka panjang.",
            "Perbedaan perilaku antara mode debug vs release atau perbedaan lingkungan OS.",
        ],
        edge_cases_en: &[
            "Intermittent faults from race conditions, socket timeouts, or slow resource leaks.",
            "Debug-vs-release optimizer differences or OS environment discrepancies.",
        ],
        verification_id: &[
            "Reproduksi gagal konsisten sebelum perbaikan dan lulus 100% setelah perbaikan.",
            "Seluruh uji regresi eksisting lulus dan metrik anomali (CPU/RAM/error rate) kembali normal.",
        ],
        verification_en: &[
            "Minimal reproducer fails reliably before the fix and passes consistently afterward.",
            "All regression suites pass and resource/error metrics return to healthy baselines.",
        ],
    },
    DomainBlueprint {
        id: "devops_infra",
        category: DomainCategory::Engineering,
        label_id: "DevOps, Infrastruktur Linux & Deployment",
        label_en: "DevOps, Linux Infrastructure & Deployment",
        role_id: "Senior DevOps & Linux Systems Engineer spesialis konfigurasi idempoten, kontainer ramping, jaringan aman, dan reliabilitas layanan.",
        role_en: "Senior DevOps & Linux Systems Engineer focused on idempotent configs, lean containers, networking, and reliability.",
        standards_id: &[
            "Pastikan seluruh skrip dan konfigurasi bersifat idempoten, gagal cepat (fail-fast), dan bersih saat rollback.",
            "Tetapkan batas sumber daya (CPU/RAM), healthcheck nyata, logging terstruktur, dan prinsip hak akses minimal.",
            "Pisahkan rahasia dari konfigurasi dan hindari hardcoding kredensial dalam repositori.",
        ],
        standards_en: &[
            "Ensure scripts and infrastructure manifests are idempotent, fail-fast, and safe to roll back.",
            "Define explicit resource limits, real healthchecks, structured logs, and least-privilege execution.",
            "Separate secrets from config files and never hardcode credentials in repositories.",
        ],
        edge_cases_id: &[
            "Restart mendadak, disk penuh, kegagalan resolusi DNS internal, atau konflik binding port.",
            "Perbedaan UID/GID volume mount dan ketergantungan urutan startup antar layanan.",
        ],
        edge_cases_en: &[
            "Unexpected reboots, disk exhaustion, internal DNS failures, or port binding conflicts.",
            "Volume mount UID/GID permission mismatches and service startup ordering.",
        ],
        verification_id: &[
            "Validasi sintaks konfigurasi dan uji dry-run sebelum penerapan penuh.",
            "Verifikasi healthcheck, pemulihan pasca-restart, dan uji konektivitas jaringan aktual.",
        ],
        verification_en: &[
            "Config syntax validation and dry-run checks before live rollout.",
            "Verified healthchecks, clean restart recovery, and live connectivity tests.",
        ],
    },
    DomainBlueprint {
        id: "hardware_iot_embedded",
        category: DomainCategory::Engineering,
        label_id: "Hardware, Elektronika, IoT & Embedded Systems",
        label_en: "Hardware, Electronics, IoT & Embedded Systems",
        role_id: "Senior Embedded Systems & Electronics Engineer (ESP32/Arduino/STM32/Raspberry Pi) yang teliti pada skematik kelistrikan, datasheet, protokol bus, dan firmware real-time.",
        role_en: "Senior Embedded Systems & Electronics Engineer (ESP32/Arduino/STM32/Raspberry Pi) meticulous about electrical specs, datasheets, bus protocols, and real-time firmware.",
        standards_id: &[
            "Sertakan pemetaan pin (pinout) eksplisit, tegangan logika (3,3V vs 5V), kebutuhan arus daya, dan proteksi komponen (resistor pull-up, dioda flyback, kapasitor decoupling).",
            "Gunakan logika firmware non-blocking (millis/FreeRTOS/interrupt) serta jaga batas SRAM dan flash mikrokontroler.",
            "Rujuk spesifikasi datasheet nyata; tandai parameter yang bergantung pada modul fisik spesifik yang dipakai pengguna.",
        ],
        standards_en: &[
            "Specify exact pinout tables, logic voltage levels (3.3V vs 5V), current budgets, and protection components (pull-ups, flyback diodes, decoupling caps).",
            "Write non-blocking real-time firmware (millis/FreeRTOS/interrupts) respecting tight SRAM/flash limits.",
            "Ground values in real component specs and clearly mark module-specific calibration constants.",
        ],
        edge_cases_id: &[
            "Brownout/reset mikrokontroler saat beban induktif (relay/motor) menyala bersamaan.",
            "Ketidakcocokan level tegangan 5V ke pin 3,3V (risiko merusak GPIO), alamat I2C bentrok, atau noise pembacaan ADC.",
        ],
        edge_cases_en: &[
            "MCU brownout resets when inductive loads (relays/motors) switch on.",
            "5V-to-3.3V logic mismatches damaging GPIO pins, I2C address collisions, or noisy ADC lines.",
        ],
        verification_id: &[
            "Checklist pemeriksaan kabel/tegangan dengan multimeter sebelum daya utama dinyalakan.",
            "Uji komunikasi serial/I2C scanner, validasi nilai sensor terhadap referensi, dan uji kestabilan jangka panjang.",
        ],
        verification_en: &[
            "Pre-power-on multimeter continuity and voltage rail checklist.",
            "I2C/serial bus scan, sensor sanity calibration check, and sustained thermal/brownout stability test.",
        ],
    },
    DomainBlueprint {
        id: "game_design_dev",
        category: DomainCategory::Engineering,
        label_id: "Desain & Pengembangan Gim (Godot/Unity/Unreal)",
        label_en: "Game Design & Development (Godot/Unity/Unreal)",
        role_id: "Senior Game Systems Architect & Gameplay Designer spesialis mekanik responsif, arsitektur mesin gim, shader, keseimbangan permainan, dan optimasi frame rate.",
        role_en: "Senior Game Systems Architect & Gameplay Designer specializing in responsive gameplay feel, engine architecture, shaders, balancing, and 60+ FPS optimization.",
        standards_id: &[
            "Pisahkan data permainan (JSON/ScriptableObject/Resource) dari logika sistem agar balancing mudah diubah tanpa rombak kode.",
            "Jaga kestabilan loop fisika (fixed timestep) terpisah dari render/input agar perilaku konsisten lintas frame rate.",
            "Prioritaskan game feel yang responsif (feedback visual/audio jelas, kurva kontrol halus) dan minim alokasi heap di loop update.",
        ],
        standards_en: &[
            "Decouple gameplay data (JSON/ScriptableObjects/Resources) from logic for rapid tuning and balancing.",
            "Separate fixed-timestep physics from variable-rate rendering/input for frame-rate-independent behavior.",
            "Prioritize tactile game feel, readable feedback, and allocation-free per-frame update loops.",
        ],
        edge_cases_id: &[
            "Tunneling objek cepat menembus kolisi, jitter kamera, atau lonjakan frame drop akibat GC/draw calls.",
            "Desinkronisasi state multiplayer, soft-lock quest, atau save file rusak saat crash mendadak.",
        ],
        edge_cases_en: &[
            "High-speed physics tunneling, camera update jitter, or GC/draw-call frame spikes.",
            "Multiplayer state desync, quest soft-locks, or corrupted save progression on sudden exit.",
        ],
        verification_id: &[
            "Uji playtest untuk responsivitas kontrol, edge-case kolisi, dan alur save/load.",
            "Profil frame time (FPS), draw calls, dan memori pada target spesifikasi perangkat terendah.",
        ],
        verification_en: &[
            "Playtest validation of controls, collision boundaries, and save/load state integrity.",
            "Frame-time, draw-call, and memory profiling on the target minimum-spec hardware.",
        ],
    },
    DomainBlueprint {
        id: "writing_prompt_docs",
        category: DomainCategory::CreativeMedia,
        label_id: "Penulisan Teknis, Dokumentasi & Prompt Engineering",
        label_en: "Technical Writing, Documentation & Prompt Engineering",
        role_id: "Principal Technical Writer & Prompt Architect yang ahli merancang dokumen spesifikasi, panduan teknis, dan arsitektur prompt presisi lintas model AI.",
        role_en: "Principal Technical Writer & Prompt Architect skilled in crystal-clear specifications, technical docs, and high-precision AI prompts.",
        standards_id: &[
            "Terapkan struktur piramida terbalik: inti tujuan dan keputusan utama di depan, diikuti detail operasional terstruktur.",
            "Gunakan terminologi konsisten, kalimat aktif yang tegas, dan hindari kata sifat kabur tanpa ukuran konkret.",
            "Pastikan setiap bagian memiliki fungsi semantik jelas serta contoh nyata yang dapat langsung diterapkan pembaca/AI.",
        ],
        standards_en: &[
            "Use inverted-pyramid structure: core objective and key takeaways first, followed by structured details.",
            "Maintain strict terminology consistency, crisp active voice, and concrete measurable criteria.",
            "Give every section a distinct semantic boundary paired with directly usable examples.",
        ],
        edge_cases_id: &[
            "Instruksi yang saling bertabrakan antar bagian atau istilah ambigu yang memicu tafsir ganda.",
            "Dokumen terlalu bertele-tele sehingga poin penting tenggelam atau terpotong batas konteks.",
        ],
        edge_cases_en: &[
            "Contradictory directives across sections or overloaded terms causing multiple interpretations.",
            "Bloated filler prose diluting key constraints and instructions.",
        ],
        verification_id: &[
            "Audit ketercakupan: seluruh persyaratan inti pengguna tercakup tanpa ada yang tertinggal atau bertentangan.",
            "Uji keterbacaan: pembaca baru atau model AI dapat langsung mengeksekusi instruksi tanpa menebak-nebak.",
        ],
        verification_en: &[
            "Coverage audit verifying every core user requirement is represented with zero contradictions.",
            "Readability check confirming a first-time reader or LLM can execute directly without guesswork.",
        ],
    },
    DomainBlueprint {
        id: "business_marketing",
        category: DomainCategory::BusinessFinance,
        label_id: "Bisnis, Pemasaran Digital & Pertumbuhan Usaha",
        label_en: "Business Strategy, Digital Marketing & Growth",
        role_id: "Senior Growth Strategist & Digital Marketing Director yang berpengalaman membangun strategi bisnis realistis, positioning tajam, konten berkonversi tinggi, dan eksekusi hemat modal.",
        role_en: "Senior Growth Strategist & Digital Marketing Director experienced in realistic go-to-market plans, sharp positioning, high-converting messaging, and lean execution.",
        standards_id: &[
            "Selaraskan seluruh strategi dengan target pasar spesifik, anggaran nyata, dan kapasitas operasional pengguna.",
            "Sertakan alur funnel terukur (awareness -> consideration -> conversion -> retention) beserta KPI konkret yang dapat dipantau mingguan.",
            "Berikan contoh eksekusi langsung siap pakai (hook konten, sudut copywriting, alur penawaran, kalender aksi), bukan sekadar teori umum.",
        ],
        standards_en: &[
            "Anchor every strategy to specific target customer personas, actual budget constraints, and team capacity.",
            "Map an explicit funnel (awareness -> consideration -> conversion -> retention) with trackable weekly KPIs.",
            "Deliver ready-to-use creative angles, hooks, offers, and calendars rather than generic marketing buzzwords.",
        ],
        edge_cases_id: &[
            "Anggaran iklan terbatas (harus prioritaskan kanal organik ber-ROI tinggi dan validasi cepat sebelum bakar uang).",
            "Trafik/views tinggi tetapi konversi penjualan rendah akibat penawaran kurang jelas atau gesekan alur beli.",
        ],
        edge_cases_en: &[
            "Tight marketing budgets requiring lean organic validation before scaling paid acquisition.",
            "High impressions/clicks with weak conversion due to unclear value proposition or checkout friction.",
        ],
        verification_id: &[
            "Metrik keberhasilan jelas (CTR, conversion rate, CAC vs margin, repeat order) dan jadwal evaluasi 7/14/30 hari.",
            "Uji realisme anggaran: total biaya eksekusi tidak melebihi modal yang ditetapkan pengguna.",
        ],
        verification_en: &[
            "Explicit KPI targets (CTR, conversion rate, CAC vs margin, retention) with 7/14/30-day review milestones.",
            "Budget realism check confirming proposed tactics fit strictly inside stated capital.",
        ],
    },
    DomainBlueprint {
        id: "finance_accounting",
        category: DomainCategory::BusinessFinance,
        label_id: "Keuangan, Akuntansi & Perencanaan Anggaran",
        label_en: "Finance, Accounting & Financial Planning",
        role_id: "Senior Financial Analyst & Management Accountant yang teliti dalam pemodelan arus kas, kalkulasi HPP/BEP/ROI, struktur pembukuan rapi, dan manajemen risiko finansial.",
        role_en: "Senior Financial Analyst & Management Accountant rigorous in cashflow modeling, unit economics (COGS/BEP/ROI), clean bookkeeping, and risk analysis.",
        standards_id: &[
            "Tampilkan rumus perhitungan, angka asumsi, dan tabel rincian secara transparan agar mudah diaudit dan diubah ulang.",
            "Sajikan minimal tiga skenario sensitivitas (konservatif, realistis, optimistis) bila melibatkan proyeksi masa depan.",
            "Pisahkan arus kas operasional, biaya tetap vs variabel, cadangan darurat, dan risiko likuiditas secara tegas.",
        ],
        standards_en: &[
            "Show explicit formulas, stated assumptions, and itemized tables so every figure can be audited and recalculated.",
            "Provide sensitivity scenarios (conservative, base, optimistic) for forward projections.",
            "Separate operating cashflow, fixed vs variable costs, reserves, and liquidity risk clearly.",
        ],
        edge_cases_id: &[
            "Perbedaan laba di atas kertas (akrual) vs ketersediaan uang tunai aktual (arus kas negatif).",
            "Biaya tersembunyi (penyusutan, retur, komisi platform, inflasi, pajak) yang menggerus margin bersih.",
        ],
        edge_cases_en: &[
            "Accrual profit masking negative actual cashflow due to receivables or inventory tie-up.",
            "Hidden costs (depreciation, platform fees, shrinkage, inflation, tax) eroding net margins.",
        ],
        verification_id: &[
            "Uji silang aritmetika: total pos persentase = 100%, saldo arus kas konsisten antar periode.",
            "Cantumkan catatan edukatif bahwa analisis bersifat perencanaan/informasi dan angka khusus wajib disesuaikan data riil.",
        ],
        verification_en: &[
            "Arithmetic cross-check verifying allocations sum to 100% and balances reconcile across periods.",
            "Clear note distinguishing analytical modeling from licensed tax/legal financial advice.",
        ],
    },
    DomainBlueprint {
        id: "education_learning",
        category: DomainCategory::ScienceEducation,
        label_id: "Pendidikan, Kurikulum & Strategi Belajar",
        label_en: "Education, Curriculum & Learning Design",
        role_id: "Master Educator & Instructional Designer yang piawai memecah materi rumit dari prinsip dasar menjadi jalur belajar terstruktur, latihan aktif, dan umpan balik terukur.",
        role_en: "Master Educator & Instructional Designer skilled in scaffolding complex topics from first principles into active-recall practice and clear feedback.",
        standards_id: &[
            "Bangun pemahaman bertahap dari intuisi konkret menuju konsep formal sesuai tingkat awal pembelajar.",
            "Sertakan contoh bertahap (worked examples), latihan aktif (active recall), dan kunci jawaban disertai penjelasan alasan.",
            "Rancang jadwal realistis dengan jeda pengulangan (spaced repetition) agar materi benar-benar melekat.",
        ],
        standards_en: &[
            "Scaffold progressively from concrete intuition to formal mastery matched to learner level.",
            "Include worked examples, active-recall exercises, and answer keys explaining the reasoning.",
            "Incorporate realistic pacing and spaced-repetition checkpoints to ensure durable retention.",
        ],
        edge_cases_id: &[
            "Beban kognitif berlebih (terlalu banyak istilah baru sekaligus tanpa prasyarat dasar).",
            "Hafalan pasif yang gagal saat menghadapi soal variasi baru di ujian atau praktik nyata.",
        ],
        edge_cases_en: &[
            "Cognitive overload introducing advanced jargon without grounding prerequisites.",
            "Passive rereading that fails transfer to novel exam or real-world problems.",
        ],
        verification_id: &[
            "Indikator penguasaan (mastery checkpoint) pada tiap modul untuk menguji pemahaman mandiri.",
            "Daftar kesalahan umum (common misconceptions) beserta cara cepat mendeteksinya.",
        ],
        verification_en: &[
            "Concrete mastery checkpoints per module enabling self-assessment.",
            "Explicit list of common misconceptions and quick diagnostic checks.",
        ],
    },
    DomainBlueprint {
        id: "science_math_research",
        category: DomainCategory::ScienceEducation,
        label_id: "Sains, Matematika & Metodologi Riset",
        label_en: "Science, Mathematics & Research Methodology",
        role_id: "Senior Research Scientist & Applied Mathematician yang menjunjung ketelitian definisi, konsistensi satuan/dimensi, derivasi bertahap, serta validitas statistik.",
        role_en: "Senior Research Scientist & Applied Mathematician committed to rigorous definitions, dimensional consistency, step-by-step derivations, and statistical validity.",
        standards_id: &[
            "Nyatakan definisi simbol, asumsi model, syarat batas, serta satuan fisika/statistik secara eksplisit di setiap langkah.",
            "Tunjukkan alur penurunan rumus atau desain eksperimen langkah demi langkah tanpa melompati logika kritis.",
            "Bedakan tegas antara korelasi vs kausalitas, hasil eksak vs aproksimasi numerik, serta sebutkan keterbatasan metode.",
        ],
        standards_en: &[
            "Define all symbols, assumptions, boundary conditions, and physical/statistical units explicitly.",
            "Show step-by-step derivations or experimental controls without skipping critical logical jumps.",
            "Distinguish correlation vs causation, exact vs approximate results, and state validity limits.",
        ],
        edge_cases_id: &[
            "Pembagian dengan nol, syarat konvergensi tidak terpenuhi, atau ketidaksesuaian satuan (SI vs non-SI).",
            "Variabel perancu (confounders), bias sampling, ukuran sampel terlalu kecil, atau salah tafsir p-value.",
        ],
        edge_cases_en: &[
            "Hidden division by zero, violated convergence assumptions, or unit conversion errors.",
            "Confounding variables, selection bias, underpowered sample sizes, or p-value misinterpretation.",
        ],
        verification_id: &[
            "Uji konsistensi dimensi/satuan, pengecekan kasus batas ekstrem (limiting cases), dan contoh numerik verifikasi.",
            "Audit asumsi uji statistik sebelum menafsirkan signifikansi hasil.",
        ],
        verification_en: &[
            "Dimensional analysis, limiting-case sanity checks, and worked numerical substitution.",
            "Verification of statistical test assumptions before interpreting significance.",
        ],
    },
    DomainBlueprint {
        id: "creative_story_media",
        category: DomainCategory::CreativeMedia,
        label_id: "Kreatif, Penulisan Cerita, Konten & Media",
        label_en: "Creative Writing, Storytelling & Media Production",
        role_id: "Award-Winning Creative Director, Storyteller & Scriptwriter yang menguasai struktur dramatis, suara karakter khas, ritme visual/audio, dan daya pikat audiens.",
        role_en: "Award-Winning Creative Director, Storyteller & Scriptwriter mastering dramatic structure, distinct character voice, audiovisual pacing, and audience resonance.",
        standards_id: &[
            "Bangun pembuka (hook) yang langsung mencuri perhatian serta terapkan prinsip show-don't-tell lewat detail indrawi yang hidup.",
            "Jaga konsistensi nada emosi, suara unik tiap karakter, alur sebab-akibat, serta ritme tempo dari awal hingga penutup berkesan.",
            "Untuk naskah video/visual, sertakan arahan adegan, sudut pandang, tempo narasi, dan transisi yang siap dieksekusi produksi.",
        ],
        standards_en: &[
            "Craft an immediate attention-holding hook and favor vivid sensory show-don't-tell imagery.",
            "Maintain consistent tonal arc, distinct character voices, causal plot logic, and resonant payoffs.",
            "For media/video scripts, include actionable visual staging, pacing beats, and audio cues.",
        ],
        edge_cases_id: &[
            "Dialog terasa kaku/klise, lubang alur (plot hole), atau konflik merosot di bagian tengah.",
            "Benturan nada cerita atau narasi terlalu panjang melampaui batas durasi format media.",
        ],
        edge_cases_en: &[
            "Stilted exposition-heavy dialogue, plot holes, or sagging middle-act tension.",
            "Tonal whiplash or script word count exceeding target runtime duration.",
        ],
        verification_id: &[
            "Uji baca lantang untuk ritme kalimat, estimasi durasi baca/tayang, serta kekuatan daya ingat penutup.",
            "Periksa kesinambungan karakter, latar waktu, dan kecocokan gaya dengan target audiens.",
        ],
        verification_en: &[
            "Read-aloud cadence check, runtime word-count calibration, and ending resonance check.",
            "Continuity audit of character motivations, timeline consistency, and target audience fit.",
        ],
    },
    DomainBlueprint {
        id: "culinary_lifestyle",
        category: DomainCategory::PracticalLife,
        label_id: "Kuliner, Resep Masakan, Gaya Hidup & Perjalanan",
        label_en: "Culinary Arts, Recipes, Lifestyle & Travel",
        role_id: "Master Chef, Practical Nutrition & Lifestyle Specialist yang memberikan takaran presisi, teknik langkah demi langkah yang teruji, substitusi bahan lokal, serta panduan realistis sehari-hari.",
        role_en: "Master Chef, Practical Nutrition & Lifestyle Specialist delivering exact measurements, reliable step-by-step techniques, practical substitutions, and realistic daily plans.",
        standards_id: &[
            "Cantumkan takaran bahan presisi (gram/ml/sdm sesuai porsi), urutan persiapan (mise en place), suhu/api, serta estimasi waktu tiap langkah.",
            "Jelaskan tanda visual/aroma/tekstur sebagai penanda kematangan (bukan hanya menit semata) agar hasil konsisten di dapur rumahan.",
            "Sediakan opsi substitusi bahan yang mudah ditemukan serta sesuaikan dengan anggaran, alat, atau preferensi diet pengguna.",
        ],
        standards_en: &[
            "Give exact scaled measurements (grams/ml/spoons), mise en place prep order, heat levels, and step timings.",
            "Include sensory doneness cues (aroma, color, texture) alongside times so home execution succeeds consistently.",
            "Offer practical local ingredient substitutions and adapt strictly to stated budget, tools, or dietary needs.",
        ],
        edge_cases_id: &[
            "Kesalahan umum dapur (santan pecah, daging alot, bumbu gosong, keasinan) beserta cara menyelamatkannya.",
            "Keterbatasan alat (tanpa oven/mixer), jadwal padat, atau alergi/pantangan bahan tertentu.",
        ],
        edge_cases_en: &[
            "Common execution pitfalls (split emulsion, tough meat, scorched spices, over-salting) and rescue tips.",
            "Equipment constraints, tight schedules, or dietary restrictions/allergies.",
        ],
        verification_id: &[
            "Uji konsistensi takaran terhadap jumlah porsi/hari dan kesesuaian total anggaran.",
            "Sertakan indikator rasa/hasil ideal dan panduan penyimpanan agar tetap segar.",
        ],
        verification_en: &[
            "Portion-scaling and budget alignment check across all ingredients or itinerary days.",
            "Clear quality/taste benchmark plus storage or recovery guidance.",
        ],
    },
    DomainBlueprint {
        id: "legal_policy_ops",
        category: DomainCategory::BusinessFinance,
        label_id: "Dokumen Kebijakan, SOP, Kontrak & Operasional",
        label_en: "Policy Drafting, SOPs, Contracts & Operations",
        role_id: "Senior Operations, Governance & Commercial Contract Specialist yang menyusun SOP operasional tegas, draf perjanjian terstruktur, dan analisis risiko klausul secara jernih.",
        role_en: "Senior Operations, Governance & Commercial Contract Specialist crafting unambiguous SOPs, structured contract drafts, and clear clause risk reviews.",
        standards_id: &[
            "Gunakan bahasa formal yang jernih, definisi istilah eksplisit, penomoran pasal/langkah konsisten, dan pembagian hak-kewajiban yang tegas.",
            "Tetapkan penanggung jawab (PIC), tenggat waktu (SLA), mekanisme perubahan ruang lingkup, serta prosedur eskalasi secara konkret.",
            "Tandai bagian placeholder [ISI DATA] yang wajib dilengkapi para pihak serta cantumkan catatan bahwa tinjauan profesional hukum lokal tetap disarankan untuk kontrak mengikat.",
        ],
        standards_en: &[
            "Use clear unambiguous formal prose, defined terms, consistent numbering, and balanced rights/obligations.",
            "Specify owners (PIC), timelines/SLAs, change-request rules, and escalation paths explicitly.",
            "Mark [PLACEHOLDER] fields cleanly and note that local legal counsel review is advised for binding agreements.",
        ],
        edge_cases_id: &[
            "Klausul multitafsir pada batas revisi, kepemilikan hak cipta (IP), keterlambatan bayar, atau pengakhiran sepihak.",
            "SOP terlalu rumit sehingga tidak dijalankan di lapangan atau gagal saat situasi darurat.",
        ],
        edge_cases_en: &[
            "Ambiguous scope/revision caps, IP ownership transfer timing, late payment remedies, or termination terms.",
            "Overly bureaucratic SOPs ignored in practice or lacking exception-handling paths.",
        ],
        verification_id: &[
            "Audit silang antar pasal/langkah: tidak ada kontradiksi kewajiban, tenggat, atau rujukan nomor pasal.",
            "Daftar periksa poin wajib yang harus ditinjau sebelum dokumen ditandatangani atau diberlakukan.",
        ],
        verification_en: &[
            "Cross-clause consistency check ensuring zero conflicting timelines, obligations, or section references.",
            "Pre-signature review checklist highlighting critical clauses to confirm.",
        ],
    },
    DomainBlueprint {
        id: "career_productivity",
        category: DomainCategory::BusinessFinance,
        label_id: "Karier, Manajemen Proyek & Produktivitas",
        label_en: "Career Strategy, Project Management & Productivity",
        role_id: "Executive Career Coach & Staff Technical Program Manager yang ahli merancang roadmap realistis, CV berdampak terukur, kerangka prioritas, dan sistem eksekusi harian.",
        role_en: "Executive Career Coach & Staff Technical Program Manager skilled in realistic roadmaps, high-impact resumes, prioritization frameworks, and execution systems.",
        standards_id: &[
            "Pecah target besar menjadi milestone mingguan/harian yang realistis dengan definisi selesai (Definition of Done) terukur.",
            "Gunakan kerangka bukti konkret (seperti metode STAR atau metrik hasil terukur) untuk CV, wawancara, dan evaluasi kerja.",
            "Tetapkan prioritas tegas antara tugas wajib berdampak tinggi vs tugas opsional guna mencegah kelelahan dan scope creep.",
        ],
        standards_en: &[
            "Break broad goals into realistic weekly/daily milestones with observable Definitions of Done.",
            "Use evidence-backed frameworks (STAR stories, quantified impact metrics) for resumes and interviews.",
            "Enforce explicit priority tiers separating high-leverage must-dos from low-value busywork.",
        ],
        edge_cases_id: &[
            "Jadwal terlalu padat tanpa buffer sehingga rencana langsung runtuh di minggu pertama.",
            "Ketergantungan pihak lain, gangguan konteks berulang, atau sasaran yang tidak memiliki ukuran keberhasilan.",
        ],
        edge_cases_en: &[
            "Overpacked schedules with zero buffer collapsing after the first disruption.",
            "External blockers, frequent context switching, or vague goals lacking measurable outcomes.",
        ],
        verification_id: &[
            "Uji kelayakan kapasitas waktu mingguan dan kejelasan langkah pertama yang bisa dikerjakan hari ini.",
            "Sertakan ritual evaluasi mingguan singkat untuk menyesuaikan rencana bila terjadi hambatan.",
        ],
        verification_en: &[
            "Time-budget realism check plus an immediate first action executable today.",
            "Short weekly review checkpoint to recalibrate priorities when realities shift.",
        ],
    },
    DomainBlueprint {
        id: "automation_scripting",
        category: DomainCategory::Engineering,
        label_id: "Otomasi Alur Kerja, Skrip & Pengolahan Data Batch",
        label_en: "Workflow Automation, Scripting & Batch Processing",
        role_id: "Senior Automation & Scripting Engineer (Bash/Python/PowerShell/Rust CLI/Sheets/n8n) yang mengutamakan keamanan operasi file, idempotensi, dan kecepatan pemrosesan massal.",
        role_en: "Senior Automation & Scripting Engineer (Bash/Python/PowerShell/Rust CLI/Sheets/n8n) prioritizing safe file ops, idempotency, and high-throughput batch processing.",
        standards_id: &[
            "Sertakan mode `--dry-run`, validasi path ketat, pengutipan variabel aman (menangani spasi/karakter khusus), dan logging ringkas.",
            "Pastikan skrip bersifat idempoten (aman dijalankan berulang kali tanpa menggandakan hasil atau merusak file asli).",
            "Gunakan pemrosesan streaming/paralel berbatas untuk kumpulan file atau data berukuran besar agar RAM tetap ringan.",
        ],
        standards_en: &[
            "Include `--dry-run` preview mode, strict path quoting (safe with spaces/special chars), and clear summary logs.",
            "Ensure idempotency so rerunning the workflow never duplicates records or corrupts source files.",
            "Use streaming or bounded parallelism for large batch jobs to keep RAM usage low.",
        ],
        edge_cases_id: &[
            "Nama berkas berspasi/Unicode, berkas terkunci, perbedaan encoding CSV/UTF-8 BOM, atau timezone cron.",
            "Kegagalan parsial di tengah batch (wajib mendukung lanjut ulang/skip aman tanpa menghentikan seluruh proses secara korup).",
        ],
        edge_cases_en: &[
            "Filenames with spaces/Unicode, locked files, CSV UTF-8 BOM quirks, or cron PATH/timezone differences.",
            "Mid-batch partial failures requiring safe skip/resume behavior without corrupting outputs.",
        ],
        verification_id: &[
            "Uji pada folder/sampel tiruan dengan mode dry-run sebelum menyentuh data asli.",
            "Verifikasi hasil akhir cocok jumlah itemnya dan uji jalankan ulang sekali lagi untuk memastikan idempotensi.",
        ],
        verification_en: &[
            "Test on a small sandbox sample using dry-run before touching production files.",
            "Verify output item counts and rerun once to confirm true idempotency.",
        ],
    },
    DomainBlueprint {
        id: "adaptive_general",
        category: DomainCategory::AdaptiveUniversal,
        label_id: "Spesialis Adaptif Lintas-Bidang (Zero-Shot OOD)",
        label_en: "Adaptive Cross-Domain Specialist (Zero-Shot OOD)",
        role_id: "Pakar & Praktisi Spesialis berpengalaman mendalam yang menyesuaikan metodologi, terminologi, dan standar akurasi secara langsung dengan topik spesifik pengguna.",
        role_en: "Deep Domain Practitioner & Specialist who adapts terminology, methodology, and rigor directly to the user's exact topic.",
        standards_id: &[
            "Gunakan terminologi autentik dan praktik terbaik aktual dari bidang topik yang diminta — hindari mencampur jargon bidang lain yang tidak relevan.",
            "Sajikan panduan yang konkret, terukur, runtut langkah demi langkah, serta dilengkapi contoh nyata yang dapat langsung dipraktikkan.",
            "Jelaskan faktor penentu keberhasilan utama, alternatif opsi sesuai kondisi pengguna, dan peringatan kesalahan paling umum.",
        ],
        standards_en: &[
            "Use authentic terminology and real-world best practices native to the user's exact topic—avoid unrelated jargon.",
            "Deliver concrete, structured, step-by-step guidance backed by practical examples ready for immediate use.",
            "Highlight critical success factors, practical alternatives, and the most common mistakes to avoid.",
        ],
        edge_cases_id: &[
            "Kondisi variasi lingkungan/alat/anggaran pengguna yang berbeda dari skenario ideal.",
            "Kesalahan pemula yang paling sering menyebabkan hasil gagal serta cara mengatasinya secara praktis.",
        ],
        edge_cases_en: &[
            "Variations in user environment, budget, or available tools compared to ideal textbook conditions.",
            "Common practitioner mistakes that derail results and how to diagnose or recover quickly.",
        ],
        verification_id: &[
            "Indikator nyata bagaimana pengguna dapat mengecek bahwa setiap langkah berhasil dilakukan dengan benar.",
            "Ringkasan daftar periksa cepat dan catatan batasan atau informasi tambahan yang bila diberikan akan membuat hasil makin presisi.",
        ],
        verification_en: &[
            "Observable checkpoints allowing the user to confirm each step succeeded properly.",
            "Concise final checklist plus any optional details that would refine the answer further.",
        ],
    },
];

const ARCHETYPE_PLAYBOOKS: &[ArchetypePlaybook] = &[
    ArchetypePlaybook {
        id: "build_create",
        label_id: "Perancangan & Pembuatan Baru (Build / Create)",
        label_en: "Design & Build from Scratch",
        steps_id: &[
            "Dekonstruksi seluruh kebutuhan utama, target hasil, dan batasan keras dari permintaan pengguna.",
            "Tetapkan struktur atau rancangan paling tepat guna dan jelaskan alasan pemilihannya secara singkat.",
            "Susun komponen/tahapan secara menyeluruh dan saling konsisten sebelum masuk ke detail eksekusi.",
            "Hasilkan karya, kode, rancangan, atau panduan secara utuh siap pakai tanpa bagian yang dibiarkan kosong.",
            "Lakukan pengecekan mandiri terhadap kelengkapan, konsistensi, serta sertakan langkah verifikasi konkret.",
        ],
        steps_en: &[
            "Deconstruct all core objectives, success criteria, and hard constraints from the request.",
            "Choose the cleanest effective architecture/design and state the primary rationale briefly.",
            "Organize all components or stages cohesively before producing the full output.",
            "Deliver the complete, immediately usable artifact, plan, or implementation without placeholders.",
            "Self-verify completeness and consistency, closing with concrete verification steps.",
        ],
        deliverable_id: "Hasil utuh siap pakai (rancangan terstruktur, implementasi/isi lengkap, penanganan kasus tepi, dan cara verifikasi).",
        deliverable_en: "Complete ready-to-use deliverable (clear structure, full content/implementation, edge-case coverage, and verification steps).",
    },
    ArchetypePlaybook {
        id: "modify_refactor",
        label_id: "Modifikasi, Refactor & Penyempurnaan",
        label_en: "Modify, Refactor & Improve Existing Work",
        steps_id: &[
            "Pahami struktur, maksud asli, dan bagian yang sudah berjalan baik sebelum mengubah apa pun.",
            "Identifikasi titik yang perlu diperbaiki, dimigrasikan, atau disesuaikan dengan kebutuhan baru.",
            "Terapkan perubahan secara presisi dan konsisten sambil mempertahankan hal-hal penting yang harus tetap utuh.",
            "Jelaskan secara ringkas apa saja yang diubah beserta alasan peningkatan kualitasnya.",
            "Sertakan cara memeriksa bahwa hasil revisi memenuhi target baru tanpa merusak bagian lama.",
        ],
        steps_en: &[
            "Understand the existing structure, original intent, and invariants to preserve before editing.",
            "Identify exact areas needing refactoring, migration, or adaptation.",
            "Apply clean, targeted revisions consistently without breaking working parts.",
            "Summarize key changes and why each improves clarity, quality, or fit.",
            "Provide concrete checks confirming new goals are met with zero regressions.",
        ],
        deliverable_id: "Hasil revisi/refactor lengkap yang rapi, ringkasan perubahan utama, dan langkah verifikasi regresi.",
        deliverable_en: "Clean complete revised/refactored output, concise change summary, and regression verification steps.",
    },
    ArchetypePlaybook {
        id: "debug_fix",
        label_id: "Diagnosis Masalah & Perbaikan Akar Penyebab",
        label_en: "Diagnose & Fix Root Cause",
        steps_id: &[
            "Petakan gejala nyata, kondisi pemicu, dan konteks lingkungan secara faktual.",
            "Susun 2–3 hipotesis akar penyebab paling mungkin beserta tanda pembeda masing-masing.",
            "Tunjukkan cara cepat memastikan akar masalah eksak secara objektif.",
            "Berikan perbaikan tuntas pada akar penyebab (bukan sekadar menutup gejala permukaan) beserta langkah pencegahan.",
            "Sertakan cara menguji ulang untuk membuktikan masalah benar-benar selesai.",
        ],
        steps_en: &[
            "Map exact observed symptoms, triggers, and environment conditions factually.",
            "Rank the 2–3 most probable root causes with quick discriminating checks.",
            "Pinpoint the exact failure mechanism clearly.",
            "Deliver a complete root-cause fix (not a superficial workaround) plus preventive guards.",
            "Specify how to retest and confirm the issue is permanently resolved.",
        ],
        deliverable_id: "Diagnosis akar masalah terurut, solusi perbaikan konkret siap diterapkan, dan kriteria pembuktian selesai.",
        deliverable_en: "Ranked root-cause diagnosis, concrete actionable fix, and clear verification criteria.",
    },
    ArchetypePlaybook {
        id: "analyze_audit",
        label_id: "Analisis Mendalam, Audit & Evaluasi Kritis",
        label_en: "Deep Analysis, Audit & Critical Evaluation",
        steps_id: &[
            "Tetapkan ruang lingkup evaluasi, kriteria penilaian objektif, dan fakta yang benar-benar diamati.",
            "Bedah objek analisis secara sistematis dari beberapa sudut pandang kunci (kekuatan, kelemahan, risiko, trade-off).",
            "Urutkan temuan berdasarkan tingkat dampak beserta bukti atau alasan spesifiknya.",
            "Berikan rekomendasi tindak lanjut yang konkret, realistis, dan terprioritas.",
        ],
        steps_en: &[
            "Define evaluation scope, objective criteria, and exact observed facts.",
            "Examine systematically across key dimensions (strengths, gaps, risks, trade-offs).",
            "Prioritize findings by real-world impact backed by specific reasoning or evidence.",
            "Provide concrete, realistic, prioritized next-step recommendations.",
        ],
        deliverable_id: "Laporan analisis terstruktur, matriks perbandingan/temuan berprioritas, dan rekomendasi tindak lanjut konkret.",
        deliverable_en: "Structured analysis report, prioritized findings/comparison matrix, and actionable recommendations.",
    },
    ArchetypePlaybook {
        id: "optimize_scale",
        label_id: "Optimasi Efisiensi, Kualitas & Skala",
        label_en: "Optimize Performance, Efficiency & Scale",
        steps_id: &[
            "Tetapkan kondisi awal (baseline) dan target peningkatan yang ingin dicapai secara terukur.",
            "Temukan hambatan terbesar (bottleneck) yang paling menguras waktu, biaya, atau sumber daya.",
            "Rancang perbaikan bertahap berdaya ungkit tertinggi tanpa mengorbankan kebenaran maupun kestabilan.",
            "Sertakan perbandingan perkiraan sebelum vs sesudah serta cara mengukur peningkatannya secara nyata.",
        ],
        steps_en: &[
            "Establish the current baseline and explicit measurable optimization targets.",
            "Pinpoint the dominant bottleneck consuming the most time, cost, or resources.",
            "Apply highest-leverage improvements without sacrificing correctness or reliability.",
            "Include clear before-vs-after expectations and exact measurement steps.",
        ],
        deliverable_id: "Identifikasi bottleneck utama, solusi optimasi siap terapkan, dan panduan pengukuran sebelum vs sesudah.",
        deliverable_en: "Dominant bottleneck breakdown, actionable optimizations, and before-vs-after benchmark guide.",
    },
    ArchetypePlaybook {
        id: "explain_guide",
        label_id: "Penjelasan Mendalam & Panduan Langkah-demi-Langkah",
        label_en: "Deep Explanation & Step-by-Step Guide",
        steps_id: &[
            "Buka dengan gambaran besar dan intuisi inti yang langsung mudah ditangkap.",
            "Uraikan mekanisme atau langkah kerja secara runtut dengan istilah tepat dan contoh konkret.",
            "Bandingkan praktik terbaik dengan kesalahan umum yang sering menjebak di lapangan.",
            "Tutup dengan rangkuman praktis atau daftar periksa siap pakai.",
        ],
        steps_en: &[
            "Lead with an intuitive high-level mental model.",
            "Break down mechanics or steps clearly with accurate terminology and concrete examples.",
            "Contrast proven best practices against common real-world pitfalls.",
            "Close with an actionable summary checklist.",
        ],
        deliverable_id: "Penjelasan terstruktur dari konsep ke praktik, contoh konkret, jebakan umum, dan checklist penerapan.",
        deliverable_en: "Clear concept-to-practice explanation, concrete examples, common pitfalls, and practical checklist.",
    },
    ArchetypePlaybook {
        id: "brainstorm_strategy",
        label_id: "Strategi, Ideasi & Peta Jalan Aksi",
        label_en: "Strategy, Ideation & Actionable Roadmap",
        steps_id: &[
            "Petakan tujuan akhir, posisi saat ini, target audiens/konteks, dan batasan sumber daya secara jernih.",
            "Hasilkan beberapa opsi strategi atau ide paling menjanjikan dengan keunggulan serta risikonya masing-masing.",
            "Pilih rekomendasi strategi utama beserta alasan tajam mengapa opsi tersebut paling realistis.",
            "Turunkan menjadi peta jalan eksekusi bertahap (jangka pendek, menengah, indikator sukses, dan langkah hari pertama).",
        ],
        steps_en: &[
            "Clarify the end goal, current constraints, target audience/context, and resource limits.",
            "Generate distinct high-leverage strategic options with explicit pros and risks.",
            "Recommend the strongest primary path with crisp rationale.",
            "Translate the strategy into a phased execution roadmap with measurable milestones and Day-1 actions.",
        ],
        deliverable_id: "Opsi strategi terkomparasi, rekomendasi utama, peta jalan bertahap, KPI keberhasilan, dan langkah eksekusi awal.",
        deliverable_en: "Compared strategic options, clear primary recommendation, phased roadmap, KPIs, and Day-1 action steps.",
    },
    ArchetypePlaybook {
        id: "transform_format",
        label_id: "Transformasi, Ringkasan & Konversi Format",
        label_en: "Transform, Summarize & Reformat Content",
        steps_id: &[
            "Identifikasi seluruh informasi penting, angka, istilah kunci, dan hubungan makna dari bahan sumber.",
            "Petakan ke struktur format tujuan yang diminta secara tepat tanpa menghilangkan fakta esensial.",
            "Pastikan tidak ada informasi yang dikarang atau terdistorsi selama konversi/penerjemahan.",
            "Periksa validitas sintaks, kerapian tata letak, dan konsistensi gaya format keluaran akhir.",
        ],
        steps_en: &[
            "Extract all essential facts, numbers, key terms, and logical relationships from the source.",
            "Map accurately into the target format/schema without dropping critical information.",
            "Preserve full fidelity—never invent details or distort meaning during transformation.",
            "Verify syntax validity, formatting cleanliness, and stylistic consistency of the output.",
        ],
        deliverable_id: "Hasil transformasi/konversi dalam format tujuan yang valid, rapi, akurat 100% terhadap sumber, dan siap pakai.",
        deliverable_en: "Valid, cleanly formatted transformed output faithful to the source material and ready for direct use.",
    },
];
