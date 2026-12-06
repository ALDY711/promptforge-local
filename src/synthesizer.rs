//! Mesin Sintesis Kontekstual & Variasi Dinamis PromptForge v2.7 (Rust murni, nol dependensi).
//!
//! Mengatasi masalah templat seragam dengan merakit setiap prompt secara spesifik dari:
//! 1. Sidik jari konten 64-bit (`FNV-1a`) + `variation_seed` opsional (`--vary` / `--seed` / tombol UI).
//! 2. Konsep unik yang ditarik dari kalimat pengguna + entitas + 3 tetangga semantik terdekat (`k-NN`).
//! 3. Delapan kerangka keluaran yang berbeda untuk 8 arketipe tugas (`build_create` s.d. `transform_format`).
//! 4. Tiga puluh dua variasi pembuka & jembatan cerita sesuai bidang untuk format `Hikayat` (`dongeng`).
//! 5. Asumsi kerja spesifik-topik yang menggantikan keluhan celah informasi generik.

use crate::compliance::refine_auxiliary_text;
use crate::knowledge::DomainCategory;
use crate::types::{ClarityMode, ClassificationResult, ExtractedEntities};

pub struct StoryFrame {
    pub title: String,
    pub chapter1_heading: String,
    pub intro_narrative: String,
    pub request_bridge: String,
    pub method_bridge: String,
    pub closing_note: String,
}

/// Menghitung seed 64-bit deterministik dari isi kalimat, domain, arketipe, konteks, dan `variation_seed`.
pub fn compute_content_seed(
    clarified_prompt: &str,
    domain: &str,
    archetype: &str,
    extra_ctx: &str,
    variation_seed: u64,
) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for chunk in [clarified_prompt, "|", domain, "|", archetype, "|", extra_ctx] {
        for &b in chunk.as_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    if variation_seed != 0 {
        let mut z = variation_seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        h ^= z ^ (z >> 31);
    }
    h
}

/// Menarik jangkar topik singkat yang mewakili objek spesifik di kalimat pengguna.
pub fn primary_topic_anchor(
    entities: &ExtractedEntities,
    classification: &ClassificationResult,
    is_id: bool,
) -> String {
    if !classification.dynamic_topic_focus.is_empty() {
        let top: Vec<&str> = classification
            .dynamic_topic_focus
            .iter()
            .take(2)
            .map(|s| s.as_str())
            .collect();
        return top.join(" / ");
    }
    if !entities.key_topics.is_empty() {
        let top: Vec<&str> = entities
            .key_topics
            .iter()
            .take(2)
            .map(|s| s.as_str())
            .collect();
        return top.join(" / ");
    }
    if !entities.languages_and_tech.is_empty() {
        return entities.languages_and_tech.join(", ");
    }
    if is_id {
        classification.domain_label.clone()
    } else {
        classification.domain.replace('_', " ")
    }
}

const GENERIC_NEIGHBOR_STOPWORDS: &[&str] = &[
    "buat", "buatkan", "buatlah", "rancang", "susun", "jelaskan", "analisis", "audit",
    "perbaiki", "optimalkan", "evaluasi", "panduan", "cara", "sistem", "aplikasi", "untuk",
    "dengan", "pada", "yang", "dan", "atau", "dari", "dalam", "tanpa", "agar", "secara",
    "lengkap", "detail", "cepat", "aman", "ringan", "build", "create", "design", "write",
    "explain", "analyze", "fix", "optimize", "using", "with", "for", "from", "into", "the",
    "and", "that", "how", "complete", "clean", "guide", "step",
];

/// Mengekstrak istilah teknis/konsep pendamping dari 3 pola terdekat di memori k-NN (2.353 sampel).
fn extract_neighbor_concepts(
    classification: &ClassificationResult,
    clarified_prompt: &str,
    clarity_mode: ClarityMode,
) -> Vec<String> {
    if classification.is_ood || classification.nearest_patterns.is_empty() {
        return Vec::new();
    }
    let user_low = clarified_prompt.to_lowercase();
    let mut concepts = Vec::new();

    for np in classification.nearest_patterns.iter().take(3) {
        if np.similarity < 0.14 {
            continue;
        }
        let cleaned = refine_auxiliary_text(&np.text, clarity_mode);
        for raw_tok in cleaned.split(|c: char| !c.is_alphanumeric() && c != '-' && c != '_' && c != '+') {
            let tok = raw_tok.trim_matches(|c: char| c == '-' || c == '_');
            let low = tok.to_lowercase();
            if low.chars().count() < 4 {
                continue;
            }
            if GENERIC_NEIGHBOR_STOPWORDS.contains(&low.as_str()) {
                continue;
            }
            if user_low.contains(&low) {
                continue;
            }
            if !concepts.iter().any(|existing: &String| existing.eq_ignore_ascii_case(&low)) {
                concepts.push(tok.to_string());
                if concepts.len() >= 5 {
                    return concepts;
                }
            }
        }
    }
    concepts
}

/// Merakit poin-poin fokus teknis/praktis yang spesifik untuk kalimat pengguna (bukan boilerplate umum).
pub fn synthesize_topic_probes(
    clarified_prompt: &str,
    classification: &ClassificationResult,
    entities: &ExtractedEntities,
    clarity_mode: ClarityMode,
    seed: u64,
    is_id: bool,
) -> Vec<String> {
    let anchor = primary_topic_anchor(entities, classification, is_id);
    let neighbor_concepts = extract_neighbor_concepts(classification, clarified_prompt, clarity_mode);
    let mut probes = Vec::new();

    // 1. Fokus spesifik berdasarkan kombinasi arketipe x jangkar topik nyata pengguna.
    let arch_probe = match (classification.archetype.as_str(), is_id) {
        ("build_create", true) => format!(
            "Tentukan komponen inti, alur kerja ujung-ke-ujung, dan antarmuka utama yang paling pas khusus untuk ({}).",
            anchor
        ),
        ("build_create", false) => format!(
            "Define the core components, end-to-end flow, and primary interfaces tailored specifically to ({}).",
            anchor
        ),
        ("debug_fix", true) => format!(
            "Isolasi mekanisme pemicu masalah pada ({}), pisahkan gejala permukaan dari akar penyebab, lalu tunjukkan langkah verifikasi perbaikannya.",
            anchor
        ),
        ("debug_fix", false) => format!(
            "Isolate the exact trigger mechanism in ({}), separate surface symptoms from the root cause, and prove the fix.",
            anchor
        ),
        ("analyze_audit", true) => format!(
            "Uji titik lemah, asumsi tersembunyi, dan risiko paling berdampak pada ({}) beserta bukti dan prioritas perbaikannya.",
            anchor
        ),
        ("analyze_audit", false) => format!(
            "Examine high-impact weaknesses, hidden assumptions, and concrete remediation priorities across ({}).",
            anchor
        ),
        ("optimize_scale", true) => format!(
            "Petakan titik hambat utama (bottleneck) pada ({}) dan hitung dampak peningkatan kecepatan, biaya, atau pemakaian sumber dayanya.",
            anchor
        ),
        ("optimize_scale", false) => format!(
            "Pinpoint the dominant bottleneck in ({}) and quantify latency, throughput, or resource improvements.",
            anchor
        ),
        ("modify_refactor", true) => format!(
            "Pertahankan perilaku penting yang sudah berjalan pada ({}) sembari merapikan struktur dan meminimalkan risiko regresi.",
            anchor
        ),
        ("modify_refactor", false) => format!(
            "Preserve working invariants in ({}) while restructuring cleanly with zero behavioral regressions.",
            anchor
        ),
        ("explain_guide", true) => format!(
            "Bangun intuisi dasar mengenai ({}) lebih dulu sebelum masuk ke mekanisme rinci dan contoh praktiknya.",
            anchor
        ),
        ("explain_guide", false) => format!(
            "Build a clear mental model of ({}) first before walking through detailed mechanics and concrete examples.",
            anchor
        ),
        ("brainstorm_strategy", true) => format!(
            "Bandingkan minimal 3 jalur alternatif untuk ({}) lengkap dengan syarat keberhasilan, biaya/risiko, dan alasan memilih jalur utama.",
            anchor
        ),
        ("brainstorm_strategy", false) => format!(
            "Contrast at least 3 distinct strategic options for ({}) with explicit trade-offs and selection rationale.",
            anchor
        ),
        (_, true) => format!(
            "Pastikan setiap detail penting dari ({}) terpetakan utuh ke format sasaran tanpa pengurangan makna.",
            anchor
        ),
        (_, false) => format!(
            "Map every essential detail of ({}) cleanly into the target structure without losing meaning.",
            anchor
        ),
    };
    probes.push(arch_probe);

    // 2. Kaitkan teknologi / platform / perkakas bila disebut pengguna.
    if !entities.languages_and_tech.is_empty() || !entities.platforms_and_os.is_empty() {
        let mut stack_parts = entities.languages_and_tech.clone();
        for p in &entities.platforms_and_os {
            if !stack_parts.contains(p) {
                stack_parts.push(p.clone());
            }
        }
        probes.push(if is_id {
            format!(
                "Gunakan konvensi idiomatik, pola standar, dan praktik lapangan yang benar-benar lazim pada ekosistem {}.",
                stack_parts.join(" + ")
            )
        } else {
            format!(
                "Use idiomatic patterns, exact conventions, and proven practices native to {}.",
                stack_parts.join(" + ")
            )
        });
    }

    // 3. Kaitkan kendala numerik dan batasan negatif secara tajam.
    if !entities.numeric_constraints.is_empty() {
        probes.push(if is_id {
            format!(
                "Tunjukkan perhitungan atau penyesuaian konkret agar target/batas ({}) benar-benar terpenuhi, bukan sekadar diasumsikan.",
                entities.numeric_constraints.join(", ")
            )
        } else {
            format!(
                "Show concrete sizing or calculations proving the quantitative limits ({}) are met.",
                entities.numeric_constraints.join(", ")
            )
        });
    }
    if !entities.negative_constraints.is_empty() {
        probes.push(if is_id {
            format!(
                "Pastikan desain tidak melanggar batasan: {} — jelaskan cara menggantikan bagian yang dibatasi tersebut.",
                entities.negative_constraints.join("; ")
            )
        } else {
            format!(
                "Ensure the design strictly respects: {} — and show the clean alternative used instead.",
                entities.negative_constraints.join("; ")
            )
        });
    }

    // 4. Suntikkan dimensi pendalaman dari memori semantik k-NN korpus lokal (bila relevan).
    if !neighbor_concepts.is_empty() {
        let rotated: Vec<String> = {
            let len = neighbor_concepts.len();
            let offset = (seed as usize) % len;
            (0..len.min(4))
                .map(|i| neighbor_concepts[(offset + i) % len].clone())
                .collect()
        };
        probes.push(if is_id {
            format!(
                "Pertimbangkan juga aspek terkait yang lazim menentukan mutu pada topik serumpun bila relevan: {}.",
                rotated.join(", ")
            )
        } else {
            format!(
                "Where relevant, address closely related domain considerations such as: {}.",
                rotated.join(", ")
            )
        });
    }

    probes
}

/// Menggantikan daftar keluhan "celah informasi" yang kembar dengan asumsi kerja kontekstual.
pub fn synthesize_contextual_defaults(
    entities: &ExtractedEntities,
    classification: &ClassificationResult,
    seed: u64,
    is_id: bool,
) -> Vec<String> {
    let anchor = primary_topic_anchor(entities, classification, is_id);
    if entities.detected_gaps.is_empty() {
        return vec![if is_id {
            format!(
                "Parameter utama untuk ({}) sudah cukup jelas; nyatakan singkat bila ada asumsi lingkungan kecil yang dipakai.",
                anchor
            )
        } else {
            format!(
                "Core parameters for ({}) are clear; state any minor environment assumptions briefly.",
                anchor
            )
        }];
    }

    let variant = (seed as usize) % 3;
    let mut out = Vec::new();
    out.push(match (variant, is_id) {
        (0, true) => format!(
            "Untuk rincian sekitar ({}) yang tidak ditulis eksplisit, pilih setelan praktis yang paling umum dipakai di lapangan dan sebutkan asumsinya dalam 1-2 kalimat di awal.",
            anchor
        ),
        (1, true) => format!(
            "Jangan berhenti hanya karena detail sekunder pada ({}) belum dirinci: tetapkan pilihan default yang masuk akal, jalankan solusi sampai tuntas, lalu beri tahu bagian mana yang mudah disesuaikan.",
            anchor
        ),
        (_, true) => format!(
            "Bila ada dua tafsir yang sama kuat terkait ({}), pilih opsi paling sederhana dan kokoh sebagai jawaban utama lalu sebutkan alternatifnya secara ringkas.",
            anchor
        ),
        (0, false) => format!(
            "For unspecified details around ({}), pick sensible production defaults and state them in 1-2 lines up front.",
            anchor
        ),
        (1, false) => format!(
            "Do not stall on minor unspecified parameters for ({}): choose practical defaults, deliver the full solution, and note tunable knobs.",
            anchor
        ),
        (_, false) => format!(
            "If two interpretations around ({}) are plausible, implement the cleanest default thoroughly and mention the alternative briefly.",
            anchor
        ),
    });

    if entities.numeric_constraints.is_empty() {
        out.push(if is_id {
            format!(
                "Karena skala/ukuran eksak untuk ({}) belum dikunci, gunakan kapasitas menengah yang realistis dan efisien.",
                anchor
            )
        } else {
            format!(
                "Since exact scale figures for ({}) were not fixed, target a realistic, efficient mid-scale baseline.",
                anchor
            )
        });
    }
    out
}

/// Menghasilkan kontrak susunan keluaran yang BERBEDA untuk tiap-tiap dari 8 arketipe tugas!
pub fn synthesize_output_contract(
    archetype: &str,
    deliverable: &str,
    tone: &str,
    anchor: &str,
    seed: u64,
    is_id: bool,
) -> String {
    let alt = ((seed >> 7) & 1) == 1;
    let sections = match (archetype, is_id) {
        ("build_create", true) => {
            if !alt {
                format!(
                    "1. Keputusan Rancangan Inti untuk ({}) beserta alasan singkat pemilihannya.\n\
2. Struktur Komponen / Bahan / Modul yang dibutuhkan.\n\
3. Implementasi atau Rincian Lengkap Siap Pakai (utuh tanpa potongan kosong).\n\
4. Penanganan Kendala Batas & Cara Menjalankan / Memverifikasi Hasil.",
                    anchor
                )
            } else {
                format!(
                    "1. Gambaran Arsitektur & Alur Kerja ({}) secara ringkas.\n\
2. Spesifikasi Teknis / Takaran Komponen Utama.\n\
3. Kode / Panduan Eksekusi Penuh dari awal hingga siap digunakan.\n\
4. Uji Cepat Keberhasilan & Catatan Penyesuaian Lanjutan.",
                    anchor
                )
            }
        }
        ("build_create", false) => format!(
            "1. Core Design Choice & Brief Rationale for ({}).\n\
2. Component / Module / Material Breakdown.\n\
3. Complete Ready-to-Use Implementation or Full Specification (zero placeholders).\n\
4. Boundary Handling & Exact Run / Verification Steps.",
            anchor
        ),
        ("debug_fix", true) => format!(
            "1. Diagnosis Akar Penyebab paling mungkin pada ({}) (bukan sekadar gejala permukaan).\n\
2. Cara Cepat Memastikan Titik Masalah secara objektif.\n\
3. Perbaikan Tuntas Siap Terapkan (sebelum vs sesudah bila berupa kode/konfigurasi).\n\
4. Langkah Uji Ulang & Pencegahan Agar Masalah Tidak Kambuh.",
            anchor
        ),
        ("debug_fix", false) => format!(
            "1. Root-Cause Diagnosis for ({}) ranked by likelihood.\n\
2. Quick Discriminating Check to confirm the exact fault.\n\
3. Complete Actionable Fix (with clear before-vs-after diff where applicable).\n\
4. Retest Procedure & Regression Guard.",
            anchor
        ),
        ("analyze_audit", true) => format!(
            "1. Ringkasan Temuan Utama pada ({}) berdasarkan tingkat dampak.\n\
2. Bedah Rinci Tiap Temuan (lokasi/bagian, penyebab, dampak nyata, dan bukti).\n\
3. Rekomendasi Perbaikan Konkret yang diurutkan dari prioritas tertinggi.\n\
4. Daftar Periksa Verifikasi Pasca-Perbaikan.",
            anchor
        ),
        ("analyze_audit", false) => format!(
            "1. Executive Findings Summary for ({}) ordered by impact.\n\
2. Detailed Breakdown per Finding (scope, cause, real impact, evidence).\n\
3. Prioritized Actionable Remediation Steps.\n\
4. Post-Remediation Verification Checklist.",
            anchor
        ),
        ("optimize_scale", true) => format!(
            "1. Identifikasi Bottleneck Terbesar pada ({}) beserta perkiraan dampaknya.\n\
2. Rangkaian Optimasi Berdaya Ungkit Tertinggi (diurutkan dari rasio hasil/usaha terbaik).\n\
3. Implementasi / Konfigurasi Teroptimasi yang tetap menjaga kebenaran hasil.\n\
4. Cara Mengukur Perbandingan Sebelum vs Sesudah secara terukur.",
            anchor
        ),
        ("optimize_scale", false) => format!(
            "1. Primary Bottleneck Identification in ({}) and impact estimate.\n\
2. Highest-Leverage Optimizations ordered by ROI.\n\
3. Optimized Implementation / Configuration preserving correctness.\n\
4. Before-vs-After Benchmark & Measurement Steps.",
            anchor
        ),
        ("modify_refactor", true) => format!(
            "1. Bagian & Perilaku Penting pada ({}) yang dipertahankan tetap utuh.\n\
2. Peta Perubahan yang dilakukan beserta alasan penyederhanaan/peningkatannya.\n\
3. Hasil Revisi / Kode Refactor Lengkap yang siap menggantikan versi lama.\n\
4. Langkah Pengecekan Regresi.",
            anchor
        ),
        ("modify_refactor", false) => format!(
            "1. Preserved Invariants & Working Behavior in ({}).\n\
2. Targeted Change Map and rationale.\n\
3. Complete Refactored / Revised Output ready to drop in.\n\
4. Regression Verification Steps.",
            anchor
        ),
        ("explain_guide", true) => format!(
            "1. Intuisi Inti ({}) dalam bahasa lugas yang langsung mudah ditangkap.\n\
2. Uraian Mekanisme / Langkah demi Langkah secara runtut.\n\
3. Contoh Nyata atau Simulasi Terhitung dari awal sampai akhir.\n\
4. Jebakan Umum yang Sering Terjadi & Ringkasan Praktis.",
            anchor
        ),
        ("explain_guide", false) => format!(
            "1. Core Intuition of ({}) in plain, direct terms.\n\
2. Step-by-Step Mechanics & Walkthrough.\n\
3. Concrete Worked Example from start to finish.\n\
4. Common Pitfalls & Quick Reference Summary.",
            anchor
        ),
        ("brainstorm_strategy", true) => format!(
            "1. Pemetaan Tujuan & Matriks Perbandingan Opsi Strategi untuk ({}).\n\
2. Rekomendasi Jalur Utama beserta alasan mengapa paling realistis.\n\
3. Peta Jalan Eksekusi Bertahap (langkah hari pertama, jangka pendek, dan menengah).\n\
4. Indikator Keberhasilan Terukur & Mitigasi Risiko Utama.",
            anchor
        ),
        ("brainstorm_strategy", false) => format!(
            "1. Goal Framing & Strategic Option Matrix for ({}).\n\
2. Recommended Primary Strategy and crisp rationale.\n\
3. Phased Execution Roadmap (Day-1 actions, near-term, mid-term).\n\
4. Measurable Success Metrics & Key Risk Mitigations.",
            anchor
        ),
        (_, true) => format!(
            "1. Hasil Transformasi / Format Tujuan untuk ({}) secara langsung dan utuh.\n\
2. Catatan Pemetaan Data Penting agar tidak ada informasi sumber yang hilang.\n\
3. Pemeriksaan Validitas Format & Kerapian Struktur.",
            anchor
        ),
        (_, false) => format!(
            "1. Complete Transformed Output for ({}) in the exact target format.\n\
2. Key Field / Fact Mapping Notes confirming zero information loss.\n\
3. Syntax & Structural Validity Check.",
            anchor
        ),
    };

    if is_id {
        format!(
            "Keluaran utama yang diharapkan: {}\nGaya komunikasi: {}\nSusunan jawaban khusus tugas ini:\n{}",
            deliverable, tone, sections
        )
    } else {
        format!(
            "Expected primary deliverable: {}\nCommunication style: {}\nTask-specific response structure:\n{}",
            deliverable, tone, sections
        )
    }
}

/// Menghasilkan bingkai cerita pengantar & jembatan bab yang berbeda sesuai domain + `seed` pada format `Hikayat`.
pub fn synthesize_story_frame(
    domain: &str,
    category: DomainCategory,
    archetype: &str,
    anchor: &str,
    seed: u64,
    is_id: bool,
) -> StoryFrame {
    let variant = ((seed >> 3) as usize) % 4;

    if is_id {
        let (title, setting_intro) = match (domain, category, variant) {
            ("culinary_lifestyle", _, 0) => (
                format!("Catatan Dapur Racikan — {}", anchor),
                "Di sebuah dapur uji rasa yang hangat oleh aroma rempah segar, setiap resep baru selalu ditakar dengan timbangan jujur dan dicicipi di tiap tahap memasaknya.",
            ),
            ("culinary_lifestyle", _, _) => (
                format!("Kisah Meja Perjamuan — {}", anchor),
                "Di serambi rumah makan tua yang terkenal akan masakannya yang konsisten dari musim ke musim, juru masak utama selalu mencatat urutan api, bahan, dan waktu dengan cermat.",
            ),
            ("hardware_iot_embedded" | "mobile_android_ios", _, 0) => (
                format!("Catatan Meja Rakit Instrumen — {}", anchor),
                "Di ruang kerja perakitan perangkat presisi, kabel uji, skema jalur arus, dan papan sirkuit tertata rapi menunggu rancangan baru yang hemat daya dan tahan diuji lapangan.",
            ),
            ("hardware_iot_embedded" | "mobile_android_ios", _, _) => (
                format!("Kisah Bengkel Perangkat Lapangan — {}", anchor),
                "Di bengkel instrumen yang menghadap halaman terbuka, setiap alat yang dirakit selalu diuji ketangguhannya pada kondisi nyata sebelum diserahkan kepada pemakainya.",
            ),
            ("security_hardening", _, 0) => (
                format!("Catatan Pemeriksaan Gerbang & Kunci — {}", anchor),
                "Di balai pemeriksaan arsitektur kota, seorang penguji ketahanan memeriksa setiap sambungan pintu, jalur masuk, dan catatan penjagaan secara tenang berdasarkan bukti nyata.",
            ),
            ("security_hardening", _, _) => (
                format!("Kisah Ruang Tinjauan Pertahanan — {}", anchor),
                "Di ruang peta pertahanan sistem, cetak biru bangunan dibentangkan di bawah lampu terang agar celah sekecil apa pun terlihat jelas lengkap dengan cara memperkokohnya.",
            ),
            ("data_ai_quant" | "science_math_research", _, 0) => (
                format!("Catatan Menara Hitung & Observasi — {}", anchor),
                "Di ruang observatorium yang sunyi, deretan catatan angka, grafik pengamatan, dan buku pembuktian dibuka berdampingan untuk menguji hipotesis secara terukur.",
            ),
            ("data_ai_quant" | "science_math_research", _, _) => (
                format!("Kisah Balai Telaah Data — {}", anchor),
                "Di meja kerja analis senior, tidak ada kesimpulan yang ditulis sebelum asumsi dasar, rumus, dan batas keakuratan datanya diperiksa satu per satu.",
            ),
            (_, DomainCategory::BusinessFinance, 0) => (
                format!("Catatan Ruang Peta Pelayaran Niaga — {}", anchor),
                "Di ruang peta dermaga niaga, nakhoda dan juru strategi menimbang arah angin, bekal pelayaran, serta hitungan biaya sebelum menetapkan jalur pelayaran terbaik.",
            ),
            (_, DomainCategory::BusinessFinance, _) => (
                format!("Kisah Meja Perencana Ekspedisi — {}", anchor),
                "Di balai musyawarah serikat dagang, rencana yang baik dinilai dari kejelasan sasaran, ketahanan hitungan, dan langkah nyata yang langsung bisa dijalankan esok pagi.",
            ),
            (_, DomainCategory::CreativeMedia, 0) => (
                format!("Catatan Sanggar Kriya & Tata Cahaya — {}", anchor),
                "Di sanggar kreatif yang dipenuhi sketsa dan maket kerja, keindahan bentuk selalu dipadukan dengan kerapian struktur agar karya hidup ketika disentuh penggunanya.",
            ),
            (_, DomainCategory::CreativeMedia, _) => (
                format!("Kisah Panggung Rancang Karya — {}", anchor),
                "Di ruang rancang studio, perajin utama menyelaraskan alur rasa, tata letak, dan detail teknis supaya gagasan di atas kertas mewujud utuh tanpa cacat.",
            ),
            (_, DomainCategory::Engineering, 0) => (
                format!("Catatan Bengkel Rekayasa Presisi — {}", anchor),
                "Di bengkel rekayasa tempat mesin-mesin andal dirakit dari cetak biru hingga menyala mulus, setiap komponen dirancang sederhana, teruji, dan bebas bagian rapuh.",
            ),
            (_, DomainCategory::Engineering, 1) => (
                format!("Kisah Meja Arsitek Jembatan Baja — {}", anchor),
                "Di ruang gambar arsitektur sistem, selembar kertas kerja baru dibentangkan untuk merancang bangun yang kokoh menahan beban puncak sekaligus mudah dirawat.",
            ),
            (_, DomainCategory::Engineering, 2) => (
                format!("Catatan Ruang Mesin & Diagnostik — {}", anchor),
                "Di ruang kendali lokomotif rekayasa, para insinyur terbiasa membedakan gejala luar dari mekanisme inti sebelum menyusun rancangan atau perbaikan yang tuntas.",
            ),
            (_, DomainCategory::Engineering, _) => (
                format!("Kisah Bengkel Jam Mekanik — {}", anchor),
                "Di meja kerja pembuat jam mekanik, ketepatan lahir dari roda gigi yang ukurannya pas, alur yang bersih, dan pengujian menyeluruh sebelum penutupnya dipasang.",
            ),
            (_, _, 0) => (
                format!("Catatan Serambi Diskusi Praktisi — {}", anchor),
                "Di serambi perguruan yang teduh, seorang perantau membawa persoalan nyata untuk dibedah bersama praktisi senior yang terbiasa bekerja runtut dari dasar hingga praktik.",
            ),
            (_, _, _) => (
                format!("Kisah Buku Catatan Lapangan — {}", anchor),
                "Di meja baca taman ilmu, catatan pengalaman lapangan dibuka kembali untuk menyusun panduan yang jernih, membumi, dan langsung bisa diterapkan.",
            ),
        };

        let request_bridge = match archetype {
            "debug_fix" => format!(
                "Persoalan yang dibawa kali ini membutuhkan pelacakan akar masalah dan perbaikan tuntas pada ({}):",
                anchor
            ),
            "analyze_audit" => format!(
                "Objek yang diletakkan di atas meja tinjauan kali ini memerlukan evaluasi menyeluruh terhadap ({}):",
                anchor
            ),
            "optimize_scale" => format!(
                "Tantangan utama yang ingin ditingkatkan efisiensinya pada kesempatan ini berpusat pada ({}):",
                anchor
            ),
            "explain_guide" => format!(
                "Topik yang ingin dipahami secara jernih dari konsep hingga contoh nyatanya adalah ({}):",
                anchor
            ),
            _ => format!(
                "Pekerjaan inti yang perlu dirancang dan diwujudkan secara lengkap berpusat pada ({}):",
                anchor
            ),
        };

        let method_bridge = match variant % 2 {
            0 => format!(
                "Agar pengerjaan ({}) tidak meleset di tengah jalan, susun pertimbangan awal lalu tapaki tahapan berikut:",
                anchor
            ),
            _ => format!(
                "Sebelum menuliskan hasil akhir untuk ({}), ikuti urutan perencanaan dan langkah pengerjaan ini:",
                anchor
            ),
        };

        StoryFrame {
            title,
            chapter1_heading: format!("## Bab I — Latar & Peran Spesialis ({})", anchor),
            intro_narrative: setting_intro.to_string(),
            request_bridge,
            method_bridge,
            closing_note: "Catatan format: pengantar cerita di atas hanyalah pembuka konteks agar arah pengerjaan tajam. Seluruh kode, perintah, angka, takaran, konfigurasi, dan langkah teknis di dalam jawabanmu ditulis apa adanya secara lengkap supaya langsung bisa dipakai.".to_string(),
        }
    } else {
        let (title, setting_intro) = match (category, variant % 2) {
            (DomainCategory::Engineering, 0) => (
                format!("Precision Workshop Brief — {}", anchor),
                "Inside a quiet engineering workshop where reliable systems are built from clean blueprints to verified reality, every design is kept modular, grounded, and complete.",
            ),
            (DomainCategory::Engineering, _) => (
                format!("Systems Drafting Table — {}", anchor),
                "At the chief architect's drafting table, a fresh specification is laid out so every boundary, failure mode, and implementation detail aligns before the first line is finalized.",
            ),
            (DomainCategory::BusinessFinance, _) => (
                format!("Navigator's Strategy Ledger — {}", anchor),
                "In the harbor chartroom, seasoned planners weigh constraints, resources, and measurable outcomes before charting a practical route forward.",
            ),
            _ => (
                format!("Master Practitioner's Field Notebook — {}", anchor),
                "In a sunlit study where practical field craft meets clear reasoning, a concrete problem is examined from first principles all the way to actionable execution.",
            ),
        };

        StoryFrame {
            title,
            chapter1_heading: format!("## Chapter I — Setting & Specialist Role ({})", anchor),
            intro_narrative: setting_intro.to_string(),
            request_bridge: format!("The core commission to fulfill around ({}) is:", anchor),
            method_bridge: format!("To keep execution on ({}) sound from start to finish, plan first and follow these steps:", anchor),
            closing_note: "Format note: the story above is only a brief contextual opening. Every code block, command, number, configuration, formula, and step in your answer should be written plainly and in full so it is immediately usable.".to_string(),
        }
    }
}
