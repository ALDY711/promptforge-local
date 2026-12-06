//! Mesin Cetak Biru Mega (`src/mega_blueprint.rs`) — Pembangkit Prompt Spesifikasi 1.000+ Baris
//! yang Adaptif Lintas 8 Keluarga Domain, Bebas Templat Seragam, dan Anti-Duplikasi Baris.
//!
//! Cara kerja utama:
//! 1. Mengekstrak "DNA Topik" (`TopicDna`) secara langsung dari:
//!    - Naskah segar multi-bab hasil penalaran `Qwen3-0.6B-Q8_0` (heading, poin komponen, rincian),
//!    - Klasifikasi 4-Model Ensemble + 128 skill lokal terlatih yang cocok,
//!    - Entitas terverifikasi (teknologi, platform, alat, angka/kuantitas, batasan negatif, celah),
//!    - Evidence Ledger (`Fakta`, `Asumsi`, `Celah Terbuka`) & hasil pra-telusur workspace.
//! 2. Memetakan domain ke salah satu dari **8 Keluarga Domain yang berbeda total kosakata,
//!    lensa arsitektur, struktur bab, dimensi spesifikasi, skenario tepi, fase kerja, dan kasus ujinya**.
//! 3. Menggunakan sidik jari deterministik 64-bit (`FNV-1a` atas topik + domain + arketipe + `variation_seed`)
//!    untuk memvariasikan lensa analisis, urutan penekanan, serta formulasi perintah kerja sehingga:
//!    - Dua topik berbeda menghasilkan struktur dan isi yang benar-benar berlainan,
//!    - Dua topik berbeda di dalam domain yang SAMA pun menghasilkan spesifikasi unik per konsep,
//!    - Di dalam satu dokumen 1.000+ baris tidak ada baris isi berulang/spam (`HashSet` deduplikasi),
//!    - Seluruh 6 format (`Markdown`, `Xml`, `Hikayat`, `SystemUser`, `Costar`, `Json`) 100% valid.

use std::collections::HashSet;

use crate::json::JsonValue;
use crate::knowledge::{get_archetype_playbook, get_domain_blueprint};
use crate::types::{
    ClassificationResult, ComplianceReport, ExtractedEntities, OptimizeRequest, PromptDepth,
    PromptFormat, ThinkingTrace, WorkspaceScanReport,
};

/// Menghitung target jumlah baris minimum untuk sebuah permintaan.
/// Mengembalikan `0` jika permintaan bukan `PromptDepth::Mega` dan tidak menyetel `min_lines`.
pub fn resolve_target_lines(req: &OptimizeRequest) -> usize {
    if req.min_lines > 0 {
        req.min_lines.clamp(120, 5000)
    } else if req.depth == PromptDepth::Mega {
        1080
    } else {
        0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DomainFamily {
    AppMobileWeb,
    SystemsBackendSec,
    CulinaryLifestyle,
    BusinessFinance,
    AiDataScience,
    HardwareEmbedded,
    CreativeGameMedia,
    KnowledgeOpsGeneral,
}

impl DomainFamily {
    fn from_domain(domain: &str) -> Self {
        match domain {
            "mobile_android_ios" | "frontend_ui" => Self::AppMobileWeb,
            "software_engineering"
            | "systems_and_re"
            | "security_hardening"
            | "devops_infra"
            | "debugging_diagnostics"
            | "automation_scripting" => Self::SystemsBackendSec,
            "culinary_lifestyle" => Self::CulinaryLifestyle,
            "business_marketing" | "finance_accounting" => Self::BusinessFinance,
            "data_ai_quant" | "science_math_research" => Self::AiDataScience,
            "hardware_iot_embedded" => Self::HardwareEmbedded,
            "creative_story_media" | "game_design_dev" => Self::CreativeGameMedia,
            _ => Self::KnowledgeOpsGeneral,
        }
    }

    fn lenses(self, is_id: bool) -> [&'static str; 4] {
        match (self, is_id) {
            (Self::AppMobileWeb, true) => [
                "Ketahanan Offline-First & Pengoperasian Harian Cepat di Perangkat Nyata",
                "Antarmuka Ergonomis Satu Tangan, Responsif Layar Kompak & Bebas Friksi",
                "Integritas Data Lokal, Pencatatan Audit Rapi & Pemulihan Aman Pasca-Crash",
                "Efisiensi Memori/Baterai pada Perangkat Menengah-Bawah & Navigasi Jernih",
            ],
            (Self::AppMobileWeb, false) => [
                "Offline-First Field Reliability & Fast Daily Operation on Real Devices",
                "Frictionless Single-Hand Ergonomics & Compact-Viewport Responsiveness",
                "Local Data Integrity, Clean Audit Trails & Crash-Safe Persistence",
                "Low-End Device Memory Efficiency & Predictable State Transitions",
            ],
            (Self::SystemsBackendSec, true) => [
                "Arsitektur Berlapis Tanpa Abstraksi Sia-Sia, Deterministik & Aman Memori",
                "Ketahanan Batas Input, Validasi Kontrak Ketat & Penanganan Kegagalan Terukur",
                "Observabilitas Penuh, Kinerja Latensi Rendah & Kemudahan Audit Kode",
                "Pertahanan Berlapis (Defense-in-Depth), Isolasi Sumber Daya & Rollback Aman",
            ],
            (Self::SystemsBackendSec, false) => [
                "Layered Deterministic Architecture with Explicit Resource Ownership",
                "Strict Boundary Validation, Explicit Contracts & Fault Containment",
                "Full Observability, Low-Latency Throughput & Auditable Internals",
                "Defense-in-Depth Hardening, Least Privilege & Safe Rollback Paths",
            ],
            (Self::CulinaryLifestyle, true) => [
                "Ketepatan Takaran Dapur Rumahan, Aroma Rempah Maksimal & Anti-Gagal",
                "Keseimbangan Rasa Berlapis, Teknik Ekstraksi Bumbu & Kontrol Tekstur",
                "Efisiensi Alat Harian, Substitusi Bahan Pasar Lokal & Konsistensi Porsi",
                "Presisi Waktu & Panas, Indikator Sensorik Jelas serta Penyajian Autentik",
            ],
            (Self::CulinaryLifestyle, false) => [
                "Home-Kitchen Measurement Precision, Bold Aroma Extraction & Foolproof Execution",
                "Layered Flavor Balance, Spice Blooming Technique & Texture Control",
                "Everyday Appliance Efficiency, Local Ingredient Swaps & Portion Scaling",
                "Heat-and-Time Precision, Sensory Checkpoints & Authentic Plating",
            ],
            (Self::BusinessFinance, true) => [
                "Eksekusi Hemat Modal, Validasi Permintaan Cepat & Arus Kas Sehat",
                "Positioning Tajam, Kalkulasi Margin/HPP Transparan & Konversi Terukur",
                "Pertumbuhan Berkelanjutan Berbasis Retensi Pelanggan & Disiplin KPI",
                "Manajemen Risiko Realistis, Skenario Sensitivitas & Skala Operasional Rapi",
            ],
            (Self::BusinessFinance, false) => [
                "Capital-Efficient Execution, Fast Demand Validation & Healthy Cash Flow",
                "Sharp Positioning, Transparent Unit Economics & Measurable Conversion",
                "Retention-Driven Sustainable Growth & Strict KPI Governance",
                "Realistic Risk Controls, Sensitivity Modeling & Operational Discipline",
            ],
            (Self::AiDataScience, true) => [
                "Validitas Metodologis Ketat, Bebas Kebocoran Data & Reproduksibilitas Penuh",
                "Efisiensi Inferensi CPU/Memori Terbatas dengan Evaluasi Statistik Objektif",
                "Analisis Error, Kalibrasi Ketidakpastian & Ketahanan terhadap Data Baru (OOD)",
                "Dari Prinsip Dasar Matematis Menuju Pipeline Eksperimen Terukur",
            ],
            (Self::AiDataScience, false) => [
                "Strict Methodological Rigor, Zero Data Leakage & Full Reproducibility",
                "Resource-Aware Inference Efficiency with Objective Statistical Baselines",
                "Error Taxonomy, Calibration & Out-of-Distribution Robustness",
                "First-Principles Formulation into Measurable Experimental Pipelines",
            ],
            (Self::HardwareEmbedded, true) => [
                "Keamanan Kelistrikan, Margin Daya Konservatif & Ketahanan Lingkungan Nyata",
                "Firmware Non-Blocking Real-Time, Watchdog & Pemulihan Gangguan Bus",
                "Akurasi Pembacaan Sensor, Kalibrasi Lapangan & Filtrasi Derau Sinyal",
                "Dokumentasi Pinout Eksak, BOM Terverifikasi & Prosedur Uji Bangku",
            ],
            (Self::HardwareEmbedded, false) => [
                "Electrical Safety, Conservative Power Margins & Field Durability",
                "Non-Blocking Real-Time Firmware, Watchdog & Bus Fault Recovery",
                "Sensor Calibration Accuracy, Signal Filtering & Drift Compensation",
                "Exact Pinout Verification, Grounded BOM & Bench-Test Procedures",
            ],
            (Self::CreativeGameMedia, true) => [
                "Kedalaman Dunia/Mekanik, Ritme Terjaga & Pengalaman Audiens Memikat",
                "Konsistensi Suara Karakter/Estetika dengan Struktur Dramatis Kokoh",
                "Keseimbangan Tantangan, Umpan Balik Responsif & Daya Ulang Tinggi",
                "Eksekusi Kreatif Berkarakter Tajam Tanpa Klise & Mudah Disunting",
            ],
            (Self::CreativeGameMedia, false) => [
                "Cohesive World/Mechanics Depth, Tight Pacing & High Audience Engagement",
                "Distinctive Voice & Aesthetic Cohesion Anchored in Strong Structure",
                "Balanced Progression, Crisp Feedback Loops & High Replay Value",
                "Original Creative Execution Free of Cliché with Clean Revision Gates",
            ],
            (Self::KnowledgeOpsGeneral, true) => [
                "Kejelasan dari Prinsip Dasar, Langkah Praktis Terukur & Bebas Ambiguitas",
                "Struktur Operasional Tegas, Checklist Kepatuhan & Mitigasi Celah Lapangan",
                "Pendekatan Berbasis Kasus Nyata, Contoh Konkret & Rubrik Evaluasi Mandiri",
                "Sintesis Sistematis yang Mengubah Konsep Kompleks Menjadi Panduan Siap Pakai",
            ],
            (Self::KnowledgeOpsGeneral, false) => [
                "First-Principles Clarity, Measurable Action Steps & Zero Ambiguity",
                "Strict Operational Structure, Compliance Checklists & Gap Mitigation",
                "Case-Driven Instruction, Concrete Examples & Self-Grading Rubrics",
                "Systematic Synthesis Turning Complex Goals into Actionable Playbooks",
            ],
        }
    }

    fn section_titles(self, is_id: bool) -> [&'static str; 6] {
        match (self, is_id) {
            (Self::AppMobileWeb, true) => [
                "Mandat Peran Rekayasa Aplikasi, Konteks Perangkat & Peta Keputusan",
                "Cetak Biru Mendalam Modul Layar, Model Data & Alur Interaksi",
                "Katalog Skenario Tepi Perangkat, Kegagalan Jaringan/Memori & Pemulihan",
                "Peta Jalan Implementasi Bertahap dari Skema Data hingga Rilis Perangkat",
                "Matriks Uji Antarmuka, Integritas Penyimpanan Lokal & Kasus Regresi",
                "Standar Kode Siap Produksi, Audit Mandiri & Kontrak Format Jawaban",
            ],
            (Self::SystemsBackendSec, true) => [
                "Mandat Arsitektur Sistem, Batasan Keamanan & Daftar Fakta Terverifikasi",
                "Spesifikasi Rinci Subsistem, Kontrak Antarmuka & Manajemen Sumber Daya",
                "Matriks Mode Kegagalan, Ancaman Batas Input & Protokol Isolasi/Rollback",
                "Urutan Konstruksi Sistem Bertahap, Benchmark & Penguatan Produksi",
                "Suite Kasus Uji Deterministik, Uji Beban & Verifikasi Keamanan",
                "Protokol Audit Kode, Bukti Empiris & Struktur Keluaran Wajib",
            ],
            (Self::CulinaryLifestyle, true) => [
                "Mandat Kuliner, Profil Cita Rasa Sasaran & Kalibrasi Alat/Porsi",
                "Bedah Mendalam Bahan, Bumbu, Rempah & Teknik Pengolahan Per Unsur",
                "Klinik Penyelamatan Dapur: Diagnosa Kegagalan Masak & Koreksi Cepat",
                "Linimasa Persiapan hingga Penyajian (Tahap Pra-Masak, Masak & Finishing)",
                "Matriks Evaluasi Sensorik, Uji Kematangan & Panduan Penyesuaian Porsi",
                "Standar Penyajian Kartu Resep, Substitusi Lokal & Verifikasi Akhir",
            ],
            (Self::BusinessFinance, true) => [
                "Mandat Strategi Usaha, Pemetaan Pasar & Batasan Modal/Risiko",
                "Bedah Pilar Operasional, Struktur Biaya/Margin & Mesin Pertumbuhan",
                "Analisis Risiko Pasar, Kebocoran Kas & Rencana Kontinjensi Skenario Buruk",
                "Peta Jalan Eksekusi Bertahap (Fondasi, Validasi, Traksi & Skala)",
                "Matriks Pengukuran KPI, Simulasi Angka & Gerbang Evaluasi Mingguan",
                "Standar Dokumen Keputusan, Asumsi Finansial & Susunan Laporan Akhir",
            ],
            (Self::AiDataScience, true) => [
                "Mandat Riset & Rekayasa Model, Formulasi Masalah & Disiplin Data",
                "Spesifikasi Komponen Pipeline, Fitur, Arsitektur & Protokol Evaluasi",
                "Katalog Risiko Bias, Data Leakage, Overfitting & Penanganan Kasus OOD",
                "Tahapan Eksperimen Terkontrol dari Baseline hingga Ablasi & Validasi",
                "Matriks Uji Statistik, Reproduksibilitas & Verifikasi Batas Numerik",
                "Standar Pelaporan Temuan Ilmiah, Batasan Validitas & Format Keluaran",
            ],
            (Self::HardwareEmbedded, true) => [
                "Mandat Rekayasa Perangkat Keras, Spesifikasi Kelistrikan & Batas Daya",
                "Bedah Subsistem Sensor, Pinout/Bus, Rangkaian & Modul Firmware",
                "Analisis Kegagalan Fisik (Brownout, Derau, Putus Bus) & Proteksi",
                "Tahapan Perakitan, Flashing Firmware, Kalibrasi & Uji Bangku",
                "Matriks Pengukuran Sinyal, Uji Ketahanan Termal & Checklist Keselamatan",
                "Standar Dokumentasi Skematik, BOM & Susunan Panduan Teknis Akhir",
            ],
            (Self::CreativeGameMedia, true) => [
                "Mandat Kreatif, Premis Inti, Audiens Sasaran & Kompas Estetika",
                "Bedah Elemen Dunia, Karakter/Mekanik, Konflik & Ritme Pengalaman",
                "Antisipasi Jebakan Klise, Lubang Alur/Keseimbangan & Rencana Revisi",
                "Alur Produksi Kreatif dari Konsep Inti hingga Naskah/Prototipe Utuh",
                "Matriks Uji Keterlibatan Audiens, Konsistensi Nada & Kontrol Mutu",
                "Standar Penyuntingan Akhir, Format Penyampaian & Verifikasi Keutuhan",
            ],
            (Self::KnowledgeOpsGeneral, true) => [
                "Mandat Keahlian, Pemetaan Tujuan Inti & Inventaris Fakta vs Asumsi",
                "Penjabaran Mendalam Pilar Materi, Mekanisme Kerja & Prosedur Rinci",
                "Identifikasi Celah Lapangan, Salah Kaprah Umum & Strategi Mitigasi",
                "Urutan Penerapan Bertahap dari Dasar hingga Penguasaan & Evaluasi",
                "Matriks Pemeriksaan Pemahaman, Contoh Kasus & Kriteria Keberhasilan",
                "Standar Kualitas Dokumen Final, Verifikasi Mandiri & Struktur Keluaran",
            ],
            (_, false) => [
                "Specialist Mandate, Field Context & Verified Fact-vs-Assumption Map",
                "Deep Module-by-Module Functional & Technical Specifications",
                "Real-World Edge Cases, Failure Modes & Concrete Recovery Protocols",
                "Phased Execution Roadmap from Foundation to Production Verification",
                "Structured Test Matrix, Measurable Acceptance Checks & Regression Gates",
                "Quality Governance, Chain-of-Verification & Required Deliverable Contract",
            ],
        }
    }

    fn component_dimensions(self, is_id: bool) -> [&'static str; 6] {
        match (self, is_id) {
            (Self::AppMobileWeb, true) => [
                "Alur Layar & Interaksi Pengguna",
                "Struktur Data & Penyimpanan Lokal",
                "Validasi Masukan & Integritas State",
                "Perilaku Offline & Pemulihan Proses",
                "Ergonomi Layar Kompak & Kecepatan Respon",
                "Privasi Data, Cadangan & Bukti Kerja",
            ],
            (Self::SystemsBackendSec, true) => [
                "Kontrak Antarmuka & Skema Data",
                "Alur Eksekusi Internal & Konkurensi",
                "Validasi Batas & Keamanan Input",
                "Penanganan Galat & Pemulihan Aman",
                "Target Kinerja, Memori & Observabilitas",
                "Kriteria Bukti Uji & Anti-Regresi",
            ],
            (Self::CulinaryLifestyle, true) => [
                "Standar Bahan & Kalibrasi Takaran Porsi",
                "Urutan Persiapan & Pengolahan Bumbu",
                "Pengaturan Panas, Waktu & Alat Memasak",
                "Tanda Sensorik (Aroma, Warna, Tekstur)",
                "Substitusi Bahan Lokal & Penyesuaian Rasa",
                "Titik Rawan Gagal & Langkah Penyelamatan",
            ],
            (Self::BusinessFinance, true) => [
                "Sasaran Strategis & Segmen Pelanggan",
                "Struktur Biaya, Margin & Implikasi Kas",
                "Mekanisme Eksekusi Kanal & Operasional",
                "Metrik Kinerja (KPI) & Target Terukur",
                "Skenario Risiko & Rencana Penyesuaian",
                "Artefak Keputusan & Bukti Pencapaian",
            ],
            (Self::AiDataScience, true) => [
                "Definisi Matematis & Skema Variabel",
                "Pra-Pemrosesan & Pencegahan Kebocoran Data",
                "Mekanisme Algoritma & Parameter Kunci",
                "Metrik Evaluasi & Baseline Pembanding",
                "Ketahanan terhadap Noise & Data OOD",
                "Reproduksibilitas & Batasan Validitas",
            ],
            (Self::HardwareEmbedded, true) => [
                "Pemetaan Pinout, Tegangan & Bus Sinyal",
                "Spesifikasi Komponen & Margin Daya",
                "Logika Firmware, Timing & Interrupt",
                "Kalibrasi Pembacaan & Filter Derau",
                "Proteksi Gangguan Fisik & Fail-Safe",
                "Prosedur Uji Bangku & Nilai Referensi",
            ],
            (Self::CreativeGameMedia, true) => [
                "Peran Naratif/Mekanik & Daya Tarik Inti",
                "Detail Visual/Auditori/Interaksi Khas",
                "Dinamika Konflik, Ritme & Eskalasi",
                "Konsistensi Aturan Dunia & Karakter",
                "Pencegahan Klise & Ketimpangan Pengalaman",
                "Kriteria Penyuntingan & Keluaran Utuh",
            ],
            (Self::KnowledgeOpsGeneral, true) => [
                "Prinsip Dasar & Definisi Operasional",
                "Langkah Penerapan Konkret di Lapangan",
                "Prasyarat, Sumber Daya & Batas Berlaku",
                "Kesalahan Umum yang Sering Terjadi",
                "Contoh Nyata & Indikator Keberhasilan",
                "Daftar Periksa Evaluasi & Tindak Lanjut",
            ],
            (_, false) => [
                "Operational Purpose & Input Contract",
                "Core Mechanics, Structure & Rules",
                "Boundary Validation & Invariants",
                "Failure Detection & Safe Recovery",
                "Measurable Output & Acceptance Criteria",
                "Common Pitfalls & Verification Evidence",
            ],
        }
    }

    fn artifact_and_guard_labels(self, is_id: bool) -> (&'static str, &'static str) {
        match (self, is_id) {
            (Self::AppMobileWeb, true) => ("Kontrak Layar & Data", "Uji Ketahanan Perangkat"),
            (Self::SystemsBackendSec, true) => ("Kontrak Sistem & Kode", "Pengaman Batas & Memori"),
            (Self::CulinaryLifestyle, true) => ("Takaran & Indikator Rasa", "Pencegahan Gagal Masak"),
            (Self::BusinessFinance, true) => ("Target Angka & Strategi", "Pengaman Kas & Margin"),
            (Self::AiDataScience, true) => ("Protokol Eksperimen & Metrik", "Pencegahan Bias & Leakage"),
            (Self::HardwareEmbedded, true) => ("Nilai Ukur & Wiring Eksak", "Proteksi Rangkaian & Daya"),
            (Self::CreativeGameMedia, true) => ("Eksekusi Adegan / Mekanik", "Penjaga Ritme & Anti-Klise"),
            (Self::KnowledgeOpsGeneral, true) => ("Langkah Terapan & Contoh", "Pencegahan Salah Kaprah"),
            (_, false) => ("Concrete Deliverable Spec", "Failure Guard & Pass Gate"),
        }
    }

    /// Frasa kriteria bukti & satuan ukur khas per keluarga domain agar tidak ada kalimat generik lintas bidang.
    fn proof_metric_phrase(self, is_id: bool) -> &'static str {
        match (self, is_id) {
            (Self::AppMobileWeb, true) => "nol kehilangan data lokal, respons antarmuka layar kompak mulus, dan konsistensi state pasca-restart",
            (Self::SystemsBackendSec, true) => "kompilasi bersih, nol kebocoran memori/handle, validasi batas ketat, dan pemulihan galat terukur",
            (Self::CulinaryLifestyle, true) => "tingkat kematangan merata, aroma rempah keluar penuh, takaran porsi akurat, dan rasa seimbang",
            (Self::BusinessFinance, true) => "margin bersih sehat, rasio konversi realistis, titik impas terhitung jelas, dan arus kas terlindungi",
            (Self::AiDataScience, true) => "skor validasi silang bebas leakage, latensi & RSS sesuai batas, serta perilaku aman pada input OOD",
            (Self::HardwareEmbedded, true) => "tegangan rel stabil, bacaan sensor terkalibrasi, bebas hang bus, dan proteksi daya aktif",
            (Self::CreativeGameMedia, true) => "ritme adegan/mekanik memikat, kontinuitas aturan terjaga, bebas klise, dan pengalaman utuh",
            (Self::KnowledgeOpsGeneral, true) => "langkah kerja bebas ambigu, contoh konkret dapat ditiru langsung, dan indikator evaluasi objektif",
            (_, false) => "reproducible evidence, explicit boundary enforcement, and zero unverified assumptions",
        }
    }

    fn fallback_facets(self, subject: &str, is_id: bool) -> Vec<(String, &'static str)> {
        let s = subject;
        match (self, is_id) {
            (Self::AppMobileWeb, true) => vec![
                (format!("Peta Alur Layar Utama & Navigasi Cepat untuk {}", s), "UX & Navigasi"),
                (format!("Skema Tabel Lokal, Relasi Entitas & Indeks Pencarian {}", s), "Model Data"),
                (format!("Pencatatan Transaksi Inti, Perubahan Status & Riwayat {}", s), "Alur Inti"),
                (format!("Penanganan Pembaruan Parsial, Pembatalan & Koreksi Data {}", s), "Integritas Transaksi"),
                (format!("Pencarian Instan, Filter Status & Pengurutan Prioritas {}", s), "Penemuan Data"),
                (format!("Mekanisme Pengingat, Notifikasi & Penanda Jatuh Tempo {}", s), "Notifikasi"),
                (format!("Penyimpanan Offline-First, Antrean Tulis & Anti-Kehilangan Data {}", s), "Persistensi"),
                (format!("Validasi Formulir Ketat, Pencegahan Entri Ganda & Format Input {}", s), "Validasi"),
                (format!("Ringkasan Harian, Rekapitulasi Total & Laporan Cepat {}", s), "Pelaporan"),
                (format!("Pencadangan Lokal, Ekspor-Impor Berkas & Pemulihan Perangkat Baru {}", s), "Backup & Restore"),
                (format!("Optimasi Tampilan Layar Kompak, Kontras & Aksesibilitas Satu Tangan {}", s), "Desain Kompak"),
                (format!("Kontrol Akses Lokal, Kunci Layar & Privasi Data Pengguna {}", s), "Keamanan Lokal"),
                (format!("Penanganan Status Kosong, Memuat, Galat & Pemulihan Ramah Pengguna {}", s), "State UI"),
                (format!("Strategi Migrasi Versi Skema & Uji Kompatibilitas Perangkat {}", s), "Pemeliharaan"),
                (format!("Mekanisme Pencatatan Log Diagnostik Lokal & Penelusuran Bug {}", s), "Diagnostik"),
                (format!("Panduan Arsitektur Folder, Kode Inti & Verifikasi Build Rilis {}", s), "Implementasi"),
            ],
            (Self::SystemsBackendSec, true) => vec![
                (format!("Arsitektur Modul Berlapis & Pemisahan Tanggung Jawab {}", s), "Arsitektur"),
                (format!("Kontrak Protokol, Skema Payload & Validasi Batas Input {}", s), "Kontrak API"),
                (format!("Manajemen Memori, Siklus Hidup Resource & Cleanup RAII {}", s), "Resource"),
                (format!("Konkurensi, Sinkronisasi Thread & Pencegahan Race Condition {}", s), "Konkurensi"),
                (format!("Persistensi Atomik, Konsistensi Berkas & Pemulihan Crash {}", s), "Storage"),
                (format!("Hierarki Error Terstruktur, Kode Status & Pesan Diagnostik {}", s), "Error Handling"),
                (format!("Pengerasan Keamanan, Sanitasi Masukan & Prinsip Hak Minimal {}", s), "Keamanan"),
                (format!("Batas Laju, Timeout, Backpressure & Ketahanan Beban Puncak {}", s), "Resiliensi"),
                (format!("Konfigurasi Terpusat, Lingkungan Eksekusi & Validasi Startup {}", s), "Konfigurasi"),
                (format!("Logging Terstruktur, Metrik Latensi & Jejak Audit Operasi {}", s), "Observabilitas"),
                (format!("Optimasi Jalur Panas (Hot Path), Alokasi & Profil CPU/Memori {}", s), "Performa"),
                (format!("Kompatibilitas Mundur, Versioning Kontrak & Strategi Migrasi {}", s), "Evolusi"),
                (format!("Rangkaian Uji Unit, Integrasi End-to-End & Kasus Batas {}", s), "Pengujian"),
                (format!("Otomasi Build Rilis, Pemeriksaan Statis & Prosedur Deployment {}", s), "Operasional"),
                (format!("Strategi Rollback Cepat & Verifikasi Kesehatan Layanan {}", s), "Pemulihan"),
                (format!("Dokumentasi Teknis, Peta File & Bukti Verifikasi Empiris {}", s), "Dokumentasi"),
            ],
            (Self::CulinaryLifestyle, true) => vec![
                (format!("Pemilihan Bahan Utama Berkualitas & Standar Kesegaran {}", s), "Seleksi Bahan"),
                (format!("Kalibrasi Takaran Presisi (Gram, Ml, Sdm) Sesuai Porsi {}", s), "Takaran Porsi"),
                (format!("Komposisi Rempah Utuh & Rasio Keseimbangan Aromatik {}", s), "Rempah Utuh"),
                (format!("Racikan Bumbu Halus, Media Tumis & Teknik Penghalusan {}", s), "Bumbu Halus"),
                (format!("Persiapan Pra-Masak: Pencucian, Pemotongan & Penghilangan Bau {}", s), "Pra-Masak"),
                (format!("Rasio Cairan, Kaldu & Waktu Perendaman agar Tekstur Tepat {}", s), "Kalibrasi Cairan"),
                (format!("Tahap Menumis Bumbu hingga Tanak & Ekstraksi Minyak Rempah {}", s), "Ekstraksi Aroma"),
                (format!("Pengempukan Protein & Penguncian Sari Rasa ke Bahan Utama {}", s), "Pengolahan Inti"),
                (format!("Kontrol Suhu, Siklus Alat Memasak & Manajemen Uap {}", s), "Kontrol Alat"),
                (format!("Indikator Sensorik Per Menit (Aroma, Warna, Bunyi, Tekstur) {}", s), "Sensorik"),
                (format!("Teknik Mengaduk, Istirahat (Resting) & Pencegahan Kerak Gosong {}", s), "Finishing"),
                (format!("Koreksi Rasa Akhir (Gurih, Asin, Manis, Hangat Rempah) {}", s), "Koreksi Rasa"),
                (format!("Peta Substitusi Bahan Lokal Tanpa Mengorbankan Karakter {}", s), "Substitusi"),
                (format!("Pelengkap Pendamping, Taburan & Penataan Penyajian {}", s), "Penyajian"),
                (format!("Penyelamatan Cepat Saat Gagal (Lembek, Keras, Hambar, Gosong) {}", s), "Troubleshooting"),
                (format!("Penyimpanan Sisa, Pemanasan Ulang & Skala Porsi Besar {}", s), "Penyimpanan"),
            ],
            (Self::BusinessFinance, true) => vec![
                (format!("Pemetaan Persona Pelanggan, Masalah Nyata & Daya Beli {}", s), "Riset Pasar"),
                (format!("Proposisi Nilai Unik, Diferensiasi & Posisi Harga {}", s), "Positioning"),
                (format!("Struktur Modal Awal, HPP Rinci & Perhitungan Margin Kotor {}", s), "Unit Economics"),
                (format!("Proyeksi Arus Kas, Titik Impas (BEP) & Kebutuhan Kas Cadangan {}", s), "Keuangan"),
                (format!("Arsitektur Penawaran Produk/Paket & Strategi Bundling {}", s), "Produk"),
                (format!("Strategi Kanal Akuisisi Utama & Optimasi Biaya Perolehan {}", s), "Akuisisi"),
                (format!("Sistem Konten Berkonversi, Hook Pesan & Bukti Sosial {}", s), "Konten"),
                (format!("Alur Konversi Penjualan, Skrip Tindak Lanjut & Penutupan {}", s), "Penjualan"),
                (format!("Program Retensi, Pembelian Berulang & Rujukan Pelanggan {}", s), "Retensi"),
                (format!("Alur Operasional Harian, Pemasok & Kontrol Kualitas Layanan {}", s), "Operasional"),
                (format!("Pencatatan Pembukuan Harian, Laba Rugi & Kontrol Piutang {}", s), "Akuntansi"),
                (format!("Kalender Eksekusi 30-60-90 Hari & Pembagian Prioritas {}", s), "Eksekusi"),
                (format!("Dasbor KPI Mingguan, Metrik Konversi & Ambang Evaluasi {}", s), "KPI"),
                (format!("Simulasi Skenario Pesimis, Realistis & Optimis {}", s), "Sensitivitas"),
                (format!("Mitigasi Risiko Pasar, Kompetitor & Gangguan Pasokan {}", s), "Manajemen Risiko"),
                (format!("Rencana Pertumbuhan Skala & Kriteria Ekspansi Terukur {}", s), "Skalabilitas"),
            ],
            (Self::AiDataScience, true) => vec![
                (format!("Formulasi Masalah Matematis, Variabel & Fungsi Objektif {}", s), "Formulasi"),
                (format!("Inventaris Data, Skema Fitur & Audit Kualitas Sampel {}", s), "Data"),
                (format!("Protokol Pemisahan Train/Val/Test & Pencegahan Data Leakage {}", s), "Validasi Data"),
                (format!("Rekayasa Fitur, Representasi Vektor & Normalisasi Skala {}", s), "Fitur"),
                (format!("Model Baseline Sederhana sebagai Pembanding Objektif {}", s), "Baseline"),
                (format!("Arsitektur Model Inti, Kapasitas Parameter & Regularisasi {}", s), "Arsitektur"),
                (format!("Strategi Pelatihan, Jadwal Learning Rate & Konvergensi {}", s), "Pelatihan"),
                (format!("Evaluasi Statistik Berlapis (CV, Interval Kepercayaan, Matriks) {}", s), "Evaluasi"),
                (format!("Analisis Error Mendalam, Bias Kelas & Sampel Sulit {}", s), "Error Analysis"),
                (format!("Deteksi & Penanganan Input Di Luar Distribusi (OOD) {}", s), "Ketahanan OOD"),
                (format!("Studi Ablasi untuk Membuktikan Kontribusi Tiap Komponen {}", s), "Ablasi"),
                (format!("Optimasi Latensi Inferensi, Kuantisasi & Anggaran Memori {}", s), "Efisiensi"),
                (format!("Kalibrasi Probabilitas & Ambang Keputusan Operasional {}", s), "Kalibrasi"),
                (format!("Reproduksibilitas Eksperimen, Seed & Pencatatan Artefak {}", s), "Reproduksibilitas"),
                (format!("Pemantauan Drift Data & Siklus Pelatihan Ulang {}", s), "Monitoring"),
                (format!("Batasan Validitas, Asumsi Statistik & Dokumentasi Hasil {}", s), "Pelaporan"),
            ],
            (Self::HardwareEmbedded, true) => vec![
                (format!("Diagram Blok Sistem & Arsitektur Kelistrikan {}", s), "Arsitektur HW"),
                (format!("Pemetaan Pinout Mikrokontroler, GPIO & Bus (I2C/SPI/UART) {}", s), "Pinout & Bus"),
                (format!("Daftar Komponen (BOM), Nilai Resistor/Kapasitor & Alternatif {}", s), "BOM"),
                (format!("Catu Daya, Regulator Tegangan, Decoupling & Anggaran Arus {}", s), "Daya"),
                (format!("Antarmuka Sensor/Aktuator, Level Shifter & Impedansi {}", s), "Antarmuka"),
                (format!("Arsitektur Firmware Non-Blocking & State Machine Utama {}", s), "Firmware"),
                (format!("Penanganan Interrupt (ISR), Timer & Watchdog Anti-Hang {}", s), "Real-Time"),
                (format!("Kalibrasi Sensor, Kompensasi Suhu & Filter Derau Sinyal {}", s), "Kalibrasi"),
                (format!("Protokol Komunikasi, Checksum & Pemulihan Putus Koneksi {}", s), "Komunikasi"),
                (format!("Antarmuka Tampilan/Alarm Lokal & Umpan Balik Operator {}", s), "HMI Lokal"),
                (format!("Proteksi Fisik: Polaritas Terbalik, Short, ESD & Brownout {}", s), "Proteksi"),
                (format!("Penyimpanan Non-Volatil (EEPROM/Flash) & Konfigurasi Aman {}", s), "Memori NV"),
                (format!("Manajemen Termal, Tata Letak Kabel & Reduksi Interferensi {}", s), "Fisik & EMI"),
                (format!("Prosedur Pemeriksaan Awal (Continuity & Power-Up Smoke Test) {}", s), "Uji Awal"),
                (format!("Pengujian Bangku, Akurasi Sensor & Uji Beban Jangka Panjang {}", s), "Uji Bangku"),
                (format!("Checklist Keselamatan, Pemeliharaan & Pemecahan Masalah {}", s), "Diagnostik HW"),
            ],
            (Self::CreativeGameMedia, true) => vec![
                (format!("Premis Inti, Hook Pembuka & Janji Pengalaman {}", s), "Premis"),
                (format!("Arsitektur Dunia, Aturan Main & Batas Realitas {}", s), "Dunia/Mekanik"),
                (format!("Profil Tokoh/Entitas Utama, Motivasi & Kelemahan Khas {}", s), "Karakter"),
                (format!("Struktur Konflik Berlapis & Eskalasi Ketegangan {}", s), "Konflik"),
                (format!("Peta Babak/Level, Ritme (Pacing) & Titik Balik Kunci {}", s), "Struktur"),
                (format!("Gaya Bahasa, Suara Unik, Estetika Visual & Nuansa Audio {}", s), "Estetika"),
                (format!("Sistem Umpan Balik, Interaksi & Kepuasan Audiens/Pemain {}", s), "Pengalaman"),
                (format!("Keseimbangan Kurva Kesulitan / Emosi & Variasi Skenario {}", s), "Keseimbangan"),
                (format!("Detail Pendukung, Simbolisme & Konsistensi Kontinuitas {}", s), "Kontinuitas"),
                (format!("Pencegahan Klise, Lubang Alur & Momen Membosankan {}", s), "Anti-Klise"),
                (format!("Rancangan Adegan/Loop Inti Kunci dengan Contoh Konkret {}", s), "Eksekusi Inti"),
                (format!("Penutupan Berkesan, Resolusi & Resonansi Jangka Panjang {}", s), "Resolusi"),
                (format!("Adaptasi Format Media & Kendala Durasi/Ruang {}", s), "Format Media"),
                (format!("Rubrik Uji Baca/Playtest & Pengumpulan Umpan Balik {}", s), "Uji Audiens"),
                (format!("Panduan Revisi Terstruktur & Pemangkasan Bagian Lemah {}", s), "Penyuntingan"),
                (format!("Paket Keluaran Final Siap Produksi/Publikasi {}", s), "Finalisasi"),
            ],
            (Self::KnowledgeOpsGeneral, true) => vec![
                (format!("Peta Tujuan Akhir, Audiens Sasaran & Prasyarat {}", s), "Tujuan"),
                (format!("Landasan Prinsip Dasar, Definisi Kunci & Kerangka Berpikir {}", s), "Fondasi"),
                (format!("Struktur Pilar Utama & Pemecahan Topik Secara Bertahap {}", s), "Struktur"),
                (format!("Prosedur Operasional Konkret & Urutan Langkah Kerja {}", s), "Prosedur"),
                (format!("Sumber Daya, Alat Bantu & Bahan Referensi Pendukung {}", s), "Sumber Daya"),
                (format!("Studi Kasus Nyata & Ilustrasi Penerapan Sehari-Hari {}", s), "Contoh Nyata"),
                (format!("Identifikasi Kesalahan Umum, Ambiguitas & Salah Kaprah {}", s), "Anti-Pola"),
                (format!("Batasan Ruang Lingkup, Pengecualian & Kepatuhan Aturan {}", s), "Batasan"),
                (format!("Latihan Aktif, Skenario Simulasi & Tugas Praktik {}", s), "Latihan"),
                (format!("Indikator Keberhasilan, Metrik Capaian & Rubrik Nilai {}", s), "Evaluasi"),
                (format!("Penyesuaian untuk Berbagai Tingkat Kemampuan/Kondisi {}", s), "Adaptasi"),
                (format!("Rencana Tindak Lanjut, Jadwal Pengulangan & Penguatan {}", s), "Kontinuitas"),
                (format!("Daftar Periksa Verifikasi Mandiri Sebelum Selesai {}", s), "Checklist"),
                (format!("Ringkasan Eksekutif & Peta Keputusan Cepat {}", s), "Ringkasan"),
                (format!("Penanganan Pertanyaan Kritis & Skenario Pengecualian {}", s), "Kasus Khusus"),
                (format!("Kontrak Format Penyajian Dokumen Akhir Siap Pakai {}", s), "Format Final"),
            ],
            (_, false) => vec![
                (format!("Core Role Framing & Scope Boundaries for {}", s), "Mandate"),
                (format!("Primary Component Architecture & Interactions for {}", s), "Architecture"),
                (format!("Concrete Specifications, Parameters & Units for {}", s), "Specifications"),
                (format!("Primary Workflow & Step-by-Step Execution for {}", s), "Workflow"),
                (format!("Input Validation, Invariants & Safety Checks for {}", s), "Validation"),
                (format!("Data/Resource Representation & State Lifecycle for {}", s), "State"),
                (format!("Constraint Enforcement & Negative Boundaries for {}", s), "Constraints"),
                (format!("Real-World Edge Cases & Exception Handling for {}", s), "Edge Cases"),
                (format!("Performance, Efficiency & Practical Trade-Offs for {}", s), "Trade-Offs"),
                (format!("Troubleshooting Matrix & Fast Recovery Procedures for {}", s), "Recovery"),
                (format!("Concrete Examples & Anti-Pattern Comparisons for {}", s), "Examples"),
                (format!("Phased Delivery Milestones & Readiness Gates for {}", s), "Roadmap"),
                (format!("Structured Test & Verification Protocol for {}", s), "Verification"),
                (format!("Observability, Auditability & Measurable Metrics for {}", s), "Metrics"),
                (format!("Adaptation Across Scale, Variations & Constraints for {}", s), "Scaling"),
                (format!("Final Output Contract & Self-Verification Audit for {}", s), "Deliverable"),
            ],
        }
    }

    fn edge_case_scenarios(self, subject: &str, is_id: bool) -> Vec<(String, &'static str)> {
        let s = subject;
        match (self, is_id) {
            (Self::AppMobileWeb, true) => vec![
                (format!("Perangkat kehilangan daya atau aplikasi ditutup paksa tepat saat menyimpan data {}", s), "Interupsi Tulis"),
                (format!("Pengguna menekan tombol simpan berulang kali secara cepat karena layar melambat pada {}", s), "Double-Submit"),
                (format!("Dua entitas atau pelanggan memiliki nama identik atau sangat mirip di dalam {}", s), "Tabrakan Identitas"),
                (format!("Nominal, kuantitas, atau input angka bernilai nol, negatif, atau kelebihan digit pada {}", s), "Batas Numerik"),
                (format!("Perubahan parsial/cicilan bertahap diikuti transaksi baru pada catatan yang sama di {}", s), "State Parsial"),
                (format!("Aplikasi dibuka berhari-hari tanpa koneksi internet sama sekali pada {}", s), "Offline Penuh"),
                (format!("Ukuran layar HP sangat sempit (320px-384px) dengan ukuran font sistem diperbesar pada {}", s), "Overflow UI"),
                (format!("Pengguna salah memasukkan data lalu perlu mengoreksi tanpa merusak jejak riwayat {}", s), "Koreksi Audit"),
                (format!("Jumlah catatan tumbuh hingga ribuan baris sehingga daftar dan pencarian melambat di {}", s), "Skala Daftar"),
                (format!("Perpindahan ke HP baru atau pemulihan berkas cadangan yang korup/versi lama pada {}", s), "Migrasi Backup"),
                (format!("Izin notifikasi/penyimpanan ditolak pengguna di Android/iOS versi modern pada {}", s), "Izin OS"),
                (format!("Perubahan zona waktu atau jam sistem HP yang tidak sinkron saat mencatat waktu di {}", s), "Drift Waktu"),
            ],
            (Self::SystemsBackendSec, true) => vec![
                (format!("Payload masuk melebihi batas ukuran, terpotong (partial read), atau bukan UTF-8 valid di {}", s), "Input Malformed"),
                (format!("Lonjakan koneksi serentak melebihi batas thread/descriptor yang tersedia pada {}", s), "Exhaustion"),
                (format!("Kegagalan parsial di tengah operasi multi-langkah yang membutuhkan rollback bersih di {}", s), "Partial Failure"),
                (format!("Lock contention atau deadlock ketika beberapa worker mengakses state bersama di {}", s), "Deadlock/Race"),
                (format!("Berkas konfigurasi atau artefak di disk hilang, terkunci, atau rusak sebagian pada {}", s), "Korup Disk"),
                (format!("Percobaan path traversal, injeksi parameter, atau eskalasi akses pada gerbang {}", s), "Batas Keamanan"),
                (format!("Timeout pada dependensi/socket yang menggantung tanpa menutup koneksi pada {}", s), "Hang Socket"),
                (format!("Overflow aritmetika, nilai NaN/Infinity, atau indeks di luar batas array pada {}", s), "Batas Memori"),
                (format!("Shutdown mendadak (SIGTERM/SIGINT) saat antrean pekerjaan masih berjalan di {}", s), "Graceful Stop"),
                (format!("Perbedaan versi skema biner atau format data lama saat pembaruan {}", s), "Schema Drift"),
                (format!("Kebocoran memori/file descriptor perlahan setelah ribuan siklus eksekusi di {}", s), "Resource Leak"),
                (format!("Output kosong atau degenerasi logika pada kasus input ekstrem (kosong/tunggal) di {}", s), "Edge Input"),
            ],
            (Self::CulinaryLifestyle, true) => vec![
                (format!("Bahan utama masih keras/alot atau beraroma kurang sedap saat tahap awal {}", s), "Tekstur & Aroma"),
                (format!("Cairan terlalu banyak sehingga hasil akhir menjadi lembek/berair pada {}", s), "Kelebihan Air"),
                (format!("Cairan terlalu sedikit sehingga bagian tengah masih mentah saat alat selesai di {}", s), "Kurang Cairan"),
                (format!("Bagian dasar panci/alat mulai berkerak atau berbau gosong sebelum matang di {}", s), "Risiko Gosong"),
                (format!("Bumbu belum cukup tanak sehingga rasa terasa langu/mentah pada {}", s), "Bumbu Langu"),
                (format!("Aroma rempah terlalu menyengat/pahit atau sebaliknya terlalu hambar di {}", s), "Imbang Rempah"),
                (format!("Salah satu bahan/rempah khas sulit ditemukan di pasar sekitar untuk {}", s), "Substitusi Bahan"),
                (format!("Porsi perlu digandakan atau dikurangi setengah tanpa merusak rasio bumbu {}", s), "Skala Porsi"),
                (format!("Kapasitas atau daya panas alat memasak di rumah berbeda dari standar pada {}", s), "Variasi Alat"),
                (format!("Rasa terlalu asin atau terlalu berminyak tepat menjelang penyajian {}", s), "Koreksi Akhir"),
                (format!("Hidangan disiapkan beberapa jam sebelumnya dan harus tetap nikmat saat disajikan untuk {}", s), "Tahan Saji"),
                (format!("Sisa makanan perlu disimpan dan dipanaskan ulang tanpa mengering pada {}", s), "Pemanasan Ulang"),
            ],
            (Self::BusinessFinance, true) => vec![
                (format!("Penjualan bulan pertama hanya mencapai 30% dari proyeksi awal pada {}", s), "Traksi Rendah"),
                (format!("Harga bahan baku/pemasok naik mendadak 20-30% yang menekan margin {}", s), "Inflasi HPP"),
                (format!("Biaya iklan/akuisisi pelanggan melampaui batas anggaran tanpa konversi pada {}", s), "CAC Membengkak"),
                (format!("Arus kas tertahan karena piutang macet atau stok menumpuk pada {}", s), "Kas Ketat"),
                (format!("Kompetitor langsung memotong harga secara agresif di segmen {}", s), "Perang Harga"),
                (format!("Lonjakan pesanan mendadak melampaui kapasitas produksi/pengiriman {}", s), "Bottleneck"),
                (format!("Komplain pelanggan atau ulasan negatif menyebar di media sosial terkait {}", s), "Krisis Reputasi"),
                (format!("Ketergantungan penuh pada satu pemasok atau satu kanal penjualan untuk {}", s), "Single Point"),
                (format!("Musim sepi (low season) yang menurunkan permintaan berulang pada {}", s), "Musiman"),
                (format!("Pencampuran uang pribadi dengan kas usaha yang mengaburkan laba riil {}", s), "Disiplin Kas"),
                (format!("Tingkat pembelian ulang (repeat order) rendah pasca-promo pertama di {}", s), "Retensi Lemah"),
                (format!("Perubahan algoritma platform atau aturan biaya admin marketplace pada {}", s), "Risiko Kanal"),
            ],
            (Self::AiDataScience, true) => vec![
                (format!("Kebocoran data antara tahap pra-pemrosesan/fitur dan set validasi pada {}", s), "Data Leakage"),
                (format!("Ketidakseimbangan kelas ekstrem yang membuat akurasi mentah menipu pada {}", s), "Class Imbalance"),
                (format!("Input produksi berasal dari distribusi/bahasa baru (OOD) yang belum dilihat {}", s), "OOD Shift"),
                (format!("Overfitting pada data latih kecil sehingga performa turun tajam di uji nyata {}", s), "Overfitting"),
                (format!("Nilai hilang, outlier ekstrem, atau label korup di dalam dataset {}", s), "Data Kotor"),
                (format!("Keterbatasan RAM/CPU yang memicu swap thrashing atau OOM saat menjalankan {}", s), "Batas Memori"),
                (format!("Ketidakstabilan numerik (gradien meledak, log(0), NaN/Inf) pada {}", s), "Stabilitas"),
                (format!("Skor kepercayaan model tidak terkalibrasi (terlalu yakin pada tebakan salah) di {}", s), "Kalibrasi"),
                (format!("Pengulangan loop generatif atau degradasi kualitas akibat kuantisasi rendah di {}", s), "Degradasi Output"),
                (format!("Variasi seed menghasilkan metrik yang berfluktuasi lebar pada {}", s), "Variansi Tinggi"),
                (format!("Perubahan pola data seiring waktu (concept drift) pasca-deploy {}", s), "Concept Drift"),
                (format!("Klaim kinerja tanpa baseline pembanding yang setara pada {}", s), "Bias Evaluasi"),
            ],
            (Self::HardwareEmbedded, true) => vec![
                (format!("Tegangan suplai turun sesaat (brownout) yang memicu reset acak pada {}", s), "Brownout"),
                (format!("Sensor terlepas, kabel longgar, atau bus I2C/SPI macet (bus hang) pada {}", s), "Putus Bus"),
                (format!("Derau elektromagnetik atau pantulan sakelar (bounce) mengacaukan bacaan {}", s), "Noise Sinyal"),
                (format!("Polaritas catu daya terbalik atau hubung singkat saat perakitan {}", s), "Short/Polarity"),
                (format!("Ketidakcocokan level logika 3.3V vs 5V antar modul pada {}", s), "Level Logic"),
                (format!("Firmware terjebak di loop blocking sehingga watchdog tidak di-reset pada {}", s), "Watchdog Hang"),
                (format!("Drift kalibrasi sensor akibat perubahan suhu atau kelembapan jangka panjang di {}", s), "Thermal Drift"),
                (format!("Konsumsi arus puncak aktuator/Wi-Fi melebihi kemampuan regulator pada {}", s), "Arus Puncak"),
                (format!("Keausan flash/EEPROM akibat penulisan konfigurasi terlalu sering di {}", s), "Flash Wear"),
                (format!("Gangguan komunikasi nirkabel/serial dengan paket korup di {}", s), "Paket Korup"),
                (format!("Pemanasan berlebih pada komponen daya di dalam casing tertutup {}", s), "Overheat"),
                (format!("Kegagalan alarm/indikator lokal saat kondisi ambang bahaya tercapai di {}", s), "Fail-Safe"),
            ],
            (Self::CreativeGameMedia, true) => vec![
                (format!("Pembukaan terlalu lambat sehingga audiens/pemain kehilangan minat pada {}", s), "Hook Lemah"),
                (format!("Tindakan karakter atau aturan dunia terasa tidak konsisten di tengah {}", s), "Kontinuitas"),
                (format!("Lonjakan kesulitan atau konflik terasa dipaksakan tanpa persiapan pada {}", s), "Pacing Patah"),
                (format!("Penggunaan kiasan/pola klise yang membuat hasil terasa generik pada {}", s), "Klise"),
                (format!("Bagian tengah kehilangan ketegangan dan hanya berputar di tempat pada {}", s), "Mid-Sag"),
                (format!("Terlalu banyak istilah/eksposisi sekaligus sehingga membingungkan audiens {}", s), "Info Dump"),
                (format!("Strategi dominan/monoton merusak variasi pengalaman dalam {}", s), "Imbalance"),
                (format!("Nada emosional melompat drastis tanpa jembatan transisi pada {}", s), "Tone Clash"),
                (format!("Penutup terburu-buru dan menyisakan benang merah utama menggantung di {}", s), "Ending Lemah"),
                (format!("Umpan balik visual/verbal terlalu samar sehingga audiens salah menangkap maksud {}", s), "Signaling"),
                (format!("Kendala durasi/panjang konten memaksa pemadatan tanpa merusak inti {}", s), "Batas Ruang"),
                (format!("Pengulangan struktur adegan/kalimat yang monoton lintas bab pada {}", s), "Monotoni"),
            ],
            (Self::KnowledgeOpsGeneral, true) => vec![
                (format!("Pembaca/pelaksana belum memiliki prasyarat dasar yang diasumsikan pada {}", s), "Gap Prasyarat"),
                (format!("Istilah kunci ditafsirkan ganda oleh pihak berbeda saat menerapkan {}", s), "Ambiguitas"),
                (format!("Kondisi lapangan memiliki sumber daya/waktu lebih terbatas dari skenario ideal {}", s), "Batas Sumber"),
                (format!("Salah satu langkah prasyarat gagal atau terlewat di tengah proses {}", s), "Langkah Putus"),
                (format!("Pengecualian aturan khusus muncul di luar kasus standar pada {}", s), "Pengecualian"),
                (format!("Panduan terlalu teoretis tanpa contoh konkret yang bisa langsung ditiru untuk {}", s), "Abstrak"),
                (format!("Terjadi konflik prioritas antara kecepatan eksekusi dan akurasi pada {}", s), "Trade-Off"),
                (format!("Perubahan aturan/konteks eksternal menuntut pembaruan berkala pada {}", s), "Usang"),
                (format!("Tidak ada indikator objektif untuk menilai apakah tahap selesai dengan benar di {}", s), "Tanpa Metrik"),
                (format!("Kelebihan informasi sekaligus membuat pelaksana kewalahan saat mulai {}", s), "Overload"),
                (format!("Ketidakpatuhan pada langkah keselamatan/etika dasar saat menjalankan {}", s), "Kepatuhan"),
                (format!("Sulit mengukur hasil akhir tanpa daftar periksa verifikasi pada {}", s), "Audit Akhir"),
            ],
            (_, false) => vec![
                (format!("Unexpected empty, malformed, or boundary input during {}", s), "Boundary Input"),
                (format!("Mid-process interruption or partial state failure in {}", s), "Interruption"),
                (format!("Resource, memory, time, or capacity ceiling reached during {}", s), "Capacity Limit"),
                (format!("Conflicting identifiers, duplicates, or ambiguous state in {}", s), "Collision"),
                (format!("Environment or tool variation deviating from the assumed baseline in {}", s), "Env Drift"),
                (format!("Silent degradation or uncalibrated assumption inside {}", s), "Silent Drift"),
                (format!("Dependency unavailability or offline operating condition for {}", s), "Offline/Missing"),
                (format!("Human entry error requiring safe undo/correction without data loss in {}", s), "User Error"),
                (format!("Scale jump (10x volume/servings/load) stressing the default design of {}", s), "10x Scale"),
                (format!("Permission, compliance, or safety constraint conflict in {}", s), "Policy Gate"),
                (format!("Version/format incompatibility during migration or reuse of {}", s), "Compatibility"),
                (format!("Missing objective verification proof at final handoff of {}", s), "Proof Gap"),
            ],
        }
    }

    fn roadmap_phases(self, is_id: bool) -> [(&'static str, &'static str); 8] {
        match (self, is_id) {
            (Self::AppMobileWeb, true) => [
                ("Fase 1 — Dekonstruksi Kebutuhan & Peta Layar", "Kunci persona operator, daftar layar inti, dan batasan perangkat target"),
                ("Fase 2 — Perancangan Skema Data & Penyimpanan Offline", "Tetapkan tabel, relasi, indeks, dan aturan integritas transaksi lokal"),
                ("Fase 3 — Pembangunan Logika Domain & Validasi", "Susun layanan bisnis inti, aturan validasi nominal/status, dan pencegahan duplikasi"),
                ("Fase 4 — Implementasi Antarmuka Kompak & State Layar", "Bangun komponen UI satu tangan, state loading/kosong/galat, dan navigasi cepat"),
                ("Fase 5 — Fitur Pendukung: Pencarian, Notifikasi & Laporan", "Tambahkan filter instan, pengingat jatuh tempo, dan ringkasan harian"),
                ("Fase 6 — Pencadangan, Keamanan & Pemulihan Crash", "Implementasikan ekspor/impor lokal, kunci privasi, dan transaksi atomik"),
                ("Fase 7 — Pengujian Kasus Tepi & Uji Layar Kecil", "Verifikasi seluruh skenario ekstrem di layar sempit dan kondisi tanpa sinyal"),
                ("Fase 8 — Finalisasi Rilis & Panduan Penggunaan", "Susun ringkasan build, checklist verifikasi akhir, dan panduan serah terima"),
            ],
            (Self::SystemsBackendSec, true) => [
                ("Fase 1 — Spesifikasi Kontrak & Batasan Sistem", "Tentukan antarmuka, model ancaman, dan anggaran memori/latensi"),
                ("Fase 2 — Fondasi Modul Inti & Struktur Data", "Bangun tipe data eksplisit, RAII cleanup, dan hierarki error"),
                ("Fase 3 — Implementasi Logika Bisnis & Penyimpanan", "Tulis jalur eksekusi utama dan persistensi atomik bebas korupsi"),
                ("Fase 4 — Penguatan Validasi Batas & Keamanan", "Pasang batas ukuran payload, sanitasi input, timeout, dan kontrol akses"),
                ("Fase 5 — Konkurensi, Observabilitas & Optimasi", "Selaraskan locking/worker pool, logging terstruktur, dan profil performa"),
                ("Fase 6 — Pengujian Unit, Integrasi & Skenario Kegagalan", "Uji batas input, partial failure, shutdown bersih, dan kebocoran resource"),
                ("Fase 7 — Audit Keamanan & Verifikasi Empiris Build", "Jalankan pemeriksaan kompilasi bersih, benchmark, dan audit bukti"),
                ("Fase 8 — Dokumentasi Operasi, Deployment & Rollback", "Sertakan prosedur rilis, pemantauan kesehatan, dan pemulihan cepat"),
            ],
            (Self::CulinaryLifestyle, true) => [
                ("Fase 1 — Belanja & Kurasi Mutu Bahan", "Pilih bahan utama segar, rempah utuh berkualitas, dan siapkan substitusi"),
                ("Fase 2 — Penimbangan & Mise en Place", "Timbang semua bahan dalam gram/ml/sdm sesuai porsi dan siapkan alat"),
                ("Fase 3 — Pra-Olah Bahan Utama & Pengolahan Bumbu", "Bersihkan bahan, hilangkan bau tidak sedap, dan racik bumbu halus/utuh"),
                ("Fase 4 — Penumisan & Ekstraksi Aroma Rempah", "Tumis bumbu hingga matang tanak dan aroma rempah keluar optimal"),
                ("Fase 5 — Pengempukan & Penyatuan Rasa Inti", "Olah bahan utama bersama bumbu dan cairan terkalibrasi"),
                ("Fase 6 — Proses Memasak Utama & Kontrol Alat", "Atur siklus panas/uap alat dan pantau indikator sensorik tiap tahap"),
                ("Fase 7 — Resting, Koreksi Rasa & Penyelamatan Tekstur", "Diamkan sejenak, aduk balik lembut, cek rasa, dan terapkan koreksi bila perlu"),
                ("Fase 8 — Penyajian, Pelengkap & Panduan Simpan", "Tata hidangan bersama pelengkap serta catat cara simpan/panaskan ulang"),
            ],
            (Self::BusinessFinance, true) => [
                ("Fase 1 — Riset Masalah Pelanggan & Positioning", "Validasi kebutuhan riil, profil pembeli, dan nilai pembeda utama"),
                ("Fase 2 — Pemodelan HPP, Harga & Arus Kas", "Hitung biaya detail, margin sehat, titik impas (BEP), dan dana cadangan"),
                ("Fase 3 — Desain Penawaran & Standar Operasional", "Susun paket produk/layanan, alur produksi/layanan, dan kontrol mutu"),
                ("Fase 4 — Persiapan Kanal Pemasaran & Materi Konversi", "Bangun aset pesan, skrip penjualan, dan bukti sosial awal"),
                ("Fase 5 — Peluncuran Terkendali & Validasi Pasar", "Jalankan uji pasar hemat modal untuk mengukur respons nyata"),
                ("Fase 6 — Optimasi Funnel, Retensi & Pembukuan", "Perbaiki titik bocor konversi, aktifkan repeat order, dan rapikan laporan kas"),
                ("Fase 7 — Uji Stres Risiko & Skenario Sensitivitas", "Evaluasi ketahanan usaha terhadap penurunan omzet atau kenaikan biaya"),
                ("Fase 8 — Peta Jalan Skala & Evaluasi KPI Berkala", "Kunci ritme evaluasi mingguan/bulanan dan syarat ekspansi aman"),
            ],
            (Self::AiDataScience, true) => [
                ("Fase 1 — Definisi Masalah & Metrik Objektif", "Tetapkan formulasi matematis, target metrik, dan kriteria keberhasilan"),
                ("Fase 2 — Audit Data & Pemisahan Anti-Leakage", "Bersihkan dataset, petakan distribusi, dan kunci split evaluasi murni"),
                ("Fase 3 — Pembangunan Baseline Pembanding", "Ukur performa model sederhana sebagai tolok ukur jujur"),
                ("Fase 4 — Rekayasa Fitur & Arsitektur Model Inti", "Implementasikan representasi fitur dan model utama sesuai anggaran resource"),
                ("Fase 5 — Pelatihan Terkontrol & Validasi Silang", "Jalankan training dengan pelacakan loss, regularisasi, dan CV berlapis"),
                ("Fase 6 — Analisis Error, OOD & Studi Ablasi", "Bedah kegagalan per kelas, uji data asing, dan buktikan tiap komponen"),
                ("Fase 7 — Optimasi Inferensi & Kalibrasi", "Ukur latensi, memori RSS, kuantisasi, dan kalibrasi ambang keputusan"),
                ("Fase 8 — Dokumentasi Reproduksibilitas & Batasan", "Catat seluruh parameter, seed, artefak, dan batas validitas hasil"),
            ],
            (Self::HardwareEmbedded, true) => [
                ("Fase 1 — Spesifikasi Fungsional & Anggaran Daya", "Kunci tegangan kerja, arus puncak, akurasi target, dan kondisi lingkungan"),
                ("Fase 2 — Pemilihan Komponen (BOM) & Peta Pinout", "Verifikasi datasheet, kecocokan level logika, dan alokasi pin/bus"),
                ("Fase 3 — Rancangan Skematik & Proteksi Kelistrikan", "Tambahkan decoupling, proteksi polaritas/ESD, dan pull-up/pull-down"),
                ("Fase 4 — Perakitan Prototipe & Smoke Test", "Uji kontinuitas, tegangan rel daya, dan deteksi alamat bus sebelum firmware penuh"),
                ("Fase 5 — Pembangunan Firmware Non-Blocking & Driver", "Tulis state machine, pembacaan sensor, timer, dan watchdog"),
                ("Fase 6 — Kalibrasi Lapangan & Filter Sinyal", "Bandingkan terhadap alat ukur referensi dan terapkan kompensasi derau"),
                ("Fase 7 — Uji Stres Fisik, Brownout & Ketahanan", "Uji putus sensor, lonjakan beban, suhu kerja, dan operasi jangka panjang"),
                ("Fase 8 — Dokumentasi Skematik Final & Pemeliharaan", "Serahkan BOM final, wiring guide, dan tabel pemecahan masalah"),
            ],
            (Self::CreativeGameMedia, true) => [
                ("Fase 1 — Pemantapan Premis, Tema & Audiens", "Kunci pesan inti, janji pengalaman, dan ciri pembeda karya"),
                ("Fase 2 — Arsitektur Dunia, Aturan & Entitas", "Rancang latar/mekanik utama, batasan aturan, dan relasi karakter"),
                ("Fase 3 — Pemetaan Struktur Babak & Ritme", "Susun alur eskalasi, titik balik, dan keseimbangan tempo"),
                ("Fase 4 — Penulisan Draf Inti / Prototipe Mekanik", "Wujudkan isi utama secara hidup tanpa menahan detail penting"),
                ("Fase 5 — Pengayaan Detail Sensorik & Suara Khas", "Pertajam dialog/estetika/umpan balik agar berkarakter autentik"),
                ("Fase 6 — Audit Konsistensi, Klise & Keseimbangan", "Periksa lubang alur, monotoni, dan ketimpangan pengalaman"),
                ("Fase 7 — Uji Baca / Playtest & Revisi Terarah", "Evaluasi titik lemah dan lakukan pemangkasan/penguatan presisi"),
                ("Fase 8 — Poles Akhir & Kemasan Siap Terbit", "Selesaikan format penyajian akhir beserta catatan kontinuitas"),
            ],
            (Self::KnowledgeOpsGeneral, true) => [
                ("Fase 1 — Pemetaan Tujuan & Kondisi Awal", "Tetapkan sasaran terukur, profil pelaksana, dan prasyarat wajib"),
                ("Fase 2 — Penyusunan Kerangka Prinsip Dasar", "Bangun fondasi konsep/aturan tanpa jargon membingungkan"),
                ("Fase 3 — Penjabaran Pilar & Prosedur Rinci", "Uraikan langkah demi langkah yang langsung dapat dipraktikkan"),
                ("Fase 4 — Penambahan Contoh Nyata & Studi Kasus", "Sertakan ilustrasi lapangan beserta perbandingan benar vs salah"),
                ("Fase 5 — Pemetaan Batasan, Risiko & Pengecualian", "Jelaskan kondisi di mana aturan harus disesuaikan atau dihentikan"),
                ("Fase 6 — Penyusunan Latihan / Checklist Penerapan", "Berikan instrumen praktik dan pemeriksaan mandiri"),
                ("Fase 7 — Pengujian Kejelasan & Rubrik Evaluasi", "Pastikan ada cara objektif mengukur keberhasilan implementasi"),
                ("Fase 8 — Ringkasan Eksekutif & Rencana Tindak Lanjut", "Sediakan panduan cepat dan peta pengembangan berikutnya"),
            ],
            (_, false) => [
                ("Phase 1 — Scope Lock & Baseline Verification", "Establish boundaries, constraints, and verified starting facts"),
                ("Phase 2 — Structural & Data/Material Foundation", "Define core structures, inputs, schemas, or ingredient ratios"),
                ("Phase 3 — Primary Component Implementation", "Build or author the core operational capabilities in full"),
                ("Phase 4 — Secondary Capabilities & Integration", "Connect supporting features, controls, and feedback paths"),
                ("Phase 5 — Edge-Case Hardening & Fault Recovery", "Guard every identified failure mode with concrete recovery logic"),
                ("Phase 6 — Structured Verification & Stress Testing", "Validate positive, negative, boundary, and scale scenarios"),
                ("Phase 7 — Quality Audit & Refinement", "Eliminate ambiguity, inconsistencies, and unproven assumptions"),
                ("Phase 8 — Final Deliverable Packaging", "Produce the complete output in the exact requested structure"),
            ],
        }
    }

    fn hikayat_opening(self, subject: &str, lens: &str, seed: u64, is_id: bool) -> String {
        let variant = (seed % 3) as usize;
        if !is_id {
            return format!(
                "In a workshop dedicated to mastering {}, an experienced specialist is summoned to turn a brief intention into an enduring, field-ready blueprint guided by the lens of {}. Every decision must rest on verified substance rather than guesswork.",
                subject, lens
            );
        }
        match (self, variant) {
            (Self::CulinaryLifestyle, 0) => format!(
                "Di dapur rempah yang hangat oleh aroma kapulaga, cengkeh, dan tumisan bumbu segar, seorang juru masak berpengalaman menerima amanah untuk merumuskan panduan autentik bagi {}. Dengan berpegang pada prinsip {}, setiap takaran gram, urutan panas, dan keseimbangan rasa disusun seteliti mungkin agar siapa pun di dapur rumah dapat mencapainya tanpa gagal.",
                subject, lens
            ),
            (Self::CulinaryLifestyle, _) => format!(
                "Tatkala panci dan rempah telah tertata rapi di meja persiapan, sang ahli kuliner menimbang setiap bahan bukan dengan kira-kira, melainkan dengan kepekaan rasa dan ketepatan ukuran demi menyempurnakan {}. Di bawah panduan {}, lahirlah spesifikasi lengkap yang menuntun setiap tahap dari persiapan hingga penyajian.",
                subject, lens
            ),
            (Self::AppMobileWeb, 0) => format!(
                "Di tengah riuh keseharian pengguna yang mengandalkan layar gawai dalam satu genggaman, seorang arsitek aplikasi mobile dipanggil untuk merancang solusi nyata bagi {}. Berpijak pada prinsip {}, setiap layar, catatan lokal, dan perlindungan data ditempa agar tetap tangguh meski tanpa jaringan dan dipakai setiap hari.",
                subject, lens
            ),
            (Self::AppMobileWeb, _) => format!(
                "Sebuah perangkat saku yang sederhana mampu menjadi buku catatan dan penolong terpercaya bila arsitekturnya dirancang dengan ketelitian tinggi untuk {}. Dengan mengutamakan {}, seluruh rancangan berikut ditetapkan sebagai cetak biru eksekusi yang tegas dan menyeluruh.",
                subject, lens
            ),
            (Self::SystemsBackendSec, _) => format!(
                "Di ruang mesin tempat setiap alokasi memori, batas input, dan transaksi biner diuji oleh beban dunia nyata, seorang insinyur sistem senior memetakan arsitektur kokoh untuk {}. Dengan kompas {}, tidak ada asumsi yang dibiarkan menggantung tanpa validasi dan bukti kerja.",
                subject, lens
            ),
            (Self::BusinessFinance, _) => format!(
                "Di persimpangan pasar yang dinamis tempat setiap rupiah modal menentukan napas usaha, seorang perencana bisnis dan keuangan menyusun strategi nyata untuk {}. Berlandaskan prinsip {}, setiap proyeksi, kanal, dan langkah mitigasi dirumuskan secara jernih dan terukur.",
                subject, lens
            ),
            (Self::HardwareEmbedded, _) => format!(
                "Di meja kerja elektronika yang dipenuhi jalur sinyal, sensor, dan alat ukur presisi, seorang insinyur perangkat keras menata skematik dan firmware andal untuk {}. Mengikuti disiplin {}, setiap sambungan pin, batas arus, dan skenario gangguan diperhitungkan sebelum daya dinyalakan.",
                subject, lens
            ),
            _ => format!(
                "Ketika sebuah gagasan singkat hendak diwujudkan menjadi karya berstandar pakar untuk {}, dibutuhkan perencanaan yang sabar, teliti, dan menyeluruh. Berpedoman pada prinsip {}, berikut disusun cetak biru instruksi lengkap untuk menuntaskan misi ini tanpa celah.",
                subject, lens
            ),
        }
    }
}

struct TopicFacet {
    name: String,
    category: String,
    source_tag: &'static str,
}

struct TopicDna {
    family: DomainFamily,
    seed_fp: u64,
    subject: String,
    target_role: String,
    archetype_deliverable: String,
    lens: String,
    secondary_lens: String,
    facets: Vec<TopicFacet>,
    key_terms: Vec<String>,
    numeric_facts: Vec<String>,
    tool_facts: Vec<String>,
    negative_rules: Vec<String>,
    open_gaps: Vec<String>,
    skill_notes: Vec<String>,
    workspace_files: Vec<String>,
}

fn fnv1a_64(parts: &[&str], extra_seed: u64) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ extra_seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    for p in parts {
        for b in p.as_bytes() {
            h ^= *b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
        h ^= 0xFF;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

/// Mengekstrak poin/konsep spesifik hasil tulisan segar `Qwen3` agar ekspansi 1000+ baris
/// benar-benar berakar pada hasil pemikiran model untuk topik ini.
fn extract_qwen_concepts(base_draft: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let meta_skip = [
        "prompt instruksi",
        "catatan analisis",
        "peran pakar",
        "peran ahli",
        "format keluaran",
        "urutan format",
        "konteks lapangan",
        "output yang diperlukan",
        "arsitek prompt",
        "ringkasan",
        "penjelasan:",
        "protokol thinking",
        "chain-of-verification",
        "evidence ledger",
        "ground truth",
        "standar kualitas",
        "batasan ruang lingkup",
        "profil instruksi",
        "planner",
        "executor",
        "fakta teramati",
        "asumsi kerja",
        "celah terbuka",
        "mode kejelasan",
    ];

    for raw_line in base_draft.lines() {
        let mut s = raw_line.trim();
        if s.is_empty() || s.starts_with("```") || s.starts_with('<') || s.starts_with("===") {
            continue;
        }
        // Kupas penanda list / heading markdown
        s = s.trim_start_matches('#').trim();
        if let Some(rest) = s.strip_prefix("- ").or_else(|| s.strip_prefix("* ")) {
            s = rest.trim();
        } else if let Some(dot_pos) = s.find(". ") {
            if dot_pos <= 3 && s[..dot_pos].chars().all(|c| c.is_ascii_digit()) {
                s = s[dot_pos + 2..].trim();
            }
        }
        let cleaned = s.replace("**", "").replace('`', "").trim().to_string();
        let low = cleaned.to_lowercase();
        let wc = cleaned.split_whitespace().count();
        if !(3..=18).contains(&wc) {
            continue;
        }
        if meta_skip.iter().any(|m| low.contains(m)) {
            continue;
        }
        // Ambil judul sebelum tanda `:` bila panjang dan informatif, atau seluruh frase pendek
        let candidate = if let Some((lhs, _)) = cleaned.split_once(':') {
            let lhs_t = lhs.trim();
            if lhs_t.split_whitespace().count() >= 2 && lhs_t.len() <= 80 {
                lhs_t.to_string()
            } else {
                truncate_words(&cleaned, 12)
            }
        } else {
            truncate_words(&cleaned, 12)
        };
        let key = candidate.to_lowercase();
        if candidate.len() >= 8 && seen.insert(key) {
            out.push(candidate);
            if out.len() >= 10 {
                break;
            }
        }
    }
    out
}

fn truncate_words(s: &str, max_words: usize) -> String {
    let words: Vec<&str> = s.split_whitespace().collect();
    if words.len() <= max_words {
        s.trim().to_string()
    } else {
        words[..max_words].join(" ")
    }
}

fn build_clean_subject(
    clarified_prompt: &str,
    classification: &ClassificationResult,
    entities: &ExtractedEntities,
    is_id: bool,
) -> String {
    let mut focus_terms: Vec<String> = Vec::new();
    let mut seen = HashSet::new();
    for term in classification
        .dynamic_topic_focus
        .iter()
        .chain(entities.key_topics.iter())
    {
        let clean = term
            .trim()
            .trim_matches(|c: char| !c.is_alphanumeric() && c != ' ' && c != '-')
            .to_string();
        let low = clean.to_lowercase();
        if clean.len() >= 3
            && !matches!(
                low.as_str(),
                "pengen" | "bikin" | "buatin" | "bikinin" | "tolong" | "buat" | "buatkan" | "yang"
            )
            && seen.insert(low)
        {
            focus_terms.push(clean);
            if focus_terms.len() >= 6 {
                break;
            }
        }
    }
    if focus_terms.len() >= 2 {
        let mut s = focus_terms.join(", ");
        if let Some(num) = entities.numeric_constraints.first() {
            if !s.to_lowercase().contains(&num.to_lowercase()) {
                s.push_str(&format!(" ({})", num));
            }
        }
        return s;
    }
    // Fallback bersih: potong tanpa menyalin mentah penuh
    let words: Vec<&str> = clarified_prompt.split_whitespace().take(10).collect();
    if words.is_empty() {
        if is_id {
            classification.domain_label.clone()
        } else {
            "target specification".to_string()
        }
    } else {
        words.join(" ")
    }
}

fn build_topic_dna(
    req: &OptimizeRequest,
    base_draft: &str,
    clarified_prompt: &str,
    classification: &ClassificationResult,
    entities: &ExtractedEntities,
    thinking_trace: &ThinkingTrace,
    workspace_scan: Option<&WorkspaceScanReport>,
    is_id: bool,
) -> TopicDna {
    let family = DomainFamily::from_domain(&classification.domain);
    let seed_fp = fnv1a_64(
        &[
            req.raw_prompt.as_str(),
            classification.domain.as_str(),
            classification.archetype.as_str(),
            req.output_format.as_str(),
            req.extra_context.as_str(),
        ],
        req.variation_seed,
    );

    let dprof = get_domain_blueprint(&classification.domain);
    let aprof = get_archetype_playbook(&classification.archetype);
    let target_role = if is_id { dprof.role_id } else { dprof.role_en }.to_string();
    let archetype_deliverable = if is_id {
        aprof.deliverable_id
    } else {
        aprof.deliverable_en
    }
    .to_string();

    let lenses = family.lenses(is_id);
    let lens_idx = (seed_fp as usize) % lenses.len();
    let sec_idx = ((seed_fp as usize) + 1 + (((seed_fp >> 8) as usize) % (lenses.len() - 1)))
        % lenses.len();

    let subject = build_clean_subject(clarified_prompt, classification, entities, is_id);

    let mut key_terms: Vec<String> = Vec::new();
    let mut seen_terms = HashSet::new();
    for t in classification
        .dynamic_topic_focus
        .iter()
        .chain(entities.key_topics.iter())
    {
        let clean = t.trim().to_string();
        if clean.len() >= 3 && seen_terms.insert(clean.to_lowercase()) {
            key_terms.push(clean);
        }
    }

    let mut tool_facts: Vec<String> = Vec::new();
    for item in entities
        .languages_and_tech
        .iter()
        .chain(
            entities
                .platforms_and_os
                .iter()
                .filter(|p| !p.contains("Compact Viewport")),
        )
        .chain(entities.tools_and_formats.iter())
    {
        if !tool_facts.contains(item) {
            tool_facts.push(item.clone());
        }
    }

    let mut open_gaps: Vec<String> = Vec::new();
    for g in entities
        .detected_gaps
        .iter()
        .chain(thinking_trace.evidence_ledger.open_unknowns.iter())
    {
        if !open_gaps.contains(g) {
            open_gaps.push(g.clone());
        }
    }

    let skill_notes: Vec<String> = classification
        .matched_skills
        .iter()
        .take(6)
        .map(|sk| {
            let detail = sk
                .principles
                .iter()
                .take(2)
                .cloned()
                .collect::<Vec<_>>()
                .join("; ");
            if detail.is_empty() {
                sk.title.clone()
            } else {
                format!("{} — {}", sk.title, detail)
            }
        })
        .collect();

    let workspace_files: Vec<String> = workspace_scan
        .map(|ws| {
            ws.safe_files
                .iter()
                .take(14)
                .map(|f| format!("{} ({})", f.rel_path, f.language))
                .collect()
        })
        .unwrap_or_default();

    // Bangun 16 Facet/Komponen Unik: prioritaskan hasil penalaran Qwen3 + kata kunci topik + spesialisasi domain!
    let mut facets: Vec<TopicFacet> = Vec::new();
    let mut seen_facets = HashSet::new();

    // 1. Prioritaskan konsep hasil penalaran Qwen3 (atau draft orisinal) yang unik topik:
    for qc in extract_qwen_concepts(base_draft) {
        let low = qc.to_lowercase();
        if seen_facets.insert(low) {
            facets.push(TopicFacet {
                name: format!("{} — {}", qc, subject),
                category: if is_id {
                    "Konsep Inti Hasil Penalaran".to_string()
                } else {
                    "Reasoning-Derived Core Concept".to_string()
                },
                source_tag: "qwen3_reasoning",
            });
        }
        if facets.len() >= 5 {
            break;
        }
    }

    // 2. Bangun komponen langsung dari frasa kunci unik topik (menjamin 2 topik di domain sama tetap berbeda jauh!)
    let topic_angles_id = [
        "Perancangan Inti & Alur Utama",
        "Aturan Validasi & Integritas",
        "Penanganan Kondisi Lapangan",
        "Optimasi Efisiensi & Mutu",
        "Pengujian & Verifikasi Nyata",
        "Panduan Pemeliharaan & Skala",
    ];
    let topic_angles_en = [
        "Core Design & Primary Flow",
        "Validation & Integrity Rules",
        "Field Condition Handling",
        "Efficiency & Quality Tuning",
        "Verification & Proof Suite",
        "Maintenance & Scaling Plan",
    ];
    for (ti, term) in key_terms.iter().take(6).enumerate() {
        let angle = if is_id {
            topic_angles_id[(ti + (seed_fp as usize)) % topic_angles_id.len()]
        } else {
            topic_angles_en[(ti + (seed_fp as usize)) % topic_angles_en.len()]
        };
        let name = format!("{}: {} ({})", angle, term, subject);
        if seen_facets.insert(name.to_lowercase()) {
            facets.push(TopicFacet {
                name,
                category: if is_id {
                    format!("Fokus Topik — {}", term)
                } else {
                    format!("Topic Anchor — {}", term)
                },
                source_tag: "topic_anchor",
            });
        }
    }

    // 3. Lengkapi hingga 16 komponen dari katalog keluarga domain yang dirotasi berdasarkan seed_fp!
    let mut domain_pool = family.fallback_facets(&subject, is_id);
    if !domain_pool.is_empty() {
        let rot = ((seed_fp >> 4) as usize) % domain_pool.len();
        domain_pool.rotate_left(rot);
    }
    for (fname, fcat) in domain_pool {
        if facets.len() >= 16 {
            break;
        }
        if seen_facets.insert(fname.to_lowercase()) {
            facets.push(TopicFacet {
                name: fname,
                category: fcat.to_string(),
                source_tag: "domain_specialist",
            });
        }
    }

    TopicDna {
        family,
        seed_fp,
        subject,
        target_role,
        archetype_deliverable,
        lens: lenses[lens_idx].to_string(),
        secondary_lens: lenses[sec_idx].to_string(),
        facets,
        key_terms,
        numeric_facts: entities.numeric_constraints.clone(),
        tool_facts,
        negative_rules: entities.negative_constraints.clone(),
        open_gaps,
        skill_notes,
        workspace_files,
    }
}

/// Variasi pembuka kalimat perintah agar setiap komponen & setiap dimensi punya gaya kalimat berbeda
/// dan tidak terdengar seperti templat berulang.
fn vary_directive(idx: usize, dim: usize, seed: u64, is_id: bool) -> &'static str {
    let pick = ((idx.wrapping_mul(13) ^ dim.wrapping_mul(7) ^ (seed as usize)) % 8) as usize;
    if is_id {
        match pick {
            0 => "Tetapkan spesifikasi konkret untuk",
            1 => "Jabarkan secara menyeluruh mekanisme kerja pada",
            2 => "Pastikan jawaban Anda mengunci standar operasional bagi",
            3 => "Uraikan parameter terukur dan aturan keputusan di bagian",
            4 => "Rancang rincian implementasi siap pakai yang mencakup",
            5 => "Sertakan verifikasi batas, ukuran, dan kendali mutu pada",
            6 => "Buktikan ketahanan desain serta langkah antisipasi untuk",
            _ => "Jelaskan keterkaitan langsung serta bukti hasil nyata dari",
        }
    } else {
        match pick {
            0 => "Define concrete, verifiable specifications for",
            1 => "Detail the end-to-end mechanics governing",
            2 => "Lock down strict operational invariants for",
            3 => "Specify measurable parameters and decision rules for",
            4 => "Deliver ready-to-apply design details covering",
            5 => "Enforce explicit boundary checks and quality controls on",
            6 => "Prove resilience and concrete failure prevention for",
            _ => "Document the direct operational linkage and proof artifact for",
        }
    }
}

/// Penambah baris unik yang menolak baris isi panjang duplikat di dalam satu dokumen 1.000+ baris.
struct UniqueLineWriter {
    lines: Vec<String>,
    seen_body: HashSet<String>,
}

impl UniqueLineWriter {
    fn new(cap: usize) -> Self {
        Self {
            lines: Vec::with_capacity(cap),
            seen_body: HashSet::with_capacity(cap),
        }
    }

    fn push_structural(&mut self, line: impl Into<String>) {
        self.lines.push(line.into());
    }

    fn push_unique(&mut self, line: impl Into<String>) {
        let s = line.into();
        let trimmed = s.trim();
        if trimmed.len() < 18 {
            self.lines.push(s);
            return;
        }
        let key = trimmed.to_lowercase();
        if self.seen_body.insert(key) {
            self.lines.push(s);
        }
    }

    fn len(&self) -> usize {
        self.lines.len()
    }

    fn into_string(self) -> String {
        self.lines.join("\n")
    }
}

fn escape_xml(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// Memperluas naskah prompt (`base_draft` dari Qwen3 atau compiler) menjadi Cetak Biru Mega `1.000+` baris
/// yang adaptif domain, bebas templat seragam, bebas duplikasi baris, dan valid pada seluruh 6 format.
#[allow(clippy::too_many_arguments)]
pub fn expand_to_mega_blueprint(
    req: &OptimizeRequest,
    base_draft: &str,
    clarified_prompt: &str,
    classification: &ClassificationResult,
    entities: &ExtractedEntities,
    compliance: &ComplianceReport,
    thinking_trace: &ThinkingTrace,
    workspace_scan: Option<&WorkspaceScanReport>,
    is_id: bool,
) -> String {
    let target_lines = resolve_target_lines(req);
    if target_lines == 0 {
        return base_draft.to_string();
    }

    let dna = build_topic_dna(
        req,
        base_draft,
        clarified_prompt,
        classification,
        entities,
        thinking_trace,
        workspace_scan,
        is_id,
    );

    match req.output_format {
        PromptFormat::Json => build_mega_json(&dna, base_draft, target_lines, is_id),
        PromptFormat::Xml => build_mega_xml(&dna, base_draft, thinking_trace, target_lines, is_id),
        PromptFormat::SystemUser => {
            build_mega_system_user(&dna, base_draft, compliance, thinking_trace, target_lines, is_id)
        }
        PromptFormat::Costar => {
            build_mega_costar(&dna, base_draft, thinking_trace, target_lines, is_id)
        }
        PromptFormat::Hikayat => {
            build_mega_markdown_or_hikayat(&dna, base_draft, thinking_trace, target_lines, is_id, true)
        }
        PromptFormat::Markdown => {
            build_mega_markdown_or_hikayat(&dna, base_draft, thinking_trace, target_lines, is_id, false)
        }
    }
}

fn append_core_sections_markdown(
    w: &mut UniqueLineWriter,
    dna: &TopicDna,
    base_draft: &str,
    thinking_trace: &ThinkingTrace,
    target_lines: usize,
    is_id: bool,
) {
    let titles = dna.family.section_titles(is_id);
    let dims = dna.family.component_dimensions(is_id);
    let (artifact_lbl, guard_lbl) = dna.family.artifact_and_guard_labels(is_id);
    let proof_phrase = dna.family.proof_metric_phrase(is_id);

    // ── BAGIAN 1: MANDAT PERAN, LENSA ARSITEKTUR & EVIDENCE LEDGER ──
    w.push_structural(format!("## 1. {}", titles[0]));
    w.push_structural("");
    if is_id {
        w.push_unique(format!("Anda berperan sebagai **{}**.", dna.target_role));
        w.push_unique(format!(
            "- **Fokus Sasaran Kerja**: Merancang solusi menyeluruh tingkat pakar untuk {}.",
            dna.subject
        ));
        w.push_unique(format!("- **Lensa Pendekatan Utama**: {}.", dna.lens));
        w.push_unique(format!(
            "- **Lensa Penguat Sekunder**: {}.",
            dna.secondary_lens
        ));
        w.push_unique(format!(
            "- **Bentuk Keluaran Arketipe**: {}.",
            dna.archetype_deliverable
        ));
        if !dna.key_terms.is_empty() {
            w.push_unique(format!(
                "- **Jangkar Konsep Wajib Dipertahankan**: {}.",
                dna.key_terms.join(" | ")
            ));
        }
        if !dna.numeric_facts.is_empty() {
            w.push_unique(format!(
                "- **Parameter Angka & Kuantitas Eksak**: {}.",
                dna.numeric_facts.join(", ")
            ));
        }
        if !dna.tool_facts.is_empty() {
            w.push_unique(format!(
                "- **Alat, Bahasa, atau Perangkat Target**: {}.",
                dna.tool_facts.join(", ")
            ));
        }
        if !dna.negative_rules.is_empty() {
            w.push_unique(format!(
                "- **Batasan Larangan Mutlak dari Pengguna**: {}.",
                dna.negative_rules.join("; ")
            ));
        }
    } else {
        w.push_unique(format!("You act as **{}**.", dna.target_role));
        w.push_unique(format!(
            "- **Core Mission Focus**: Deliver an expert, end-to-end solution for {}.",
            dna.subject
        ));
        w.push_unique(format!("- **Primary Architectural Lens**: {}.", dna.lens));
        w.push_unique(format!(
            "- **Secondary Reinforcing Lens**: {}.",
            dna.secondary_lens
        ));
        w.push_unique(format!(
            "- **Target Deliverable Shape**: {}.",
            dna.archetype_deliverable
        ));
    }

    w.push_structural("");
    w.push_structural(if is_id {
        "### Disiplin Fakta vs Asumsi vs Celah Terbuka (Evidence Ledger)"
    } else {
        "### Verified Facts vs Working Assumptions vs Open Gaps"
    });
    for (i, fact) in thinking_trace
        .evidence_ledger
        .observed_facts
        .iter()
        .enumerate()
    {
        w.push_unique(format!("- [Fakta-{}] {}", i + 1, fact));
    }
    for (i, asm) in thinking_trace
        .evidence_ledger
        .working_assumptions
        .iter()
        .enumerate()
    {
        w.push_unique(format!("- [Asumsi-{}] {}", i + 1, asm));
    }
    for (i, gap) in dna.open_gaps.iter().take(6).enumerate() {
        w.push_unique(format!(
            "- [Celah-{}] {} — {}",
            i + 1,
            gap,
            if is_id {
                "Wajib Anda selesaikan secara eksplisit dengan rekomendasi realistis dan tanda asumsi transparan."
            } else {
                "Resolve explicitly with a realistic recommendation and transparent assumption note."
            }
        ));
    }
    if !dna.workspace_files.is_empty() {
        w.push_structural("");
        w.push_structural(if is_id {
            "### Berkas Workspace Terverifikasi"
        } else {
            "### Verified Workspace Files"
        });
        for wf in &dna.workspace_files {
            w.push_unique(format!("- `{}`", wf));
        }
    }

    // ── BAGIAN 2: NASKAH ARSITEKTUR INTI HASIL PENALARAN MULTI-BAB QWEN3 ──
    // Bila `base_draft` adalah naskah generatif segar (bukan keluaran templat `compiler.rs`),
    // tampilkan utuh sebagai bab inti; bila berasal dari jalur cepat `compiler.rs`, ambil hanya
    // baris-baris bernas non-boilerplate agar tidak terjadi duplikasi lintas topik di domain sama.
    let is_compiler_fast_draft = base_draft.contains("PROTOKOL THINKING")
        || base_draft.contains("Profil Instruksi Aktif:")
        || base_draft.contains("<thinking_protocol>");
    if !base_draft.trim().is_empty() && !is_compiler_fast_draft {
        w.push_structural("");
        w.push_structural(if is_id {
            format!("## 2. Inti Spesifikasi Orisinal Hasil Penalaran Lokal — {}", dna.subject)
        } else {
            format!("## 2. Core Original Specification from Local Reasoning — {}", dna.subject)
        });
        w.push_structural("");
        for line in base_draft.lines() {
            let t = line.trim_end();
            if t.is_empty() {
                w.push_structural("");
            } else if t.starts_with('#') {
                w.push_structural(format!("#{}", t));
            } else {
                w.push_unique(t.to_string());
            }
        }
    }

    // ── BAGIAN 3: CETAK BIRU MENDALAM 16 KOMPONEN / UNSUR SPESIFIK TOPIK ──
    w.push_structural("");
    w.push_structural(format!("## 3. {}", titles[1]));
    w.push_structural("");
    for (idx, facet) in dna.facets.iter().enumerate() {
        let code = format!("M{:02}", idx + 1);
        w.push_structural(format!(
            "### {}. [{}] {} ({})",
            idx + 1,
            code,
            facet.name,
            facet.category
        ));
        if is_id {
            w.push_unique(format!(
                "- **Sumber Konteks (`{}`)**: Diprioritaskan dari `{}` untuk **{}** di bawah lensa `{}`.",
                code, facet.source_tag, dna.subject, dna.lens
            ));
        } else {
            w.push_unique(format!(
                "- **Context Origin (`{}`)**: Anchored from `{}` for **{}** under `{}`.",
                code, facet.source_tag, dna.subject, dna.lens
            ));
        }
        // Rotasi dimensi per komponen supaya susunan aspek antar blok tidak monoton!
        let dim_shift = ((idx + (dna.seed_fp as usize)) % dims.len()) as usize;
        for step in 0..dims.len() {
            let d_idx = (step + dim_shift) % dims.len();
            let dim_label = dims[d_idx];
            let verb = vary_directive(idx, d_idx, dna.seed_fp, is_id);
            let term_anchor = if !dna.key_terms.is_empty() {
                dna.key_terms[(idx + step) % dna.key_terms.len()].as_str()
            } else {
                dna.subject.as_str()
            };
            if is_id {
                w.push_unique(format!(
                    "  {}. **{} (`{}-D{}`)**: {} {} terkait unsur **{}**, dengan penekanan langsung pada konteks `{}`.",
                    step + 1,
                    dim_label,
                    code,
                    d_idx + 1,
                    verb,
                    dim_label.to_lowercase(),
                    facet.name,
                    term_anchor
                ));
                w.push_unique(format!(
                    "     - *{} `{}-D{}`*: Berikan rincian eksplisit (tanpa ringkasan kabur) mengenai keputusan, ukuran/batasan, serta alasan pilihan untuk **{}** pada aspek {}.",
                    artifact_lbl,
                    code,
                    d_idx + 1,
                    facet.name,
                    dim_label.to_lowercase()
                ));
                w.push_unique(format!(
                    "     - *{} `{}-D{}`*: Tandai syarat keberhasilan terukur dan minimal satu jebakan khas yang wajib dicegah pada {} untuk `{}`.",
                    guard_lbl,
                    code,
                    d_idx + 1,
                    dim_label.to_lowercase(),
                    term_anchor
                ));
            } else {
                w.push_unique(format!(
                    "  {}. **{} (`{}-D{}`)**: {} {} for **{}**, directly addressing `{}`.",
                    step + 1,
                    dim_label,
                    code,
                    d_idx + 1,
                    verb,
                    dim_label.to_lowercase(),
                    facet.name,
                    term_anchor
                ));
                w.push_unique(format!(
                    "     - *{} `{}-D{}`*: Provide explicit parameters, structure, and rationale for **{}** under {}.",
                    artifact_lbl,
                    code,
                    d_idx + 1,
                    facet.name,
                    dim_label.to_lowercase()
                ));
                w.push_unique(format!(
                    "     - *{} `{}-D{}`*: State measurable pass criteria and one common pitfall to eliminate for `{}`.",
                    guard_lbl,
                    code,
                    d_idx + 1,
                    term_anchor
                ));
            }
        }
        w.push_structural("");
    }

    // ── BAGIAN 4: KATALOG 12 SKENARIO TEPI & PEMULIHAN LAPANGAN ──
    w.push_structural(format!("## 4. {}", titles[2]));
    w.push_structural("");
    let mut edges = dna.family.edge_case_scenarios(&dna.subject, is_id);
    if !edges.is_empty() {
        let erot = ((dna.seed_fp >> 12) as usize) % edges.len();
        edges.rotate_left(erot);
    }
    for (idx, (scenario, etag)) in edges.iter().enumerate() {
        let ec_id = format!("EC-{:02}", idx + 1);
        let linked_facet = &dna.facets[idx % dna.facets.len()].name;
        w.push_structural(format!("### {} [{}] — {}", ec_id, etag, scenario));
        if is_id {
            w.push_unique(format!(
                "- **Komponen Terdampak (`{}`)**: Langsung memengaruhi `{}` pada lingkup {}.",
                ec_id, linked_facet, dna.subject
            ));
            w.push_unique(format!(
                "- **Pemicu & Gejala Awal (`{}`)**: Jelaskan kondisi persis pada `{}` yang memicu `{}` beserta gejala pertama yang terlihat di {}.",
                ec_id, linked_facet, etag, dna.subject
            ));
            w.push_unique(format!(
                "- **Dampak Bila Diabaikan (`{}`)**: Uraikan risiko kegagalan berantai dari `{}` terhadap {} ({}).",
                ec_id, etag, dna.subject, proof_phrase
            ));
            w.push_unique(format!(
                "- **Mekanisme Pencegahan Proaktif (`{}`)**: Rumuskan pra-kondisi ketat pada `{}` agar skenario `{}` dicegah sebelum merusak {}.",
                ec_id, linked_facet, etag, dna.subject
            ));
            w.push_unique(format!(
                "- **Protokol Pemulihan Cepat (`{}`)**: Tuliskan urutan tindakan penyelamatan konkret saat {} benar-benar terjadi di lapangan.",
                ec_id, scenario
            ));
            w.push_unique(format!(
                "- **Bukti Verifikasi (`{}`)**: Buktikan penanganan `{}` pada `{}` menjaga {} tetap terpenuhi.",
                ec_id, etag, linked_facet, proof_phrase
            ));
        } else {
            w.push_unique(format!(
                "- **Linked Component (`{}`)**: Directly coupled to `{}` inside {}.",
                ec_id, linked_facet, dna.subject
            ));
            w.push_unique(format!(
                "- **Trigger & Early Signal (`{}`)**: Define exact conditions in `{}` triggering `{}` for {}.",
                ec_id, linked_facet, etag, dna.subject
            ));
            w.push_unique(format!(
                "- **Blast Radius (`{}`)**: Explain cascading impact of `{}` on {} ({}).",
                ec_id, etag, dna.subject, proof_phrase
            ));
            w.push_unique(format!(
                "- **Preventive Guard (`{}`)**: Specify proactive constraints in `{}` eliminating `{}` for {}.",
                ec_id, linked_facet, etag, dna.subject
            ));
            w.push_unique(format!(
                "- **Concrete Recovery (`{}`)**: Provide exact step-by-step recovery when {} occurs.",
                ec_id, scenario
            ));
            w.push_unique(format!(
                "- **Verification Proof (`{}`)**: Confirm `{}` recovery in `{}` preserves {}.",
                ec_id, etag, linked_facet, proof_phrase
            ));
        }
        w.push_structural("");
    }

    // ── BAGIAN 5: PETA JALAN EKSEKUSI 8 FASE BERTAHAP ──
    w.push_structural(format!("## 5. {}", titles[3]));
    w.push_structural("");
    let phases = dna.family.roadmap_phases(is_id);
    for (pidx, (pname, pgoal)) in phases.iter().enumerate() {
        let f_a = &dna.facets[(pidx * 2) % dna.facets.len()].name;
        let f_b = &dna.facets[(pidx * 2 + 1) % dna.facets.len()].name;
        w.push_structural(format!("### {} (P{:02} — {})", pname, pidx + 1, dna.subject));
        if is_id {
            w.push_unique(format!(
                "- **Sasaran Inti Fase P{:02}**: {} khusus untuk {}.",
                pidx + 1,
                pgoal,
                dna.subject
            ));
            w.push_unique(format!(
                "- **Komponen Fokus Utama P{:02}**: Integrasikan `{}` bersama `{}` sesuai lensa `{}`.",
                pidx + 1,
                f_a,
                f_b,
                dna.secondary_lens
            ));
            w.push_unique(format!(
                "- **Prasyarat Masuk P{:02}**: Pastikan seluruh asumsi dan keluaran fase sebelumnya telah terverifikasi tanpa celah untuk {} (`{}`).",
                pidx + 1,
                dna.subject,
                f_a
            ));
            w.push_unique(format!(
                "- **Langkah Kerja Rinci P{:02}**: Uraikan tahapan operasional bernomor yang langsung bisa dieksekusi tanpa langkah melompat untuk `{}`.",
                pidx + 1,
                f_a
            ));
            w.push_unique(format!(
                "- **{} P{:02}**: Tunjukkan hasil konkret pada `{}` dan `{}` yang menandai fase {} tuntas.",
                artifact_lbl,
                pidx + 1,
                f_a,
                f_b,
                pname
            ));
            w.push_unique(format!(
                "- **Gerbang Lolos P{:02}**: Buktikan {} terpenuhi pada `{}` sebelum melangkah dari {}.",
                pidx + 1,
                proof_phrase,
                f_b,
                pname
            ));
        } else {
            w.push_unique(format!(
                "- **Phase P{:02} Goal**: {} specifically for {}.",
                pidx + 1,
                pgoal,
                dna.subject
            ));
            w.push_unique(format!(
                "- **Primary Components P{:02}**: Coordinate `{}` with `{}` under `{}`.",
                pidx + 1,
                f_a,
                f_b,
                dna.secondary_lens
            ));
            w.push_unique(format!(
                "- **Entry Preconditions P{:02}**: Confirm prior phase deliverables are verified for {} (`{}`).",
                pidx + 1,
                dna.subject,
                f_a
            ));
            w.push_unique(format!(
                "- **Actionable Steps P{:02}**: Provide ordered, reproducible instructions for `{}`.",
                pidx + 1,
                f_a
            ));
            w.push_unique(format!(
                "- **{} P{:02}**: Deliver concrete outputs for `{}` and `{}` closing {}.",
                artifact_lbl,
                pidx + 1,
                f_a,
                f_b,
                pname
            ));
            w.push_unique(format!(
                "- **Exit Gate P{:02}**: Prove {} on `{}` before exiting {}.",
                pidx + 1,
                proof_phrase,
                f_b,
                pname
            ));
        }
        w.push_structural("");
    }

    // ── BAGIAN 6: MATRIKS 18 KASUS UJI & VERIFIKASI MUTU ──
    w.push_structural(format!("## 6. {}", titles[4]));
    w.push_structural("");
    let test_modes_id = [
        "Alur Normal Utama",
        "Batas Minimum / Ekstrem",
        "Masukan Tidak Valid / Salah",
        "Gangguan Tengah Proses",
        "Skalabilitas & Beban Ganda",
        "Konsistensi & Audit Akhir",
    ];
    let test_modes_en = [
        "Happy Path Baseline",
        "Minimum / Boundary Extreme",
        "Invalid / Malformed Input",
        "Mid-Process Interruption",
        "Scale & Load Multiplier",
        "Consistency & Final Audit",
    ];
    for tidx in 0..18 {
        let tc_id = format!("VER-{:02}", tidx + 1);
        let facet = &dna.facets[tidx % dna.facets.len()];
        let dim = dims[(tidx + (dna.seed_fp as usize)) % dims.len()];
        let mode = if is_id {
            test_modes_id[tidx % test_modes_id.len()]
        } else {
            test_modes_en[tidx % test_modes_en.len()]
        };
        w.push_structural(format!(
            "### {} — Uji {} pada {} [{}]",
            tc_id, mode, facet.name, dim
        ));
        if is_id {
            w.push_unique(format!(
                "- **Kondisi Awal (`{}`)**: Siapkan skenario nyata {} yang merepresentasikan kondisi lapangan untuk `{}`.",
                tc_id, dna.subject, facet.category
            ));
            w.push_unique(format!(
                "- **Aksi / Stimulus Uji (`{}`)**: Jalankan pengujian kategori `{}` secara langsung terhadap aspek `{}` pada {}.",
                tc_id, mode, dim, facet.name
            ));
            w.push_unique(format!(
                "- **Hasil yang Diharapkan (`{}`)**: Pastikan {} pada `{}` menunjukkan {}.",
                tc_id, dna.subject, facet.name, proof_phrase
            ));
            w.push_unique(format!(
                "- **{} (`{}`)**: Jabarkan indikator bila uji `{}` pada `{}` gagal beserta koreksi presisi terhadap aspek `{}`.",
                guard_lbl, tc_id, mode, facet.name, dim
            ));
        } else {
            w.push_unique(format!(
                "- **Precondition (`{}`)**: Prepare a realistic baseline for {} targeting `{}`.",
                tc_id, dna.subject, facet.category
            ));
            w.push_unique(format!(
                "- **Test Action (`{}`)**: Execute `{}` verification against `{}` inside {}.",
                tc_id, mode, dim, facet.name
            ));
            w.push_unique(format!(
                "- **Expected Outcome (`{}`)**: Verify {} on `{}` achieves {}.",
                tc_id, dna.subject, facet.name, proof_phrase
            ));
            w.push_unique(format!(
                "- **{} (`{}`)**: State failure symptoms for `{}` in `{}` and exact fixes on `{}`.",
                guard_lbl, tc_id, mode, facet.name, dim
            ));
        }
        w.push_structural("");
    }

    // ── BAGIAN 7: SKILL LOKAL TERLATIH & KONTRAK KELUARAN + CHAIN-OF-VERIFICATION ──
    w.push_structural(format!("## 7. {}", titles[5]));
    w.push_structural("");
    if !dna.skill_notes.is_empty() {
        w.push_structural(if is_id {
            "### Pengetahuan Skill Lokal yang Diaktifkan"
        } else {
            "### Activated Local Skill Guidance"
        });
        for sk in &dna.skill_notes {
            w.push_unique(format!("- {}", sk));
        }
        w.push_structural("");
    }
    w.push_structural(if is_id {
        format!("### Protokol Pemeriksaan Mandiri Akhir untuk {}", dna.subject)
    } else {
        format!("### Final Self-Audit Protocol for {}", dna.subject)
    });
    let cov_items_id = [
        format!("Pastikan seluruh komponen M01 hingga M{:02} untuk {} telah dijabarkan tuntas tanpa placeholder atau jalan pintas.", dna.facets.len(), dna.subject),
        format!("Verifikasi bahwa lensa utama (`{}`) dan lensa penguat (`{}`) tercermin nyata dalam setiap keputusan {}.", dna.lens, dna.secondary_lens, dna.subject),
        format!("Periksa ulang seluruh angka, porsi, ukuran, atau batasan eksplisit ({}) agar konsisten pada seluruh bagian {}.", if dna.numeric_facts.is_empty() { "sesuai konteks lapangan".to_string() } else { dna.numeric_facts.join(", ") }, dna.subject),
        format!("Pastikan seluruh 12 skenario tepi (EC-01 s/d EC-12) bagi {} memuat deteksi serta pemulihan konkret terkait {}.", dna.subject, proof_phrase),
        format!("Cocokkan urutan fase P01 s/d P08 agar setiap tahap {} memiliki {} dan bukti selesai terukur.", dna.subject, artifact_lbl),
        format!("Pastikan ke-18 kasus verifikasi (VER-01 s/d VER-18) selaras langsung dengan spesifikasi komponen {}.", dna.subject),
        format!("Tandai secara jujur setiap asumsi kerja baru pada {} beserta langkah tercepat untuk memverifikasinya.", dna.subject),
        format!("Pastikan bahasa dan istilah untuk {} selaras penuh dengan peran `{}` tanpa mencampur istilah bidang lain.", dna.subject, dna.target_role),
        format!("Hapus pengulangan tanpa nilai tambah pada rancangan {} dan jaga keteraturan struktur heading.", dna.subject),
        format!("Tutup jawaban {} dengan ringkasan eksekutif langkah paling praktis agar pengguna dapat langsung menerapkannya.", dna.subject),
    ];
    for (ci, item) in cov_items_id.iter().enumerate() {
        w.push_unique(format!("{}. {}", ci + 1, item));
    }

    // ── PENJAGA TARGET BARIS DINAMIS (Bila belum mencapai `target_lines`, tambahkan Lampiran Analisis Silang
    //    Antar-Komponen & Skenario Variasi Skala yang 100% unik per pasangan dan bebas duplikasi!) ──
    if w.len() < target_lines {
        w.push_structural("");
        w.push_structural(if is_id {
            format!("## 8. Lampiran Matriks Interaksi Silang Antar-Komponen — {}", dna.subject)
        } else {
            format!("## 8. Appendix: Cross-Component Interaction Matrix — {}", dna.subject)
        });
        w.push_structural("");

        let n_facets = dna.facets.len();
        let mut pair_num = 0usize;
        'outer: for i in 0..n_facets {
            for step in 1..n_facets {
                if w.len() >= target_lines {
                    break 'outer;
                }
                let j = (i + step) % n_facets;
                if j <= i {
                    continue;
                }
                pair_num += 1;
                let fa = &dna.facets[i];
                let fb = &dna.facets[j];
                let dim = dims[(pair_num + (dna.seed_fp as usize)) % dims.len()];
                let scale_tag = match pair_num % 4 {
                    0 => if is_id { "Skala Harian Dasar (1x)" } else { "Daily Baseline (1x)" },
                    1 => if is_id { "Skala Puncak Sibuk (3x)" } else { "Peak Load (3x)" },
                    2 => if is_id { "Skala Ekspansi Menengah (5x)" } else { "Mid Expansion (5x)" },
                    _ => if is_id { "Kondisi Terbatas / Darurat" } else { "Constrained / Fallback Mode" },
                };
                let verb = vary_directive(i + pair_num, j, dna.seed_fp, is_id);
                w.push_structural(format!(
                    "### IX-{:03}: Interaksi `{}` <-> `{}` [{} | {}]",
                    pair_num, fa.name, fb.name, dim, scale_tag
                ));
                if is_id {
                    w.push_unique(format!(
                        "- **Kontrak Keterhubungan (`IX-{:03}`)**: {} sinkronisasi antara **{}** (`{}`) dengan **{}** (`{}`) pada kondisi `{}`.",
                        pair_num, verb, fa.name, fa.category, fb.name, fb.category, scale_tag
                    ));
                    w.push_unique(format!(
                        "- **Risiko Benturan (`IX-{:03}`)**: Identifikasi potensi konflik pada aspek `{}` bila perubahan di `{}` tidak segera diselaraskan dengan `{}`.",
                        pair_num, dim, fa.name, fb.name
                    ));
                    w.push_unique(format!(
                        "- **Aturan Penyelarasan (`IX-{:03}`)**: Tetapkan prosedur kendali konkret agar {} tetap utuh saat kondisi berpindah ke `{}`.",
                        pair_num, dna.subject, scale_tag
                    ));
                    w.push_unique(format!(
                        "- **{} (`IX-{:03}`)**: Buktikan koordinasi `{}` dengan `{}` memenuhi {} secara konsisten.",
                        guard_lbl, pair_num, fa.name, fb.name, proof_phrase
                    ));
                } else {
                    w.push_unique(format!(
                        "- **Coupling Contract (`IX-{:03}`)**: {} handoff between **{}** (`{}`) and **{}** (`{}`) under `{}`.",
                        pair_num, verb, fa.name, fa.category, fb.name, fb.category, scale_tag
                    ));
                    w.push_unique(format!(
                        "- **Conflict Risk (`IX-{:03}`)**: Identify failure risk on `{}` if `{}` drifts out of sync with `{}`.",
                        pair_num, dim, fa.name, fb.name
                    ));
                    w.push_unique(format!(
                        "- **Alignment Rule (`IX-{:03}`)**: Enforce concrete control steps keeping {} consistent at `{}`.",
                        pair_num, dna.subject, scale_tag
                    ));
                    w.push_unique(format!(
                        "- **{} (`IX-{:03}`)**: Prove coordination between `{}` and `{}` achieves {}.",
                        guard_lbl, pair_num, fa.name, fb.name, proof_phrase
                    ));
                }
                w.push_structural("");
            }
        }
    }

    // Bagian 9 (khusus target baris sangat besar, mis. --min-lines 1500..3000):
    // Rubrik Audit Kematangan Multi-Level per (Komponen x Tingkat Kematangan) agar tetap 100% unik.
    if w.len() < target_lines {
        w.push_structural("");
        w.push_structural(if is_id {
            "## 9. Lampiran Rubrik Audit Kematangan Multi-Tingkat Per Komponen"
        } else {
            "## 9. Appendix: Multi-Tier Maturity Audit Rubric Per Component"
        });
        w.push_structural("");
        let tiers_id = [
            "Tingkat Dasar (Layak Pakai Awal)",
            "Tingkat Operasional Harian Stabil",
            "Tingkat Produksi Tahan Gangguan",
            "Tingkat Skala Tinggi & Audit Penuh",
        ];
        let tiers_en = [
            "Tier 1 — Baseline Viable",
            "Tier 2 — Stable Daily Operations",
            "Tier 3 — Fault-Tolerant Production",
            "Tier 4 — High-Scale Audited",
        ];
        let mut rnum = 0usize;
        'rubric_outer: for (fidx, facet) in dna.facets.iter().enumerate() {
            for tidx in 0..4 {
                if w.len() >= target_lines {
                    break 'rubric_outer;
                }
                rnum += 1;
                let tier = if is_id { tiers_id[tidx] } else { tiers_en[tidx] };
                let dim = dims[(fidx + tidx + (dna.seed_fp as usize)) % dims.len()];
                w.push_structural(format!(
                    "### RB-{:03}: Evaluasi `{}` pada {} [{}]",
                    rnum, facet.name, tier, dim
                ));
                if is_id {
                    w.push_unique(format!(
                        "- **Syarat Minimum Lulus (`RB-{:03}`)**: Tetapkan batas bukti konkret agar **{}** layak dinyatakan mencapai `{}` untuk {}.",
                        rnum, facet.name, tier, dna.subject
                    ));
                    w.push_unique(format!(
                        "- **Kesenjangan Naik Tingkat (`RB-{:03}`)**: Sebutkan perbaikan presisi pada dimensi `{}` untuk mendorong `{}` menuju tingkat kematangan berikutnya.",
                        rnum, dim, facet.name
                    ));
                    w.push_unique(format!(
                        "- **Bukti Audit (`RB-{:03}`)**: Tentukan cara pengukuran langsung yang memverifikasi `{}` tanpa asumsi sepihak.",
                        rnum, tier
                    ));
                } else {
                    w.push_unique(format!(
                        "- **Pass Threshold (`RB-{:03}`)**: State objective evidence required for **{}** to qualify at `{}` for {}.",
                        rnum, facet.name, tier, dna.subject
                    ));
                    w.push_unique(format!(
                        "- **Upgrade Path (`RB-{:03}`)**: Specify exact refinements on `{}` to advance `{}` to the next tier.",
                        rnum, dim, facet.name
                    ));
                    w.push_unique(format!(
                        "- **Audit Proof (`RB-{:03}`)**: Define a reproducible check confirming `{}` without guesswork.",
                        rnum, tier
                    ));
                }
                w.push_structural("");
            }
        }
    }
}

fn build_mega_markdown_or_hikayat(
    dna: &TopicDna,
    base_draft: &str,
    thinking_trace: &ThinkingTrace,
    target_lines: usize,
    is_id: bool,
    with_hikayat: bool,
) -> String {
    let mut w = UniqueLineWriter::new(target_lines + 64);
    w.push_structural(if is_id {
        format!("# Cetak Biru Instruksi Spesialis — {}", dna.subject)
    } else {
        format!("# Comprehensive Specialist Prompt Blueprint — {}", dna.subject)
    });
    w.push_structural("");
    if with_hikayat {
        w.push_structural(if is_id {
            "## Pengantar Hikayat Konteks"
        } else {
            "## Narrative Context Opening"
        });
        w.push_structural("");
        w.push_unique(dna.family.hikayat_opening(&dna.subject, &dna.lens, dna.seed_fp, is_id));
        w.push_structural("");
    }
    append_core_sections_markdown(&mut w, dna, base_draft, thinking_trace, target_lines, is_id);
    w.into_string()
}

fn build_mega_system_user(
    dna: &TopicDna,
    base_draft: &str,
    compliance: &ComplianceReport,
    thinking_trace: &ThinkingTrace,
    target_lines: usize,
    is_id: bool,
) -> String {
    let mut w = UniqueLineWriter::new(target_lines + 64);
    w.push_structural("=== SYSTEM PROMPT ===");
    w.push_structural("");
    if is_id {
        w.push_unique(format!("Anda adalah **{}**.", dna.target_role));
        w.push_unique(format!(
            "Standar kerja utama Anda berpedoman pada lensa `{}` dan lensa penguat `{}`.",
            dna.lens, dna.secondary_lens
        ));
        w.push_unique(format!(
            "Judul sesi bersih: {}. Status kejelasan: {}.",
            compliance.clean_session_title,
            compliance.status.as_str()
        ));
        w.push_unique(
            "Dilarang memberikan jawaban dangkal, placeholder, atau mengarang fakta yang tidak terverifikasi. Pisahkan secara jujur antara fakta yang diamati, asumsi kerja, dan celah yang masih perlu diuji.",
        );
    } else {
        w.push_unique(format!("You are **{}**.", dna.target_role));
        w.push_unique(format!(
            "Operate strictly under `{}` reinforced by `{}`.",
            dna.lens, dna.secondary_lens
        ));
        w.push_unique(
            "Never emit superficial stubs or fabricated specifics. Keep verified facts, working assumptions, and open gaps explicitly separated.",
        );
    }
    w.push_structural("");
    w.push_structural("=== USER PROMPT ===");
    w.push_structural("");
    append_core_sections_markdown(&mut w, dna, base_draft, thinking_trace, target_lines, is_id);
    w.into_string()
}

fn build_mega_costar(
    dna: &TopicDna,
    base_draft: &str,
    thinking_trace: &ThinkingTrace,
    target_lines: usize,
    is_id: bool,
) -> String {
    let mut w = UniqueLineWriter::new(target_lines + 64);
    w.push_structural("## Context");
    w.push_unique(if is_id {
        format!(
            "Proyek/tugas ini berfokus pada **{}** dengan sudut pandang utama `{}` dan penguat `{}`.",
            dna.subject, dna.lens, dna.secondary_lens
        )
    } else {
        format!(
            "This assignment centers on **{}** governed by `{}` and `{}`.",
            dna.subject, dna.lens, dna.secondary_lens
        )
    });
    w.push_structural("");
    w.push_structural("## Objective");
    w.push_unique(if is_id {
        format!(
            "Bertindaklah sebagai **{}** untuk menghasilkan: {}.",
            dna.target_role, dna.archetype_deliverable
        )
    } else {
        format!(
            "Act as **{}** to deliver: {}.",
            dna.target_role, dna.archetype_deliverable
        )
    });
    w.push_structural("");
    w.push_structural("## Style");
    w.push_unique(if is_id {
        "Sistematis, teknis-operasional sesuai bidang asli, langsung dapat dieksekusi, dan bebas basa-basi generik."
    } else {
        "Systematic, domain-authentic, directly actionable, and free of generic filler."
    });
    w.push_structural("");
    w.push_structural("## Tone");
    w.push_unique(if is_id {
        "Berwibawa, teliti, objektif berbasis bukti, serta jujur terhadap batasan dan asumsi."
    } else {
        "Authoritative, rigorous, evidence-grounded, and candid about constraints."
    });
    w.push_structural("");
    w.push_structural("## Audience");
    w.push_unique(if is_id {
        format!(
            "Praktisi dan pelaksana langsung yang membutuhkan panduan siap pakai untuk {}.",
            dna.subject
        )
    } else {
        format!(
            "Hands-on practitioners requiring a complete ready-to-execute blueprint for {}.",
            dna.subject
        )
    });
    w.push_structural("");
    w.push_structural("## Response");
    w.push_structural("");
    append_core_sections_markdown(&mut w, dna, base_draft, thinking_trace, target_lines, is_id);
    w.into_string()
}

fn build_mega_xml(
    dna: &TopicDna,
    base_draft: &str,
    thinking_trace: &ThinkingTrace,
    target_lines: usize,
    is_id: bool,
) -> String {
    let mut w = UniqueLineWriter::new(target_lines + 96);
    let dims = dna.family.component_dimensions(is_id);
    w.push_structural(format!(
        "<mega_prompt_blueprint subject=\"{}\" seed_fingerprint=\"{:016x}\">",
        escape_xml(&dna.subject),
        dna.seed_fp
    ));
    w.push_structural("  <role_and_mandate>");
    w.push_unique(format!(
        "    <specialist_role>{}</specialist_role>",
        escape_xml(&dna.target_role)
    ));
    w.push_unique(format!(
        "    <primary_lens>{}</primary_lens>",
        escape_xml(&dna.lens)
    ));
    w.push_unique(format!(
        "    <secondary_lens>{}</secondary_lens>",
        escape_xml(&dna.secondary_lens)
    ));
    w.push_unique(format!(
        "    <deliverable_contract>{}</deliverable_contract>",
        escape_xml(&dna.archetype_deliverable)
    ));
    for (i, fact) in thinking_trace
        .evidence_ledger
        .observed_facts
        .iter()
        .enumerate()
    {
        w.push_unique(format!(
            "    <observed_fact id=\"F{}\">{}</observed_fact>",
            i + 1,
            escape_xml(fact)
        ));
    }
    for (i, gap) in dna.open_gaps.iter().take(6).enumerate() {
        w.push_unique(format!(
            "    <open_gap id=\"G{}\">{}</open_gap>",
            i + 1,
            escape_xml(gap)
        ));
    }
    w.push_structural("  </role_and_mandate>");

    if !base_draft.trim().is_empty() {
        w.push_structural("  <qwen3_original_reasoning_core>");
        for line in base_draft.lines() {
            let t = line.trim();
            if !t.is_empty() {
                w.push_unique(format!("    <line>{}</line>", escape_xml(t)));
            }
        }
        w.push_structural("  </qwen3_original_reasoning_core>");
    }

    w.push_structural("  <component_specifications>");
    for (idx, facet) in dna.facets.iter().enumerate() {
        let code = format!("M{:02}", idx + 1);
        w.push_structural(format!(
            "    <component id=\"{}\" category=\"{}\" origin=\"{}\">",
            code,
            escape_xml(&facet.category),
            facet.source_tag
        ));
        w.push_unique(format!("      <name>{}</name>", escape_xml(&facet.name)));
        let dim_shift = (idx + (dna.seed_fp as usize)) % dims.len();
        for step in 0..dims.len() {
            let d_idx = (step + dim_shift) % dims.len();
            let dim_label = dims[d_idx];
            let verb = vary_directive(idx, d_idx, dna.seed_fp, is_id);
            let anchor = if !dna.key_terms.is_empty() {
                dna.key_terms[(idx + step) % dna.key_terms.len()].as_str()
            } else {
                dna.subject.as_str()
            };
            w.push_structural(format!(
                "      <dimension id=\"{}-D{}\" label=\"{}\">",
                code,
                d_idx + 1,
                escape_xml(dim_label)
            ));
            w.push_unique(format!(
                "        <directive>{} {} untuk {} (fokus: {}).</directive>",
                escape_xml(verb),
                escape_xml(&dim_label.to_lowercase()),
                escape_xml(&facet.name),
                escape_xml(anchor)
            ));
            w.push_unique(format!(
                "        <artifact>Rincian parameter, keputusan, dan alasan konkret untuk {} pada {}.</artifact>",
                escape_xml(&facet.name),
                escape_xml(&dim_label.to_lowercase())
            ));
            w.push_unique(format!(
                "        <defect_guard>Tetapkan syarat lulus terukur dan cegah kegagalan khas {} pada {}.</defect_guard>",
                escape_xml(&dim_label.to_lowercase()),
                escape_xml(anchor)
            ));
            w.push_structural("      </dimension>");
        }
        w.push_structural("    </component>");
    }
    w.push_structural("  </component_specifications>");

    w.push_structural("  <edge_cases_and_recovery>");
    let mut edges = dna.family.edge_case_scenarios(&dna.subject, is_id);
    if !edges.is_empty() {
        let erot = ((dna.seed_fp >> 12) as usize) % edges.len();
        edges.rotate_left(erot);
    }
    for (idx, (scenario, etag)) in edges.iter().enumerate() {
        let ec_id = format!("EC-{:02}", idx + 1);
        let linked = &dna.facets[idx % dna.facets.len()].name;
        w.push_structural(format!(
            "    <edge_case id=\"{}\" tag=\"{}\">",
            ec_id,
            escape_xml(etag)
        ));
        w.push_unique(format!(
            "      <scenario>{}</scenario>",
            escape_xml(scenario)
        ));
        w.push_unique(format!(
            "      <linked_component>{}</linked_component>",
            escape_xml(linked)
        ));
        w.push_unique(format!(
            "      <prevention>Rancang pengaman proaktif agar skenario {} ({}) tidak merusak {}.</prevention>",
            escape_xml(etag),
            ec_id,
            escape_xml(&dna.subject)
        ));
        w.push_unique(format!(
            "      <recovery>Sediakan urutan pemulihan langkah demi langkah yang aman saat {} muncul di lapangan.</recovery>",
            escape_xml(scenario)
        ));
        w.push_unique(format!(
            "      <verification>Buktikan secara objektif penanganan {} berjalan tanpa regresi pada {}.</verification>",
            ec_id,
            escape_xml(linked)
        ));
        w.push_structural("    </edge_case>");
    }
    w.push_structural("  </edge_cases_and_recovery>");

    w.push_structural("  <execution_roadmap>");
    for (pidx, (pname, pgoal)) in dna.family.roadmap_phases(is_id).iter().enumerate() {
        let fa = &dna.facets[(pidx * 2) % dna.facets.len()].name;
        let fb = &dna.facets[(pidx * 2 + 1) % dna.facets.len()].name;
        w.push_structural(format!(
            "    <phase id=\"P{:02}\" title=\"{}\">",
            pidx + 1,
            escape_xml(pname)
        ));
        w.push_unique(format!("      <goal>{}</goal>", escape_xml(pgoal)));
        w.push_unique(format!(
            "      <focus_pair>{} + {}</focus_pair>",
            escape_xml(fa),
            escape_xml(fb)
        ));
        w.push_unique(format!(
            "      <deliverable>Keluaran konkret fase P{:02} yang terverifikasi untuk {}.</deliverable>",
            pidx + 1,
            escape_xml(&dna.subject)
        ));
        w.push_unique(format!(
            "      <exit_gate>Gerbang mutu objektif sebelum melanjutkan dari {}.</exit_gate>",
            escape_xml(pname)
        ));
        w.push_structural("    </phase>");
    }
    w.push_structural("  </execution_roadmap>");

    w.push_structural("  <verification_matrix>");
    for tidx in 0..18 {
        let tc_id = format!("VER-{:02}", tidx + 1);
        let facet = &dna.facets[tidx % dna.facets.len()];
        let dim = dims[(tidx + (dna.seed_fp as usize)) % dims.len()];
        w.push_structural(format!(
            "    <check id=\"{}\" component=\"{}\" dimension=\"{}\">",
            tc_id,
            escape_xml(&facet.name),
            escape_xml(dim)
        ));
        w.push_unique(format!(
            "      <stimulus>Uji skenario nyata {} pada dimensi {} untuk {}.</stimulus>",
            tc_id,
            escape_xml(dim),
            escape_xml(&facet.name)
        ));
        w.push_unique(format!(
            "      <expected>Keluaran eksak terukur sesuai standar {} bagi {}.</expected>",
            escape_xml(&dna.lens),
            escape_xml(&dna.subject)
        ));
        w.push_unique(format!(
            "      <remediation>Langkah koreksi presisi bila {} tidak memenuhi syarat lulus.</remediation>",
            tc_id
        ));
        w.push_structural("    </check>");
    }
    w.push_structural("  </verification_matrix>");

    if w.len() + 6 < target_lines {
        w.push_structural("  <cross_interaction_matrix>");
        let n_facets = dna.facets.len();
        let mut pair_num = 0usize;
        'xml_outer: for i in 0..n_facets {
            for j in (i + 1)..n_facets {
                if w.len() + 2 >= target_lines {
                    break 'xml_outer;
                }
                pair_num += 1;
                let fa = &dna.facets[i];
                let fb = &dna.facets[j];
                let dim = dims[(pair_num + (dna.seed_fp as usize)) % dims.len()];
                w.push_structural(format!(
                    "    <interaction id=\"IX-{:03}\" dimension=\"{}\">",
                    pair_num,
                    escape_xml(dim)
                ));
                w.push_unique(format!(
                    "      <pair>{} &lt;-&gt; {}</pair>",
                    escape_xml(&fa.name),
                    escape_xml(&fb.name)
                ));
                w.push_unique(format!(
                    "      <alignment>Selaraskan kontrak {} dan {} pada dimensi {} untuk {}.</alignment>",
                    escape_xml(&fa.name),
                    escape_xml(&fb.name),
                    escape_xml(dim),
                    escape_xml(&dna.subject)
                ));
                w.push_unique(format!(
                    "      <audit_check>Bukti uji terukur pasangan M{:02}-M{:02} bebas konflik pada IX-{:03}.</audit_check>",
                    i + 1,
                    j + 1,
                    pair_num
                ));
                w.push_structural("    </interaction>");
            }
        }
        w.push_structural("  </cross_interaction_matrix>");
    }

    w.push_structural("</mega_prompt_blueprint>");
    w.into_string()
}

fn build_mega_json(dna: &TopicDna, base_draft: &str, target_lines: usize, is_id: bool) -> String {
    let dims = dna.family.component_dimensions(is_id);

    let mut components_json = Vec::new();
    for (idx, facet) in dna.facets.iter().enumerate() {
        let code = format!("M{:02}", idx + 1);
        let dim_shift = (idx + (dna.seed_fp as usize)) % dims.len();
        let mut dim_objs = Vec::new();
        for step in 0..dims.len() {
            let d_idx = (step + dim_shift) % dims.len();
            let dim_label = dims[d_idx];
            let verb = vary_directive(idx, d_idx, dna.seed_fp, is_id);
            let anchor = if !dna.key_terms.is_empty() {
                dna.key_terms[(idx + step) % dna.key_terms.len()].as_str()
            } else {
                dna.subject.as_str()
            };
            dim_objs.push(JsonValue::obj(vec![
                ("id", JsonValue::str_val(format!("{}-D{}", code, d_idx + 1))),
                ("dimensi", JsonValue::str_val(dim_label)),
                (
                    "instruksi",
                    JsonValue::str_val(format!(
                        "{} {} untuk {} (fokus: {}).",
                        verb,
                        dim_label.to_lowercase(),
                        facet.name,
                        anchor
                    )),
                ),
                (
                    "keluaran_konkret",
                    JsonValue::str_val(format!(
                        "Parameter, struktur, dan alasan keputusan terukur bagi {} pada {}.",
                        facet.name,
                        dim_label.to_lowercase()
                    )),
                ),
                (
                    "penjaga_cacat",
                    JsonValue::str_val(format!(
                        "Syarat lulus terukur dan pencegahan kegagalan khas pada {}.",
                        anchor
                    )),
                ),
            ]));
        }
        components_json.push(JsonValue::obj(vec![
            ("kode", JsonValue::str_val(code)),
            ("nama", JsonValue::str_val(&facet.name)),
            ("kategori", JsonValue::str_val(&facet.category)),
            ("sumber", JsonValue::str_val(facet.source_tag)),
            ("dimensi_spesifikasi", JsonValue::Array(dim_objs)),
        ]));
    }

    let mut edges = dna.family.edge_case_scenarios(&dna.subject, is_id);
    if !edges.is_empty() {
        let erot = ((dna.seed_fp >> 12) as usize) % edges.len();
        edges.rotate_left(erot);
    }
    let edge_objs: Vec<JsonValue> = edges
        .iter()
        .enumerate()
        .map(|(idx, (sc, tag))| {
            let ec_id = format!("EC-{:02}", idx + 1);
            let linked = &dna.facets[idx % dna.facets.len()].name;
            JsonValue::obj(vec![
                ("id", JsonValue::str_val(&ec_id)),
                ("kategori", JsonValue::str_val(*tag)),
                ("skenario", JsonValue::str_val(sc)),
                ("komponen_terkait", JsonValue::str_val(linked)),
                (
                    "pencegahan",
                    JsonValue::str_val(format!(
                        "Rancang aturan pra-kondisi agar {} tidak mengganggu {}.",
                        tag, dna.subject
                    )),
                ),
                (
                    "pemulihan",
                    JsonValue::str_val(format!(
                        "Sediakan langkah pemulihan terurut ketika {} terjadi.",
                        sc
                    )),
                ),
                (
                    "bukti_verifikasi",
                    JsonValue::str_val(format!(
                        "Uji objektif bahwa pemulihan {} bekerja tanpa regresi pada {}.",
                        ec_id, linked
                    )),
                ),
            ])
        })
        .collect();

    let phase_objs: Vec<JsonValue> = dna
        .family
        .roadmap_phases(is_id)
        .iter()
        .enumerate()
        .map(|(pidx, (pname, pgoal))| {
            let fa = &dna.facets[(pidx * 2) % dna.facets.len()].name;
            let fb = &dna.facets[(pidx * 2 + 1) % dna.facets.len()].name;
            JsonValue::obj(vec![
                ("id", JsonValue::str_val(format!("P{:02}", pidx + 1))),
                ("nama", JsonValue::str_val(*pname)),
                ("sasaran", JsonValue::str_val(*pgoal)),
                (
                    "komponen_fokus",
                    JsonValue::arr_str(&[fa.clone(), fb.clone()]),
                ),
                (
                    "gerbang_mutu",
                    JsonValue::str_val(format!(
                        "Bukti selesai terukur sebelum melangkah keluar dari {}.",
                        pname
                    )),
                ),
            ])
        })
        .collect();

    let ver_objs: Vec<JsonValue> = (0..18)
        .map(|tidx| {
            let tc_id = format!("VER-{:02}", tidx + 1);
            let facet = &dna.facets[tidx % dna.facets.len()];
            let dim = dims[(tidx + (dna.seed_fp as usize)) % dims.len()];
            JsonValue::obj(vec![
                ("id", JsonValue::str_val(&tc_id)),
                ("komponen", JsonValue::str_val(&facet.name)),
                ("dimensi", JsonValue::str_val(dim)),
                (
                    "aksi_uji",
                    JsonValue::str_val(format!(
                        "Uji kondisi nyata {} terhadap {} pada aspek {}.",
                        tc_id, facet.name, dim
                    )),
                ),
                (
                    "hasil_diharapkan",
                    JsonValue::str_val(format!(
                        "Keluaran eksak memenuhi lensa {} untuk {}.",
                        dna.lens, dna.subject
                    )),
                ),
            ])
        })
        .collect();

    let mut cross_objs = Vec::new();
    let mut pair_num = 0usize;
    let extra_needed = target_lines.saturating_sub(780) / 7 + 16;
    'j_outer: for i in 0..dna.facets.len() {
        for j in (i + 1)..dna.facets.len() {
            if cross_objs.len() >= extra_needed {
                break 'j_outer;
            }
            pair_num += 1;
            let fa = &dna.facets[i];
            let fb = &dna.facets[j];
            let dim = dims[(pair_num + (dna.seed_fp as usize)) % dims.len()];
            cross_objs.push(JsonValue::obj(vec![
                ("id", JsonValue::str_val(format!("IX-{:03}", pair_num))),
                ("komponen_a", JsonValue::str_val(&fa.name)),
                ("komponen_b", JsonValue::str_val(&fb.name)),
                ("dimensi", JsonValue::str_val(dim)),
                (
                    "aturan_selaras",
                    JsonValue::str_val(format!(
                        "Sinkronkan {} dan {} pada dimensi {} untuk {}.",
                        fa.name, fb.name, dim, dna.subject
                    )),
                ),
            ]));
        }
    }

    let root = JsonValue::obj(vec![
        (
            "primary_objective",
            JsonValue::str_val(format!(
                "Menyusun solusi lengkap kelas pakar untuk {}",
                dna.subject
            )),
        ),
        ("peran_ai", JsonValue::str_val(&dna.target_role)),
        ("lensa_utama", JsonValue::str_val(&dna.lens)),
        ("lensa_sekunder", JsonValue::str_val(&dna.secondary_lens)),
        (
            "sidik_jari_topik",
            JsonValue::str_val(format!("{:016x}", dna.seed_fp)),
        ),
        (
            "inti_penalaran_qwen3",
            JsonValue::arr_str(
                &base_draft
                    .lines()
                    .map(|l| l.trim().to_string())
                    .filter(|l| !l.is_empty())
                    .collect::<Vec<_>>(),
            ),
        ),
        ("frasa_kunci", JsonValue::arr_str(&dna.key_terms)),
        ("parameter_angka", JsonValue::arr_str(&dna.numeric_facts)),
        ("alat_dan_teknologi", JsonValue::arr_str(&dna.tool_facts)),
        ("batasan_larangan", JsonValue::arr_str(&dna.negative_rules)),
        ("spesifikasi_komponen", JsonValue::Array(components_json)),
        ("skenario_tepi", JsonValue::Array(edge_objs)),
        ("peta_jalan_fase", JsonValue::Array(phase_objs)),
        ("matriks_verifikasi", JsonValue::Array(ver_objs)),
        ("matriks_interaksi_silang", JsonValue::Array(cross_objs)),
        (
            "kontrak_keluaran",
            JsonValue::str_val(&dna.archetype_deliverable),
        ),
    ]);

    root.to_json_pretty()
}
