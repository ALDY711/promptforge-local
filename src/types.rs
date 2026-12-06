//! Tipe data inti PromptForge Local AI v2.0 dan konversi JSON deterministik.

use crate::json::JsonValue;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromptFormat {
    Xml,
    Markdown,
    Costar,
    SystemUser,
    Json,
    Hikayat,
}

impl PromptFormat {
    pub fn as_str(&self) -> &'static str {
        match self {
            PromptFormat::Xml => "xml",
            PromptFormat::Markdown => "markdown",
            PromptFormat::Costar => "costar",
            PromptFormat::SystemUser => "system_user",
            PromptFormat::Json => "json",
            PromptFormat::Hikayat => "hikayat",
        }
    }

    pub fn from_str_opt(s: &str) -> Self {
        match s.trim().to_lowercase().as_str() {
            "markdown" | "md" => PromptFormat::Markdown,
            "costar" | "co-star" => PromptFormat::Costar,
            "system_user" | "system-user" | "dual" | "pair" => PromptFormat::SystemUser,
            "json" => PromptFormat::Json,
            "hikayat" | "dongeng" | "story" | "cerita" | "fable" | "narrative" => {
                PromptFormat::Hikayat
            }
            _ => PromptFormat::Xml,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromptDepth {
    Standard,
    Detailed,
    Comprehensive,
    Mega,
}

impl PromptDepth {
    pub fn as_str(&self) -> &'static str {
        match self {
            PromptDepth::Standard => "standard",
            PromptDepth::Detailed => "detailed",
            PromptDepth::Comprehensive => "comprehensive",
            PromptDepth::Mega => "mega",
        }
    }

    pub fn from_str_opt(s: &str) -> Self {
        match s.trim().to_lowercase().as_str() {
            "standard" | "short" | "ringkas" => PromptDepth::Standard,
            "detailed" | "medium" | "sedang" => PromptDepth::Detailed,
            "mega" | "ultra" | "1000" | "1000+" | "long" | "raksasa" | "blueprint" => {
                PromptDepth::Mega
            }
            _ => PromptDepth::Comprehensive,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputLanguage {
    Auto,
    Id,
    En,
}

impl OutputLanguage {
    pub fn from_str_opt(s: &str) -> Self {
        match s.trim().to_lowercase().as_str() {
            "id" | "indonesia" | "indonesian" => OutputLanguage::Id,
            "en" | "english" | "inggris" => OutputLanguage::En,
            _ => OutputLanguage::Auto,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetModelStyle {
    Universal,
    Gemini,
    Claude,
    Gpt,
    LocalSlm,
}

impl TargetModelStyle {
    pub fn from_str_opt(s: &str) -> Self {
        match s.trim().to_lowercase().as_str() {
            "gemini" => TargetModelStyle::Gemini,
            "claude" => TargetModelStyle::Claude,
            "gpt" | "chatgpt" | "openai" => TargetModelStyle::Gpt,
            "local_slm" | "slm" | "ollama" | "llama" => TargetModelStyle::LocalSlm,
            _ => TargetModelStyle::Universal,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClarityMode {
    Auto,
    DefensiveSoothing,
    PreserveExact,
}

impl ClarityMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            ClarityMode::Auto => "auto",
            ClarityMode::DefensiveSoothing => "defensive_soothing",
            ClarityMode::PreserveExact => "preserve_exact",
        }
    }

    pub fn from_str_opt(s: &str) -> Self {
        match s.trim().to_lowercase().as_str() {
            "preserve_exact" | "exact" | "preserve" | "raw" | "off" => ClarityMode::PreserveExact,
            "defensive_soothing" | "soothing" | "defensive" | "smooth" | "halus" => {
                ClarityMode::DefensiveSoothing
            }
            _ => ClarityMode::Auto,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComplianceStatus {
    Clean,
    Clarified,
    DefensiveFramed,
    PreservedExact,
}

impl ComplianceStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            ComplianceStatus::Clean => "clean",
            ComplianceStatus::Clarified => "clarified",
            ComplianceStatus::DefensiveFramed => "defensive_framed",
            ComplianceStatus::PreservedExact => "preserved_exact",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThinkingLevel {
    Auto,
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
    Max,
}

impl ThinkingLevel {
    pub fn as_str(&self) -> &'static str {
        match self {
            ThinkingLevel::Auto => "auto",
            ThinkingLevel::Minimal => "minimal",
            ThinkingLevel::Low => "low",
            ThinkingLevel::Medium => "medium",
            ThinkingLevel::High => "high",
            ThinkingLevel::XHigh => "xhigh",
            ThinkingLevel::Max => "max",
        }
    }

    pub fn from_str_opt(s: &str) -> Self {
        match s.trim().to_lowercase().as_str() {
            "minimal" | "min" => ThinkingLevel::Minimal,
            "low" | "rendah" => ThinkingLevel::Low,
            "medium" | "med" | "sedang" => ThinkingLevel::Medium,
            "high" | "tinggi" => ThinkingLevel::High,
            "xhigh" | "extra_high" | "extra-high" | "xh" => ThinkingLevel::XHigh,
            "max" | "maksimal" | "deep" => ThinkingLevel::Max,
            _ => ThinkingLevel::Auto,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ThinkingStep {
    pub step: usize,
    pub phase: String,
    pub title: String,
    pub detail: String,
}

impl ThinkingStep {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("step", JsonValue::Number(self.step as f64)),
            ("phase", JsonValue::str_val(&self.phase)),
            ("title", JsonValue::str_val(&self.title)),
            ("detail", JsonValue::str_val(&self.detail)),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct ProviderThinkingSpec {
    pub provider: String,
    pub api_level_label: String,
    pub reasoning_effort: String,
    pub thinking_mode: String,
    pub recommended_budget_tokens: usize,
    pub cross_model_hygiene: String,
}

impl ProviderThinkingSpec {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("provider", JsonValue::str_val(&self.provider)),
            ("api_level_label", JsonValue::str_val(&self.api_level_label)),
            ("reasoning_effort", JsonValue::str_val(&self.reasoning_effort)),
            ("thinking_mode", JsonValue::str_val(&self.thinking_mode)),
            (
                "recommended_budget_tokens",
                JsonValue::Number(self.recommended_budget_tokens as f64),
            ),
            (
                "cross_model_hygiene",
                JsonValue::str_val(&self.cross_model_hygiene),
            ),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct EvidenceLedger {
    pub observed_facts: Vec<String>,
    pub working_assumptions: Vec<String>,
    pub open_unknowns: Vec<String>,
}

impl EvidenceLedger {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("observed_facts", JsonValue::arr_str(&self.observed_facts)),
            (
                "working_assumptions",
                JsonValue::arr_str(&self.working_assumptions),
            ),
            ("open_unknowns", JsonValue::arr_str(&self.open_unknowns)),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct DeepThinkSummary {
    pub enabled: bool,
    pub rounds_executed: usize,
    pub candidates_evaluated: usize,
    pub minimind_rollouts: usize,
    pub initial_critic_score: f64,
    pub winning_critic_score: f64,
    pub elapsed_ms: f64,
    pub decomposed_clauses: Vec<String>,
    pub critic_repairs: Vec<String>,
    pub minimind_thinking: String,
}

impl DeepThinkSummary {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("enabled", JsonValue::Bool(self.enabled)),
            (
                "rounds_executed",
                JsonValue::Number(self.rounds_executed as f64),
            ),
            (
                "candidates_evaluated",
                JsonValue::Number(self.candidates_evaluated as f64),
            ),
            (
                "minimind_rollouts",
                JsonValue::Number(self.minimind_rollouts as f64),
            ),
            (
                "initial_critic_score",
                JsonValue::Number(round2(self.initial_critic_score)),
            ),
            (
                "winning_critic_score",
                JsonValue::Number(round2(self.winning_critic_score)),
            ),
            ("elapsed_ms", JsonValue::Number(round2(self.elapsed_ms))),
            (
                "decomposed_clauses",
                JsonValue::arr_str(&self.decomposed_clauses),
            ),
            ("critic_repairs", JsonValue::arr_str(&self.critic_repairs)),
            (
                "minimind_thinking",
                JsonValue::str_val(&self.minimind_thinking),
            ),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct ThinkingTrace {
    pub requested_level: ThinkingLevel,
    pub resolved_level: ThinkingLevel,
    pub complexity_score: f64,
    pub scope_weight: f64,
    pub ambiguity_risk: f64,
    pub compaction_strategy: String,
    pub provider_spec: ProviderThinkingSpec,
    pub planner_directive: String,
    pub executor_directive: String,
    pub evidence_ledger: EvidenceLedger,
    pub steps: Vec<ThinkingStep>,
    pub deep_thinking: Option<DeepThinkSummary>,
}

impl ThinkingTrace {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            (
                "requested_level",
                JsonValue::str_val(self.requested_level.as_str()),
            ),
            (
                "resolved_level",
                JsonValue::str_val(self.resolved_level.as_str()),
            ),
            (
                "complexity_score",
                JsonValue::Number(round2(self.complexity_score)),
            ),
            ("scope_weight", JsonValue::Number(round2(self.scope_weight))),
            (
                "ambiguity_risk",
                JsonValue::Number(round2(self.ambiguity_risk)),
            ),
            (
                "compaction_strategy",
                JsonValue::str_val(&self.compaction_strategy),
            ),
            ("provider_spec", self.provider_spec.to_json()),
            (
                "planner_directive",
                JsonValue::str_val(&self.planner_directive),
            ),
            (
                "executor_directive",
                JsonValue::str_val(&self.executor_directive),
            ),
            ("evidence_ledger", self.evidence_ledger.to_json()),
            (
                "steps",
                JsonValue::Array(self.steps.iter().map(|s| s.to_json()).collect()),
            ),
            (
                "deep_thinking",
                match &self.deep_thinking {
                    Some(dt) => dt.to_json(),
                    None => JsonValue::Null,
                },
            ),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct SafeFileSummary {
    pub rel_path: String,
    pub language: String,
    pub role: String,
    pub size_bytes: u64,
    pub hint: String,
}

impl SafeFileSummary {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("rel_path", JsonValue::str_val(&self.rel_path)),
            ("language", JsonValue::str_val(&self.language)),
            ("role", JsonValue::str_val(&self.role)),
            ("size_bytes", JsonValue::Number(self.size_bytes as f64)),
            ("hint", JsonValue::str_val(&self.hint)),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct WorkspaceScanReport {
    pub root_dir: String,
    pub total_entries_seen: usize,
    pub safe_files_count: usize,
    pub skipped_dirs_count: usize,
    pub skipped_by_name_count: usize,
    pub skipped_by_content_count: usize,
    pub detected_stacks: Vec<String>,
    pub quarantine_categories: Vec<String>,
    pub safe_files: Vec<SafeFileSummary>,
    pub summary: String,
}

impl WorkspaceScanReport {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("root_dir", JsonValue::str_val(&self.root_dir)),
            (
                "total_entries_seen",
                JsonValue::Number(self.total_entries_seen as f64),
            ),
            (
                "safe_files_count",
                JsonValue::Number(self.safe_files_count as f64),
            ),
            (
                "skipped_dirs_count",
                JsonValue::Number(self.skipped_dirs_count as f64),
            ),
            (
                "skipped_by_name_count",
                JsonValue::Number(self.skipped_by_name_count as f64),
            ),
            (
                "skipped_by_content_count",
                JsonValue::Number(self.skipped_by_content_count as f64),
            ),
            (
                "detected_stacks",
                JsonValue::arr_str(&self.detected_stacks),
            ),
            (
                "quarantine_categories",
                JsonValue::arr_str(&self.quarantine_categories),
            ),
            (
                "safe_files",
                JsonValue::Array(self.safe_files.iter().map(|f| f.to_json()).collect()),
            ),
            ("summary", JsonValue::str_val(&self.summary)),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct OptimizeRequest {
    pub raw_prompt: String,
    pub output_format: PromptFormat,
    pub depth: PromptDepth,
    pub output_language: OutputLanguage,
    pub target_model: TargetModelStyle,
    pub profile_id: String,
    pub extra_context: String,
    pub workspace_dir: Option<String>,
    pub clarity_mode: ClarityMode,
    pub thinking_level: ThinkingLevel,
    pub deep_thinking: bool,
    pub min_lines: usize,
    pub variation_seed: u64,
    pub use_local_slm: bool,
    pub save_history: bool,
}

impl Default for OptimizeRequest {
    fn default() -> Self {
        Self {
            raw_prompt: String::new(),
            output_format: PromptFormat::Xml,
            depth: PromptDepth::Comprehensive,
            output_language: OutputLanguage::Auto,
            target_model: TargetModelStyle::Universal,
            profile_id: "universal_engineer".to_string(),
            extra_context: String::new(),
            workspace_dir: None,
            clarity_mode: ClarityMode::Auto,
            thinking_level: ThinkingLevel::Auto,
            deep_thinking: false,
            min_lines: 0,
            variation_seed: 0,
            use_local_slm: false,
            save_history: true,
        }
    }
}

impl OptimizeRequest {
    pub fn from_json(v: &JsonValue) -> Result<Self, String> {
        let raw_prompt = v
            .get("raw_prompt")
            .and_then(|x| x.as_str())
            .map(|s| s.to_string())
            .ok_or_else(|| "Field 'raw_prompt' wajib diisi".to_string())?;
        if raw_prompt.trim().len() < 2 {
            return Err("Field 'raw_prompt' minimal 2 karakter".to_string());
        }
        let workspace_dir = v
            .get("workspace_dir")
            .or_else(|| v.get("scan_dir"))
            .and_then(|x| x.as_str())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        Ok(Self {
            raw_prompt,
            output_format: v
                .get("output_format")
                .and_then(|x| x.as_str())
                .map(PromptFormat::from_str_opt)
                .unwrap_or(PromptFormat::Xml),
            depth: v
                .get("depth")
                .and_then(|x| x.as_str())
                .map(PromptDepth::from_str_opt)
                .unwrap_or(PromptDepth::Comprehensive),
            output_language: v
                .get("output_language")
                .and_then(|x| x.as_str())
                .map(OutputLanguage::from_str_opt)
                .unwrap_or(OutputLanguage::Auto),
            target_model: v
                .get("target_model")
                .and_then(|x| x.as_str())
                .map(TargetModelStyle::from_str_opt)
                .unwrap_or(TargetModelStyle::Universal),
            profile_id: v
                .get("profile_id")
                .and_then(|x| x.as_str())
                .unwrap_or("universal_engineer")
                .to_string(),
            extra_context: v
                .get("extra_context")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string(),
            workspace_dir,
            clarity_mode: v
                .get("clarity_mode")
                .and_then(|x| x.as_str())
                .map(ClarityMode::from_str_opt)
                .unwrap_or(ClarityMode::Auto),
            thinking_level: v
                .get("thinking_level")
                .or_else(|| v.get("effort"))
                .and_then(|x| x.as_str())
                .map(ThinkingLevel::from_str_opt)
                .unwrap_or(ThinkingLevel::Auto),
            deep_thinking: v
                .get("deep_thinking")
                .and_then(|x| x.as_bool())
                .unwrap_or(false),
            min_lines: v
                .get("min_lines")
                .and_then(|x| x.as_u64())
                .map(|n| (n as usize).min(5000))
                .unwrap_or(0),
            variation_seed: v
                .get("variation_seed")
                .and_then(|x| x.as_u64())
                .unwrap_or(0),
            use_local_slm: v
                .get("use_local_slm")
                .and_then(|x| x.as_bool())
                .unwrap_or(false),
            save_history: v
                .get("save_history")
                .and_then(|x| x.as_bool())
                .unwrap_or(true),
        })
    }
}

#[derive(Debug, Clone)]
pub struct ClarificationNote {
    pub original_term: String,
    pub clarified_term: String,
    pub reason: String,
}

impl ClarificationNote {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("original_term", JsonValue::str_val(&self.original_term)),
            ("clarified_term", JsonValue::str_val(&self.clarified_term)),
            ("reason", JsonValue::str_val(&self.reason)),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct ComplianceReport {
    pub status: ComplianceStatus,
    pub clarity_mode: ClarityMode,
    pub ambiguity_score: f64,
    pub notes_categories: Vec<String>,
    pub clarifications: Vec<ClarificationNote>,
    pub clean_session_title: String,
    pub summary: String,
}

impl ComplianceReport {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("status", JsonValue::str_val(self.status.as_str())),
            ("clarity_mode", JsonValue::str_val(self.clarity_mode.as_str())),
            (
                "ambiguity_score",
                JsonValue::Number(round2(self.ambiguity_score)),
            ),
            ("notes_categories", JsonValue::arr_str(&self.notes_categories)),
            (
                "clarifications",
                JsonValue::Array(self.clarifications.iter().map(|c| c.to_json()).collect()),
            ),
            ("clean_session_title", JsonValue::str_val(&self.clean_session_title)),
            ("summary", JsonValue::str_val(&self.summary)),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct DomainScore {
    pub domain: String,
    pub label: String,
    pub confidence: f64,
}

#[derive(Debug, Clone)]
pub struct ModelVote {
    pub model_name: String,
    pub top_domain: String,
    pub confidence: f64,
}

#[derive(Debug, Clone)]
pub struct NearestPattern {
    pub text: String,
    pub domain: String,
    pub archetype: String,
    pub similarity: f64,
}

#[derive(Debug, Clone)]
pub struct MatchedSkill {
    pub id: String,
    pub source: String,
    pub domain: String,
    pub title: String,
    pub score: f64,
    pub principles: Vec<String>,
    pub verification: Vec<String>,
}

impl MatchedSkill {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("id", JsonValue::str_val(&self.id)),
            ("source", JsonValue::str_val(&self.source)),
            ("domain", JsonValue::str_val(&self.domain)),
            ("title", JsonValue::str_val(&self.title)),
            ("score", JsonValue::Number(round4(self.score))),
            ("principles", JsonValue::arr_str(&self.principles)),
            ("verification", JsonValue::arr_str(&self.verification)),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct ClassificationResult {
    pub domain: String,
    pub domain_label: String,
    pub domain_confidence: f64,
    pub top_domains: Vec<DomainScore>,
    pub archetype: String,
    pub archetype_label: String,
    pub archetype_confidence: f64,
    pub similarity_score: f64,
    pub is_ood: bool,
    pub ood_reason: Option<String>,
    pub dynamic_topic_focus: Vec<String>,
    pub ensemble_votes: Vec<ModelVote>,
    pub nearest_patterns: Vec<NearestPattern>,
    pub matched_skills: Vec<MatchedSkill>,
}

impl ClassificationResult {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("domain", JsonValue::str_val(&self.domain)),
            ("domain_label", JsonValue::str_val(&self.domain_label)),
            (
                "domain_confidence",
                JsonValue::Number(round4(self.domain_confidence)),
            ),
            (
                "top_domains",
                JsonValue::Array(
                    self.top_domains
                        .iter()
                        .map(|d| {
                            JsonValue::obj(vec![
                                ("domain", JsonValue::str_val(&d.domain)),
                                ("label", JsonValue::str_val(&d.label)),
                                ("confidence", JsonValue::Number(round4(d.confidence))),
                            ])
                        })
                        .collect(),
                ),
            ),
            ("archetype", JsonValue::str_val(&self.archetype)),
            ("archetype_label", JsonValue::str_val(&self.archetype_label)),
            (
                "archetype_confidence",
                JsonValue::Number(round4(self.archetype_confidence)),
            ),
            (
                "similarity_score",
                JsonValue::Number(round4(self.similarity_score)),
            ),
            ("is_ood", JsonValue::Bool(self.is_ood)),
            (
                "ood_reason",
                match &self.ood_reason {
                    Some(r) => JsonValue::str_val(r),
                    None => JsonValue::Null,
                },
            ),
            (
                "dynamic_topic_focus",
                JsonValue::arr_str(&self.dynamic_topic_focus),
            ),
            (
                "ensemble_votes",
                JsonValue::Array(
                    self.ensemble_votes
                        .iter()
                        .map(|v| {
                            JsonValue::obj(vec![
                                ("model", JsonValue::str_val(&v.model_name)),
                                ("top_domain", JsonValue::str_val(&v.top_domain)),
                                ("confidence", JsonValue::Number(round4(v.confidence))),
                            ])
                        })
                        .collect(),
                ),
            ),
            (
                "nearest_patterns",
                JsonValue::Array(
                    self.nearest_patterns
                        .iter()
                        .map(|p| {
                            JsonValue::obj(vec![
                                ("text", JsonValue::str_val(&p.text)),
                                ("domain", JsonValue::str_val(&p.domain)),
                                ("archetype", JsonValue::str_val(&p.archetype)),
                                ("similarity", JsonValue::Number(round4(p.similarity))),
                            ])
                        })
                        .collect(),
                ),
            ),
            (
                "matched_skills",
                JsonValue::Array(self.matched_skills.iter().map(|s| s.to_json()).collect()),
            ),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct ExtractedEntities {
    pub detected_language: String,
    pub languages_and_tech: Vec<String>,
    pub platforms_and_os: Vec<String>,
    pub tools_and_formats: Vec<String>,
    pub file_paths: Vec<String>,
    pub numeric_constraints: Vec<String>,
    pub negative_constraints: Vec<String>,
    pub implicit_goals: Vec<String>,
    pub key_topics: Vec<String>,
    pub detected_gaps: Vec<String>,
}

impl ExtractedEntities {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("detected_language", JsonValue::str_val(&self.detected_language)),
            ("languages_and_tech", JsonValue::arr_str(&self.languages_and_tech)),
            ("platforms_and_os", JsonValue::arr_str(&self.platforms_and_os)),
            ("tools_and_formats", JsonValue::arr_str(&self.tools_and_formats)),
            ("file_paths", JsonValue::arr_str(&self.file_paths)),
            ("numeric_constraints", JsonValue::arr_str(&self.numeric_constraints)),
            ("negative_constraints", JsonValue::arr_str(&self.negative_constraints)),
            ("implicit_goals", JsonValue::arr_str(&self.implicit_goals)),
            ("key_topics", JsonValue::arr_str(&self.key_topics)),
            ("detected_gaps", JsonValue::arr_str(&self.detected_gaps)),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct ScoreBreakdown {
    pub clarity: f64,
    pub specificity: f64,
    pub structure: f64,
    pub context_richness: f64,
    pub ground_truth_rigor: f64,
    pub policy_compliance: f64,
    pub overall: f64,
    pub line_count: usize,
    pub word_count: usize,
    pub char_count: usize,
    pub estimated_tokens: usize,
}

impl ScoreBreakdown {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("clarity", JsonValue::Number(round2(self.clarity))),
            ("specificity", JsonValue::Number(round2(self.specificity))),
            ("structure", JsonValue::Number(round2(self.structure))),
            ("context_richness", JsonValue::Number(round2(self.context_richness))),
            (
                "ground_truth_rigor",
                JsonValue::Number(round2(self.ground_truth_rigor)),
            ),
            (
                "policy_compliance",
                JsonValue::Number(round2(self.policy_compliance)),
            ),
            ("overall", JsonValue::Number(round2(self.overall))),
            ("line_count", JsonValue::Number(self.line_count as f64)),
            ("word_count", JsonValue::Number(self.word_count as f64)),
            ("char_count", JsonValue::Number(self.char_count as f64)),
            (
                "estimated_tokens",
                JsonValue::Number(self.estimated_tokens as f64),
            ),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct QualityComparison {
    pub before: ScoreBreakdown,
    pub after: ScoreBreakdown,
    pub improvement_delta: f64,
    pub improvements_applied: Vec<String>,
}

impl QualityComparison {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("before", self.before.to_json()),
            ("after", self.after.to_json()),
            (
                "improvement_delta",
                JsonValue::Number(round2(self.improvement_delta)),
            ),
            (
                "improvements_applied",
                JsonValue::arr_str(&self.improvements_applied),
            ),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct OptimizeResponse {
    pub id: Option<u64>,
    pub engine_mode: String,
    pub slm_used: bool,
    pub slm_status: String,
    pub latency_ms: f64,
    pub raw_prompt: String,
    pub normalized_prompt: String,
    pub optimized_prompt: String,
    pub output_format: PromptFormat,
    pub depth: PromptDepth,
    pub output_language: String,
    pub profile_id: String,
    pub classification: ClassificationResult,
    pub entities: ExtractedEntities,
    pub compliance: ComplianceReport,
    pub thinking_trace: ThinkingTrace,
    pub workspace_scan: Option<WorkspaceScanReport>,
    pub quality: QualityComparison,
    pub ai_comprehension_notes: Vec<String>,
    pub scope_redirect: Option<String>,
}

impl OptimizeResponse {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            (
                "id",
                match self.id {
                    Some(i) => JsonValue::Number(i as f64),
                    None => JsonValue::Null,
                },
            ),
            ("engine_mode", JsonValue::str_val(&self.engine_mode)),
            ("slm_used", JsonValue::Bool(self.slm_used)),
            ("slm_status", JsonValue::str_val(&self.slm_status)),
            ("latency_ms", JsonValue::Number(round2(self.latency_ms))),
            ("raw_prompt", JsonValue::str_val(&self.raw_prompt)),
            ("normalized_prompt", JsonValue::str_val(&self.normalized_prompt)),
            ("optimized_prompt", JsonValue::str_val(&self.optimized_prompt)),
            ("output_format", JsonValue::str_val(self.output_format.as_str())),
            ("depth", JsonValue::str_val(self.depth.as_str())),
            ("output_language", JsonValue::str_val(&self.output_language)),
            ("profile_id", JsonValue::str_val(&self.profile_id)),
            ("classification", self.classification.to_json()),
            ("entities", self.entities.to_json()),
            ("compliance", self.compliance.to_json()),
            ("thinking_trace", self.thinking_trace.to_json()),
            (
                "workspace_scan",
                match &self.workspace_scan {
                    Some(w) => w.to_json(),
                    None => JsonValue::Null,
                },
            ),
            ("quality", self.quality.to_json()),
            (
                "ai_comprehension_notes",
                JsonValue::arr_str(&self.ai_comprehension_notes),
            ),
            (
                "scope_redirect",
                JsonValue::str_val(self.scope_redirect.clone().unwrap_or_default()),
            ),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct TrainingSample {
    pub text: String,
    pub domain: String,
    pub archetype: String,
}

#[derive(Debug, Clone)]
pub struct DomainCvStat {
    pub domain: String,
    pub accuracy: f64,
    pub support: usize,
}

#[derive(Debug, Clone)]
pub struct TrainMetrics {
    pub samples_total: usize,
    pub trained_skills_count: usize,
    pub domains_count: usize,
    pub archetypes_count: usize,
    pub vocab_size: usize,
    pub mlp_hidden_units: usize,
    pub epochs_trained: usize,
    pub domain_cv_accuracy: f64,
    pub archetype_cv_accuracy: f64,
    pub per_domain_cv: Vec<DomainCvStat>,
    pub artifact_path: String,
    pub artifact_size_kb: f64,
    pub train_time_ms: f64,
}

impl TrainMetrics {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("samples_total", JsonValue::Number(self.samples_total as f64)),
            (
                "trained_skills_count",
                JsonValue::Number(self.trained_skills_count as f64),
            ),
            ("domains_count", JsonValue::Number(self.domains_count as f64)),
            (
                "archetypes_count",
                JsonValue::Number(self.archetypes_count as f64),
            ),
            ("vocab_size", JsonValue::Number(self.vocab_size as f64)),
            (
                "mlp_hidden_units",
                JsonValue::Number(self.mlp_hidden_units as f64),
            ),
            (
                "epochs_trained",
                JsonValue::Number(self.epochs_trained as f64),
            ),
            (
                "domain_cv_accuracy",
                JsonValue::Number(round4(self.domain_cv_accuracy)),
            ),
            (
                "archetype_cv_accuracy",
                JsonValue::Number(round4(self.archetype_cv_accuracy)),
            ),
            (
                "per_domain_cv",
                JsonValue::Array(
                    self.per_domain_cv
                        .iter()
                        .map(|s| {
                            JsonValue::obj(vec![
                                ("domain", JsonValue::str_val(&s.domain)),
                                ("accuracy", JsonValue::Number(round4(s.accuracy))),
                                ("support", JsonValue::Number(s.support as f64)),
                            ])
                        })
                        .collect(),
                ),
            ),
            ("artifact_path", JsonValue::str_val(&self.artifact_path)),
            (
                "artifact_size_kb",
                JsonValue::Number(round2(self.artifact_size_kb)),
            ),
            ("train_time_ms", JsonValue::Number(round2(self.train_time_ms))),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct HistoryItem {
    pub id: u64,
    pub created_at: String,
    pub raw_prompt: String,
    pub optimized_prompt: String,
    pub domain: String,
    pub archetype: String,
    pub output_format: String,
    pub depth: String,
    pub compliance_status: String,
    pub score_before: f64,
    pub score_after: f64,
    pub profile_id: String,
}

impl HistoryItem {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("id", JsonValue::Number(self.id as f64)),
            ("created_at", JsonValue::str_val(&self.created_at)),
            ("raw_prompt", JsonValue::str_val(&self.raw_prompt)),
            ("optimized_prompt", JsonValue::str_val(&self.optimized_prompt)),
            ("domain", JsonValue::str_val(&self.domain)),
            ("archetype", JsonValue::str_val(&self.archetype)),
            ("output_format", JsonValue::str_val(&self.output_format)),
            ("depth", JsonValue::str_val(&self.depth)),
            (
                "compliance_status",
                JsonValue::str_val(&self.compliance_status),
            ),
            ("score_before", JsonValue::Number(round2(self.score_before))),
            ("score_after", JsonValue::Number(round2(self.score_after))),
            ("profile_id", JsonValue::str_val(&self.profile_id)),
        ])
    }

    pub fn from_json(v: &JsonValue) -> Option<Self> {
        Some(Self {
            id: v.get("id")?.as_u64()?,
            created_at: v.get("created_at")?.as_str()?.to_string(),
            raw_prompt: v.get("raw_prompt")?.as_str()?.to_string(),
            optimized_prompt: v.get("optimized_prompt")?.as_str()?.to_string(),
            domain: v.get("domain")?.as_str()?.to_string(),
            archetype: v.get("archetype")?.as_str()?.to_string(),
            output_format: v.get("output_format")?.as_str()?.to_string(),
            depth: v.get("depth")?.as_str()?.to_string(),
            compliance_status: v.get("compliance_status")?.as_str()?.to_string(),
            score_before: v.get("score_before")?.as_f64()?,
            score_after: v.get("score_after")?.as_f64()?,
            profile_id: v
                .get("profile_id")
                .and_then(|x| x.as_str())
                .unwrap_or("universal_engineer")
                .to_string(),
        })
    }
}

pub fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

pub fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}
