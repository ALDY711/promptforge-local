"use strict";

(() => {
  const $ = (id) => document.getElementById(id);

  const state = {
    lastResult: null,
    variationCounter: 0,
  };

  function showToast(msg) {
    const el = $("toast");
    el.textContent = msg;
    el.hidden = false;
    clearTimeout(showToast._timer);
    showToast._timer = setTimeout(() => {
      el.hidden = true;
    }, 2600);
  }

  async function api(path, options = {}) {
    const res = await fetch(path, {
      headers: { "Content-Type": "application/json" },
      ...options,
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || `HTTP ${res.status}`);
    }
    return data;
  }

  async function loadHealthAndMetadata() {
    try {
      const [h, meta] = await Promise.all([
        api("/api/v1/health?probe_slm=true"),
        api("/api/v1/profiles"),
      ]);
      $("pillEngine").textContent =
        `4-Model AI • ${h.domains_count} Domain • ${h.trained_skills_count || 0} Skills • ${h.vocab_size} Fitur`;
      $("pillRam").textContent = `RAM: ${h.memory_rss_mb} MB`;
      if (h.qwen_gguf && h.qwen_gguf.loaded) {
        $("pillSlm").textContent = `${h.qwen_gguf.model_name} (AVX2 Rust • Aktif)`;
        $("pillSlm").classList.add("pill-ok");
      } else if (h.local_slm && h.local_slm.available) {
        $("pillSlm").textContent = `SLM: ${h.local_slm.model_name || h.local_slm.backend}`;
        $("pillSlm").classList.add("pill-ok");
      } else if (h.minimind_rust && h.minimind_rust.loaded) {
        $("pillSlm").textContent = `MiniMind-ID Rust (${(h.minimind_rust.parameters / 1e6).toFixed(2)}M • DeepThink)`;
        $("pillSlm").classList.add("pill-ok");
      } else {
        $("pillSlm").textContent = "SLM: Opsional (Mode Rust AI)";
      }

      if (meta.domains && meta.domains.length > 0) {
        const domSel = $("sampleDomain");
        domSel.innerHTML = "";
        for (const d of meta.domains) {
          const opt = document.createElement("option");
          opt.value = d.id;
          opt.textContent = `${d.id} — ${d.label_id}`;
          domSel.appendChild(opt);
        }
      }
      if (meta.archetypes && meta.archetypes.length > 0) {
        const archSel = $("sampleArchetype");
        archSel.innerHTML = "";
        for (const a of meta.archetypes) {
          const opt = document.createElement("option");
          opt.value = a.id;
          opt.textContent = `${a.id} — ${a.label_id}`;
          archSel.appendChild(opt);
        }
      }
    } catch (_) {
      $("pillEngine").textContent = "Server Terputus";
    }
  }

  function renderResult(res) {
    state.lastResult = res;
    $("optimizedOutput").textContent = res.optimized_prompt;
    $("btnCopy").disabled = false;
    $("btnDownload").disabled = false;

    const qAfter = res.quality.after;
    const qBefore = res.quality.before;
    const lineCount =
      qAfter.line_count || (res.optimized_prompt ? res.optimized_prompt.split("\n").length : 0);
    $("outputMeta").textContent =
      `${res.output_format.toUpperCase()} • ${res.depth} • ${lineCount} baris • ${qAfter.word_count} kata (~${qAfter.estimated_tokens} token) • ${res.latency_ms} ms`;

    $("diagCard").hidden = false;
    $("latencyBadge").textContent =
      `${res.latency_ms} ms • sim ${(res.classification.similarity_score || 0).toFixed(3)} • ${res.engine_mode}`;
    $("diagDomain").textContent = res.classification.domain_label;
    $("diagDomainConf").textContent = res.classification.is_ood
      ? "Mode Zero-Shot OOD Adaptif"
      : `Keyakinan ${(res.classification.domain_confidence * 100).toFixed(1)}%`;
    $("diagArchetype").textContent = res.classification.archetype_label;
    $("diagArchConf").textContent = `Keyakinan ${(res.classification.archetype_confidence * 100).toFixed(1)}%`;
    $("diagScore").textContent = `${qBefore.overall.toFixed(1)} -> ${qAfter.overall.toFixed(1)}`;
    $("diagDelta").textContent = `Naik +${res.quality.improvement_delta.toFixed(1)} poin`;

    // OOD notice
    if (res.classification.is_ood && res.classification.ood_reason) {
      $("oodWrap").hidden = false;
      $("diagOod").textContent = res.classification.ood_reason;
    } else {
      $("oodWrap").hidden = true;
    }

    // Safe workspace pre-scan summary
    const wsWrap = $("workspaceWrap");
    const wsEl = $("diagWorkspace");
    if (wsWrap && wsEl && res.workspace_scan) {
      wsWrap.hidden = false;
      wsEl.textContent = res.workspace_scan.summary;
    } else if (wsWrap) {
      wsWrap.hidden = true;
    }

    // Deep Thinking 5-Round Test-Time Compute summary
    const dtWrap = $("deepThinkWrap");
    const dtMeta = $("diagDeepThinkMeta");
    const dtList = $("diagDeepThinkList");
    if (dtWrap && dtList && res.thinking_trace && res.thinking_trace.deep_thinking) {
      const dt = res.thinking_trace.deep_thinking;
      dtWrap.hidden = false;
      dtMeta.textContent =
        `Deep Thinking ${dt.rounds_executed} Putaran • ${dt.candidates_evaluated} Kandidat • ${dt.minimind_rollouts} Rollout MiniMind-ID • Kritik ${dt.initial_critic_score} -> ${dt.winning_critic_score} (${dt.elapsed_ms} ms)`;
      dtList.innerHTML = "";
      for (const c of dt.decomposed_clauses || []) {
        const li = document.createElement("li");
        li.textContent = `Klausa: ${c}`;
        dtList.appendChild(li);
      }
      if (dt.minimind_thinking) {
        for (const line of dt.minimind_thinking.split("\n")) {
          if (line.trim()) {
            const li = document.createElement("li");
            li.textContent = `<think> ${line.trim()}`;
            dtList.appendChild(li);
          }
        }
      }
      for (const r of dt.critic_repairs || []) {
        const li = document.createElement("li");
        li.textContent = `Perbaikan: ${r}`;
        dtList.appendChild(li);
      }
    } else if (dtWrap) {
      dtWrap.hidden = true;
    }

    // 6-stage local Thinking Trace (Planner -> Executor)
    const thWrap = $("thinkingWrap");
    const thMeta = $("diagThinkingMeta");
    const thList = $("diagThinkingSteps");
    if (thWrap && thList && res.thinking_trace) {
      const tr = res.thinking_trace;
      thWrap.hidden = false;
      thMeta.textContent = `Thinking Lokal: ${(tr.resolved_level || "auto").toUpperCase()} • Kompleksitas ${tr.complexity_score}/10 • ${tr.provider_spec ? tr.provider_spec.api_level_label : ""} • Kompaksi ${tr.compaction_strategy}`;
      thList.innerHTML = "";
      for (const st of tr.steps || []) {
        const li = document.createElement("li");
        li.textContent = `[${st.step}:${st.phase}] ${st.title} — ${st.detail}`;
        thList.appendChild(li);
      }
    } else if (thWrap) {
      thWrap.hidden = true;
    }

    // Matched trained .gemini & GEMINI.md skills
    const skWrap = $("skillsWrap");
    const skEl = $("diagSkills");
    if (skWrap && skEl) {
      skEl.innerHTML = "";
      const skills = res.classification.matched_skills || [];
      if (skills.length > 0) {
        skWrap.hidden = false;
        for (const s of skills) {
          const t = document.createElement("span");
          t.className = "tag";
          t.textContent = `${s.id} (${(s.score * 100).toFixed(0)}%)`;
          t.title = `${s.title} — ${s.source}`;
          skEl.appendChild(t);
        }
      } else {
        skWrap.hidden = true;
      }
    }

    // 4-model ensemble votes
    const votesEl = $("diagVotes");
    votesEl.innerHTML = "";
    for (const v of res.classification.ensemble_votes || []) {
      const t = document.createElement("span");
      t.className = "tag";
      t.textContent = `${v.model}: ${v.top_domain} (${(v.confidence * 100).toFixed(0)}%)`;
      votesEl.appendChild(t);
    }

    // 6 quality dimension bars
    const barsEl = $("scoreBars");
    barsEl.innerHTML = "";
    const dims = [
      ["Kejelasan", qAfter.clarity],
      ["Spesifisitas", qAfter.specificity],
      ["Struktur AI", qAfter.structure],
      ["Kekayaan Konteks", qAfter.context_richness],
      ["Ground Truth + CoV", qAfter.ground_truth_rigor],
      ["Fokus & Kepatuhan", qAfter.policy_compliance],
    ];
    for (const [label, val] of dims) {
      const row = document.createElement("div");
      row.className = "bar-row";

      const top = document.createElement("div");
      top.className = "bar-top";
      const s1 = document.createElement("span");
      s1.textContent = label;
      const s2 = document.createElement("span");
      s2.textContent = `${val.toFixed(0)}/100`;
      top.append(s1, s2);

      const track = document.createElement("div");
      track.className = "bar-track";
      const fill = document.createElement("div");
      fill.className = "bar-fill";
      fill.style.width = `${Math.max(0, Math.min(100, val))}%`;
      track.appendChild(fill);

      row.append(top, track);
      barsEl.appendChild(row);
    }

    const titleInfo = res.compliance.clean_session_title
      ? ` • Judul Sesi: ${res.compliance.clean_session_title}`
      : "";
    $("diagClarity").textContent =
      `[${res.compliance.status.toUpperCase()}] ${res.compliance.summary}${titleInfo}`;

    const entEl = $("diagEntities");
    entEl.innerHTML = "";
    const allTags = [
      ...(res.entities.key_topics || []).map((k) => `topik: ${k}`),
      ...(res.entities.languages_and_tech || []),
      ...(res.entities.platforms_and_os || []),
      ...(res.entities.tools_and_formats || []),
      ...(res.entities.numeric_constraints || []),
      ...(res.entities.negative_constraints || []),
    ];
    if (allTags.length === 0) {
      const t = document.createElement("span");
      t.className = "tag";
      t.textContent = "Umum / lintas topik";
      entEl.appendChild(t);
    } else {
      for (const item of allTags) {
        const t = document.createElement("span");
        t.className = "tag";
        t.textContent = item;
        entEl.appendChild(t);
      }
    }

    // Nearest semantic memory patterns
    const nWrap = $("neighborsWrap");
    const nList = $("diagNeighbors");
    nList.innerHTML = "";
    const patterns = res.classification.nearest_patterns || [];
    if (patterns.length > 0) {
      nWrap.hidden = false;
      for (const p of patterns) {
        const li = document.createElement("li");
        li.textContent = `[${p.domain} • sim ${(p.similarity * 100).toFixed(0)}%] ${p.text}`;
        nList.appendChild(li);
      }
    } else {
      nWrap.hidden = true;
    }

    const clarWrap = $("clarificationsWrap");
    const clarList = $("diagClarifications");
    clarList.innerHTML = "";
    if (res.compliance.clarifications && res.compliance.clarifications.length > 0) {
      clarWrap.hidden = false;
      for (const c of res.compliance.clarifications) {
        const li = document.createElement("li");
        li.textContent = `${c.clarified_term} — ${c.reason}`;
        clarList.appendChild(li);
      }
    } else {
      clarWrap.hidden = true;
    }

    const gapsWrap = $("gapsWrap");
    const gapsList = $("diagGaps");
    gapsList.innerHTML = "";
    if (res.entities.detected_gaps && res.entities.detected_gaps.length > 0) {
      gapsWrap.hidden = false;
      for (const g of res.entities.detected_gaps) {
        const li = document.createElement("li");
        li.textContent = g;
        gapsList.appendChild(li);
      }
    } else {
      gapsWrap.hidden = true;
    }
  }

  async function runOptimize(variationSeed = 0) {
    const rawPrompt = $("rawPrompt").value.trim();
    if (rawPrompt.length < 2) {
      showToast("Masukkan prompt mentah terlebih dahulu.");
      return;
    }
    const btn = $("btnOptimize");
    const isDeep = $("deepThinking") ? $("deepThinking").checked : true;
    btn.disabled = true;
    const tStart = performance.now();
    let thinkTimer = null;
    if (isDeep) {
      btn.textContent = "Sedang Berpikir Mendalam... (0.0 dtk)";
      thinkTimer = setInterval(() => {
        const sec = ((performance.now() - tStart) / 1000).toFixed(1);
        btn.textContent = `Sedang Berpikir Mendalam... (${sec} dtk)`;
      }, 200);
    } else {
      btn.textContent = "Memproses...";
    }
    try {
      const payload = {
        raw_prompt: rawPrompt,
        output_format: $("outputFormat").value,
        depth: $("depth").value,
        min_lines: $("minLines") ? parseInt($("minLines").value || "0", 10) || 0 : 0,
        output_language: $("outputLanguage").value,
        clarity_mode: $("clarityMode").value,
        thinking_level: $("thinkingLevel") ? $("thinkingLevel").value : "auto",
        deep_thinking: isDeep,
        target_model: $("targetModel").value,
        profile_id: $("profileId").value,
        extra_context: $("extraContext").value.trim(),
        workspace_dir: $("workspaceDir") ? $("workspaceDir").value.trim() : "",
        variation_seed: variationSeed,
        use_local_slm: $("useLocalSlm").checked,
        save_history: true,
      };
      const res = await api("/api/v1/optimize", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      renderResult(res);
      if (res.scope_redirect) {
        const meta = $("outputMeta");
        meta.textContent = `${meta.textContent} • Pengalihan ruang lingkup: ${res.scope_redirect}`;
      }
      await loadHistory();
      showToast(
        res.scope_redirect
          ? "Sebagian permintaan dialihkan ke cakupan yang bisa dibantu — lihat catatan di bawah hasil."
          : `Prompt selesai dalam ${res.latency_ms} ms!`
      );
    } catch (err) {
      showToast(`Gagal: ${err.message}`);
    } finally {
      if (thinkTimer) clearInterval(thinkTimer);
      btn.disabled = false;
      btn.textContent = "Kompilasi Prompt Panjang";
    }
  }

  async function loadHistory() {
    try {
      const data = await api("/api/v1/history?limit=20");
      const list = $("historyList");
      list.innerHTML = "";
      if (!data.items || data.items.length === 0) {
        const p = document.createElement("p");
        p.className = "empty-hint";
        p.textContent = "Belum ada riwayat lokal.";
        list.appendChild(p);
        return;
      }
      for (const item of data.items) {
        const card = document.createElement("div");
        card.className = "history-item";
        const top = document.createElement("div");
        top.className = "history-top";
        const left = document.createElement("span");
        left.textContent = `#${item.id} • ${item.domain} • ${item.output_format.toUpperCase()}`;
        const right = document.createElement("span");
        right.textContent = `${item.score_before.toFixed(0)} -> ${item.score_after.toFixed(0)}`;
        top.append(left, right);

        const raw = document.createElement("div");
        raw.className = "history-raw";
        raw.textContent = item.raw_prompt;

        card.append(top, raw);
        card.addEventListener("click", () => {
          $("rawPrompt").value = item.raw_prompt;
          $("optimizedOutput").textContent = item.optimized_prompt;
          $("btnCopy").disabled = false;
          $("btnDownload").disabled = false;
          state.lastResult = {
            optimized_prompt: item.optimized_prompt,
            output_format: item.output_format,
          };
          $("outputMeta").textContent = `Dimuat dari riwayat #${item.id} (${item.created_at})`;
          showToast(`Riwayat #${item.id} dimuat.`);
        });
        list.appendChild(card);
      }
    } catch (_) {
      // Abaikan bila server belum siap.
    }
  }

  async function copyOutput() {
    if (!state.lastResult) return;
    const text = state.lastResult.optimized_prompt;
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
      } else {
        const ta = document.createElement("textarea");
        ta.value = text;
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        ta.remove();
      }
      showToast("Prompt berhasil disalin ke clipboard!");
    } catch (_) {
      showToast("Gagal menyalin otomatis — pilih teks manual.");
    }
  }

  function downloadOutput() {
    if (!state.lastResult) return;
    const fmt = state.lastResult.output_format || "xml";
    const ext =
      fmt === "json"
        ? "json"
        : fmt === "markdown" || fmt === "costar" || fmt === "hikayat"
        ? "md"
        : "txt";
    const blob = new Blob([state.lastResult.optimized_prompt], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `promptforge-v2-output.${ext}`;
    a.click();
    URL.revokeObjectURL(url);
    showToast(`Diunduh sebagai promptforge-v2-output.${ext}`);
  }

  $("btnOptimize").addEventListener("click", () => runOptimize(0));
  if ($("btnVary")) {
    $("btnVary").addEventListener("click", () => {
      state.variationCounter += 1;
      runOptimize(state.variationCounter);
    });
  }
  $("btnClear").addEventListener("click", () => {
    $("rawPrompt").value = "";
    $("extraContext").value = "";
    $("rawPrompt").focus();
  });
  $("btnCopy").addEventListener("click", copyOutput);
  $("btnDownload").addEventListener("click", downloadOutput);

  $("rawPrompt").addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      runOptimize();
    }
  });

  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      $("rawPrompt").value = chip.dataset.example || "";
      if (chip.dataset.format) {
        $("outputFormat").value = chip.dataset.format;
      }
      runOptimize();
    });
  });

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const target = btn.dataset.tab;
      $("historyTab").hidden = target !== "historyTab";
      $("trainTab").hidden = target !== "trainTab";
    });
  });

  $("btnClearHistory").addEventListener("click", async () => {
    try {
      await api("/api/v1/history", { method: "DELETE" });
      await loadHistory();
      showToast("Riwayat lokal dibersihkan.");
    } catch (err) {
      showToast(`Gagal: ${err.message}`);
    }
  });

  $("btnRetrain").addEventListener("click", async () => {
    $("trainStatus").textContent = "Melatih ulang 4-Model AI Rust (5-Fold CV paralel + Neural MLP)...";
    try {
      const m = await api("/api/v1/train", { method: "POST", body: "{}" });
      $("trainStatus").textContent =
        `Selesai ${m.train_time_ms} ms • ${m.samples_total} sampel • CV Domain ${(m.domain_cv_accuracy * 100).toFixed(1)}% • CV Arketipe ${(m.archetype_cv_accuracy * 100).toFixed(1)}% • Artefak ${m.artifact_size_kb} KB`;
      await loadHealthAndMetadata();
      showToast("4-Model AI lokal selesai dilatih ulang!");
    } catch (err) {
      $("trainStatus").textContent = `Error: ${err.message}`;
    }
  });

  $("btnAddSample").addEventListener("click", async () => {
    const text = $("sampleText").value.trim();
    if (text.length < 4) {
      showToast("Teks contoh minimal 4 karakter.");
      return;
    }
    $("trainStatus").textContent = "Menambahkan sampel & melatih ulang 4-Model AI...";
    try {
      const res = await api("/api/v1/samples", {
        method: "POST",
        body: JSON.stringify({
          text,
          domain: $("sampleDomain").value,
          archetype: $("sampleArchetype").value,
        }),
      });
      const m = res.train_metrics;
      $("sampleText").value = "";
      $("trainStatus").textContent =
        `Sampel kustom #${res.custom_samples_count} disimpan • Total ${m.samples_total} sampel • CV Domain ${(m.domain_cv_accuracy * 100).toFixed(1)}% • CV Arketipe ${(m.archetype_cv_accuracy * 100).toFixed(1)}%`;
      await loadHealthAndMetadata();
      showToast("Model diperbarui dengan contoh baru!");
    } catch (err) {
      $("trainStatus").textContent = `Error: ${err.message}`;
    }
  });

  loadHealthAndMetadata();
  loadHistory();
})();
