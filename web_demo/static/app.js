const CIRC = 2 * Math.PI * 54;

const state = {
  models: [],
  modelsBySeed: {},
  counts: {},
  requestSeq: 0,
  uploadSeq: 0,
  split: "test",
  labelFilter: "all",
  page: 1,
  pageSize: 8,
  totalPages: 1,
  showTruth: false,
  sourceMode: "dataset", // dataset | upload
  selectedSample: null, // {id, label, label_tr, full_url, thumb_url}
  uploadB64: null,
  uploadName: null,
  selectedModel: "b3",
  selectedSeed: 42,
  viewerMode: "side-by-side",
  opacity: 80,
  comparePct: 50,
  lastResult: null,
  history: [],
  benchmarksLoaded: false,
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function fmtTr(val, digits = 4) {
  return Number(val).toFixed(digits).replace(".", ",");
}
function fmtPct(val, digits = 1) {
  return "%" + (Number(val) * 100).toFixed(digits).replace(".", ",");
}

// ── Navigation ────────────────────────────────────────────────────────────────
function switchView(name) {
  $$(".view").forEach((v) => { v.hidden = v.dataset.view !== name; });
  $$(".nav-item").forEach((a) => {
    const active = a.dataset.nav === name;
    a.classList.toggle("is-active", active);
    a.setAttribute("aria-current", active ? "page" : "false");
  });
  if (name === "benchmarks" && !state.benchmarksLoaded) loadBenchmarks();
  $("#sidebar").classList.remove("is-open");
  $("#sidebar-backdrop").hidden = true;
}

function bindNav() {
  $$(".nav-item").forEach((a) => {
    a.addEventListener("click", (e) => {
      e.preventDefault();
      switchView(a.dataset.nav);
    });
  });
  $("#desktop-menu-toggle").addEventListener("click", () => {
    if (window.innerWidth <= 800) {
      $("#sidebar").classList.add("is-open");
      $("#sidebar-backdrop").hidden = false;
    } else {
      const collapsed = document.body.classList.toggle("sidebar-collapsed");
      $("#desktop-menu-label").textContent = collapsed ? "Menüyü göster" : "Menüyü gizle";
      $("#desktop-menu-toggle").setAttribute("aria-expanded", String(!collapsed));
    }
  });
  $("#sidebar-close-mobile").addEventListener("click", () => {
    $("#sidebar").classList.remove("is-open");
    $("#sidebar-backdrop").hidden = true;
  });
  $("#sidebar-backdrop").addEventListener("click", () => {
    $("#sidebar").classList.remove("is-open");
    $("#sidebar-backdrop").hidden = true;
  });
}

// ── Init health & models ──────────────────────────────────────────────────────
async function initApp() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    if (!data.ok) throw new Error("Sunucu hazır değil");
    state.models = data.models;
    state.modelsBySeed = data.models_by_seed || {};
    state.counts = data.counts;

    const pill = $("#hw-pill");
    pill.textContent = `${data.gpu_name} · ${data.device} Hazır`;
    pill.classList.remove("is-loading");
    pill.classList.add("is-ok");

    // Seed availability based on locally installed weights
    const availSeeds = Array.isArray(data.available_seeds) ? data.available_seeds : [42, 123, 2026];
    if (data.weights_ready && availSeeds.length > 0) {
      if (!availSeeds.includes(state.selectedSeed)) {
        state.selectedSeed = availSeeds[0];
      }
      $$(".seed-btn").forEach((b) => {
        const s = Number(b.dataset.seed);
        const ok = availSeeds.includes(s);
        b.disabled = !ok;
        b.title = ok ? "" : "Bu tohum ağırlığı yerel olarak yüklü değil";
        b.classList.toggle("is-active", s === state.selectedSeed);
      });
    } else if (data.weights_ready === false) {
      showError("Eğitilmiş model ağırlıkları yerel olarak bulunamadı. Canlı sınıflandırma için önce web_demo/1_kurulum.bat dosyasını çalıştırın. 'Resmî Test & Modeller' sekmesini ağırlık olmadan da inceleyebilirsiniz.");
    }

    renderModels();

    if (data.has_dataset === false) {
      $("#sidebar-counts").textContent = "Dosya Yükleme Modu";
      const dPill = $("#dataset-pill");
      if (dPill) dPill.textContent = "Dosya Yükleme Modu · Ağırlıklar Yerel";
      $("#dataset-missing-note").hidden = false;
      $$("#source-dataset .picker-controls, #source-dataset .truth-toggle-row, #source-dataset #sample-grid, #source-dataset .pager").forEach((el) => { el.hidden = true; });
      const uploadTab = $('.tab-btn[data-src-tab="upload"]');
      if (uploadTab) uploadTab.click();
    } else {
      $("#sidebar-counts").textContent = `${data.counts.test.toLocaleString("tr-TR")} Test · ${data.counts.val.toLocaleString("tr-TR")} Val`;
      await loadSamples();
      // Auto-select first sample for instant one-click demo
      const firstTile = $(".sample-tile");
      if (firstTile) firstTile.click();
    }
  } catch (err) {
    $("#hw-pill").textContent = "Bağlantı hatası";
    showError("API bağlantısı kurulamadı: " + err.message);
  }
}

function renderModels() {
  const grid = $("#model-grid");
  grid.innerHTML = "";
  const allowedList = state.modelsBySeed[String(state.selectedSeed)];
  const hasSeedMap = Array.isArray(allowedList);
  if (hasSeedMap && allowedList.length > 0 && !allowedList.includes(state.selectedModel)) {
    state.selectedModel = allowedList[0];
  }
  state.models.forEach((m) => {
    const enabled = !hasSeedMap || allowedList.includes(m.id);
    const btn = document.createElement("button");
    btn.type = "button";
    btn.disabled = !enabled;
    if (!enabled) btn.title = "Bu modelin ağırlığı seçili tohumda yüklü değil";
    btn.className = "model-card" + (enabled && m.id === state.selectedModel ? " is-selected" : "") + (m.id === "b3" ? " is-best" : "");
    btn.setAttribute("role", "radio");
    btn.setAttribute("aria-checked", String(enabled && m.id === state.selectedModel));
    btn.innerHTML = `
      <div class="model-card-top">
        <span class="model-card-name">${m.short_name}</span>
        <span class="model-f1-pill">F1 ${fmtTr(m.test_macro_f1, 4)}</span>
      </div>
      <div class="model-card-desc">${m.description}</div>
    `;
    btn.addEventListener("click", () => {
      if (btn.disabled) return;
      state.selectedModel = m.id;
      $$(".model-card").forEach((c) => {
        c.classList.remove("is-selected");
        c.setAttribute("aria-checked", "false");
      });
      btn.classList.add("is-selected");
      btn.setAttribute("aria-checked", "true");
    });
    grid.appendChild(btn);
  });
}

// ── Samples loading ───────────────────────────────────────────────────────────
async function loadSamples() {
  const url = `/api/samples?split=${state.split}&label=${state.labelFilter}&page=${state.page}&page_size=${state.pageSize}`;
  const res = await fetch(url);
  const data = await res.json();
  state.page = data.page;
  state.totalPages = data.total_pages;
  $("#page-info").textContent = `Sayfa ${data.page} / ${data.total_pages} (${data.total.toLocaleString("tr-TR")} görüntü)`;
  $("#page-prev").disabled = data.page <= 1;
  $("#page-next").disabled = data.page >= data.total_pages;

  const grid = $("#sample-grid");
  grid.innerHTML = "";
  data.items.forEach((item) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "sample-tile" + (state.selectedSample?.id === item.id ? " is-selected" : "");
    btn.dataset.id = item.id;
    const dot = state.showTruth
      ? `<span class="truth-dot is-${item.label}" title="${item.label_tr}"></span>`
      : "";
    btn.innerHTML = `
      <img src="${item.thumb_url}" alt="${item.id}" loading="lazy">
      <div class="sample-tile-foot"><span>${item.id.replace("TEST-", "T").replace("VAL-", "V")}</span>${dot}</div>
    `;
    btn.addEventListener("click", () => selectSample(item));
    grid.appendChild(btn);
  });
}

function selectSample(item) {
  state.selectedSample = item;
  state.sourceMode = "dataset";
  $$(".sample-tile").forEach((t) => t.classList.toggle("is-selected", t.dataset.id === item.id));
  updateSelectedTag();
  updateRunButtons();
  // Preview chosen image immediately before classifying
  showPreClassificationPreview(item.full_url);
}

function resetResultState() {
  state.lastResult = null;
  state.requestSeq += 1;
  $("#loading-bar").hidden = true;
  $("#result-content").hidden = true;
  $("#result-empty").hidden = false;
  $("#result-source-tag").hidden = true;
  $("#compare-all-panel").hidden = true;
  ["#img-side-cam", "#img-cmp-cam", "#img-single-cam"].forEach((sel) => {
    const el = $(sel);
    el.removeAttribute("src");
    el.hidden = true;
  });
  $("#cam-unavailable").hidden = false;
  $("#cam-unavailable").textContent = "Isı haritası için 'Sınıflandır'a basın";
  $("#cam-caption").textContent = "Grad-CAM Dikkat Haritası";
  applyViewerMode();
  updateRunButtons();
}

function showPreClassificationPreview(src) {
  resetResultState();
  $("#viewer-empty").hidden = true;
  $("#viewer-stage").hidden = false;
  $("#img-side-base").src = src;
  $("#img-side-under").src = src;
  $("#img-cmp-base").src = src;
  $("#img-single-base").src = src;
}

function updateSelectedTag() {
  if (state.sourceMode === "upload" && state.uploadName) {
    $("#selected-sample-pill").textContent = `Dosya: ${state.uploadName.slice(0, 18)}`;
  } else if (state.selectedSample) {
    const labelPart = state.showTruth ? ` · ${state.selectedSample.label === 1 ? "Malign" : "Benign"}` : "";
    $("#selected-sample-pill").textContent = `Seçili: ${state.selectedSample.id}${labelPart}`;
  } else {
    $("#selected-sample-pill").textContent = "Seçili: —";
  }
}

function updateRunButtons() {
  const ready = (state.sourceMode === "dataset" && !!state.selectedSample)
    || (state.sourceMode === "upload" && !!state.uploadB64);
  $("#btn-classify").disabled = !ready;
  $("#btn-compare-all").disabled = !ready;
}

// ── Inference ─────────────────────────────────────────────────────────────────
function showError(msg) {
  const box = $("#error-box");
  if (!msg) { box.hidden = true; box.textContent = ""; return; }
  box.hidden = false;
  box.textContent = msg;
}

async function runPrediction(mode) {
  showError(null);
  const seq = ++state.requestSeq;
  $("#loading-bar").hidden = false;
  $("#loading-text").textContent = mode === "compare_all"
    ? "6 model aynı görüntü üzerinde çalıştırılıyor…"
    : `${state.selectedModel.toUpperCase()} (seed ${state.selectedSeed}) sınıflandırıyor + Grad-CAM üretiliyor…`;
  $("#btn-classify").disabled = true;
  $("#btn-compare-all").disabled = true;

  try {
    const body = {
      model_id: state.selectedModel,
      seed: state.selectedSeed,
      mode,
    };
    if (state.sourceMode === "dataset") body.sample_id = state.selectedSample.id;
    else body.image_b64 = state.uploadB64;

    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Tahmin başarısız");
    if (seq !== state.requestSeq) return;

    state.lastResult = data;
    renderResult(data);
    pushHistory(data);
  } catch (err) {
    if (seq === state.requestSeq) showError(err.message);
  } finally {
    if (seq === state.requestSeq) {
      $("#loading-bar").hidden = true;
      updateRunButtons();
    }
  }
}

function renderResult(data) {
  const p = data.primary;
  $("#result-empty").hidden = true;
  $("#result-content").hidden = false;
  const srcTag = $("#result-source-tag");
  srcTag.hidden = false;
  srcTag.textContent = data.source_tag;

  const banner = $("#verdict-banner");
  banner.classList.remove("is-benign", "is-malign");
  banner.classList.add(p.prediction === 1 ? "is-malign" : "is-benign");
  $("#verdict-title").textContent = p.prediction === 1 ? "KÖTÜ HUYLU · Malign (1)" : "İYİ HUYLU · Benign (0)";
  $("#verdict-conf").textContent = fmtPct(p.confidence, 1);

  const tb = $("#verdict-truth-badge");
  if (data.true_label !== null && state.showTruth) {
    tb.hidden = false;
    tb.className = "truth-badge " + (p.is_correct ? "is-ok" : "is-bad");
    tb.textContent = p.is_correct
      ? `✓ Doğru (Gerçek: ${data.true_label === 1 ? "Malign" : "Benign"})`
      : `✕ Yanlış (Gerçek: ${data.true_label === 1 ? "Malign" : "Benign"})`;
  } else {
    tb.hidden = true;
  }

  // Donut + probability bars
  const mal = p.prob_malignant;
  const ben = p.prob_benign;
  const arc = $("#donut-arc");
  arc.style.strokeDashoffset = String(CIRC * (1 - mal));
  arc.style.stroke = p.prediction === 1 ? "#dc2626" : "#10b981";
  $("#donut-pct").textContent = fmtPct(mal, 1);
  $("#prob-ben-txt").textContent = fmtPct(ben, 1);
  $("#prob-mal-txt").textContent = fmtPct(mal, 1);
  $("#prob-ben-bar").style.width = `${(ben * 100).toFixed(1)}%`;
  $("#prob-mal-bar").style.width = `${(mal * 100).toFixed(1)}%`;

  // KPIs
  $("#kpi-model").textContent = `${p.short_name} · s${p.seed}`;
  $("#kpi-time").textContent = `${fmtTr(p.inference_ms, 1)} ms`;
  $("#kpi-params").textContent = `${p.trainable_params.toLocaleString("tr-TR")} · ${p.epoch_tag}`;
  $("#kpi-device").textContent = p.device;
  $("#kpi-sha").textContent = `SHA-256: ${p.checkpoint_sha256}`;

  // Visual viewer + Grad-CAM
  $("#viewer-empty").hidden = true;
  $("#viewer-stage").hidden = false;
  $("#img-side-base").src = data.letterbox_b64;
  $("#img-side-under").src = data.letterbox_b64;
  $("#img-cmp-base").src = data.letterbox_b64;
  $("#img-single-base").src = data.letterbox_b64;

  const hasCam = !!p.gradcam_rgba_b64;
  $("#img-side-cam").hidden = !hasCam;
  $("#img-cmp-cam").hidden = !hasCam;
  $("#cam-unavailable").hidden = hasCam;
  if (hasCam) {
    $("#img-side-cam").src = p.gradcam_rgba_b64;
    $("#img-cmp-cam").src = p.gradcam_blend_b64;
    $("#img-single-cam").src = p.gradcam_rgba_b64;
    $("#cam-caption").textContent = `Grad-CAM Dikkat Haritası (${p.short_name})`;
  } else {
    $("#cam-unavailable").textContent = "Bu model Grad-CAM desteklemez";
    $("#cam-caption").textContent = "Görüntü Önizleme";
  }
  applyOpacity();
  applyCompareSlider();
  applyViewerMode();

  // 6-model comparison table
  const cmpPanel = $("#compare-all-panel");
  if (data.comparisons && data.comparisons.length) {
    cmpPanel.hidden = false;
    $("#cmp-seed-tag").textContent = `Seed ${p.seed}`;
    const tbody = $("#cmp-table-body");
    tbody.innerHTML = "";
    data.comparisons.forEach((row) => {
      const tr = document.createElement("tr");
      if (row.model_id === p.model_id) tr.className = "is-hl";
      const chipCls = row.prediction === 1 ? "is-malign" : "is-benign";
      let statusHtml = `<span class="chip is-neutral">Tahmin</span>`;
      if (data.true_label !== null && state.showTruth) {
        statusHtml = row.is_correct
          ? `<span class="chip is-benign">✓ Doğru</span>`
          : `<span class="chip is-malign">✕ Yanlış</span>`;
      }
      tr.innerHTML = `
        <td>${row.short_name}</td>
        <td><span class="chip ${chipCls}">${row.prediction === 1 ? "Malign (1)" : "Benign (0)"}</span></td>
        <td>${fmtPct(row.prob_malignant, 1)}</td>
        <td>${fmtTr(row.inference_ms, 1)} ms</td>
        <td>${row.official_test_f1 !== undefined ? fmtTr(row.official_test_f1, 4) : "—"}</td>
        <td>${statusHtml}</td>
      `;
      tbody.appendChild(tr);
    });
  } else {
    cmpPanel.hidden = true;
  }
}

function applyViewerMode() {
  const m = state.viewerMode;
  $$(".mode-btn").forEach((b) => b.classList.toggle("is-active", b.dataset.mode === m));
  $("#stage-side").hidden = m !== "side-by-side";
  $("#stage-compare").hidden = m !== "compare";
  $("#stage-single").hidden = !(m === "original" || m === "gradcam");
  const hasCam = !!state.lastResult?.primary?.gradcam_rgba_b64;
  $("#opacity-row").hidden = !(m === "side-by-side" || m === "gradcam") || !hasCam;
  if (m === "original") {
    $("#img-single-cam").hidden = true;
  } else if (m === "gradcam") {
    $("#img-single-cam").hidden = !hasCam;
  }
}

function applyOpacity() {
  const alpha = state.opacity / 100;
  $("#opacity-val").textContent = `%${state.opacity}`;
  $("#img-side-cam").style.opacity = String(alpha);
  $("#img-single-cam").style.opacity = String(alpha);
}

function applyCompareSlider() {
  $("#compare-val").textContent = `%${state.comparePct}`;
  const rightInset = 100 - state.comparePct;
  $("#img-cmp-cam").style.clipPath = `inset(0 ${rightInset}% 0 0)`;
  $("#compare-divider").style.left = `${state.comparePct}%`;
}

// ── History (in-memory only) ──────────────────────────────────────────────────
function pushHistory(result) {
  const p = result.primary;
  state.history.unshift({
    ts: new Date().toLocaleTimeString("tr-TR"),
    result,
  });
  if (state.history.length > 30) state.history.pop();
  const badge = $("#history-count-pill");
  badge.hidden = false;
  badge.textContent = String(state.history.length);
  renderHistory();
}

function renderHistory() {
  $("#history-empty").hidden = state.history.length > 0;
  $("#history-table-wrap").hidden = state.history.length === 0;
  const tbody = $("#history-body");
  tbody.innerHTML = "";
  state.history.forEach((h, idx) => {
    const p = h.result.primary;
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${h.ts}</td>
      <td>${h.result.sample_id}</td>
      <td>${p.short_name}</td>
      <td>${p.seed}</td>
      <td><span class="chip ${p.prediction === 1 ? "is-malign" : "is-benign"}">${p.prediction === 1 ? "Malign" : "Benign"}</span></td>
      <td>${fmtPct(p.prob_malignant, 1)}</td>
      <td>${fmtTr(p.inference_ms, 1)} ms</td>
      <td><button type="button" class="btn secondary compact" data-reopen="${idx}">Aç</button></td>
    `;
    tr.querySelector("button").addEventListener("click", () => {
      state.requestSeq += 1;
      $("#loading-bar").hidden = true;
      state.lastResult = h.result;
      if (h.result.sample_id && h.result.sample_id !== "UPLOAD") {
        state.sourceMode = "dataset";
        state.selectedSample = {
          id: h.result.sample_id,
          label: h.result.true_label,
          label_tr: h.result.true_label_tr,
          full_url: `/api/image/${h.result.sample_id}?size=full`,
          thumb_url: `/api/image/${h.result.sample_id}?size=thumb`,
        };
      } else if (h.result.letterbox_b64) {
        state.sourceMode = "upload";
        state.uploadB64 = h.result.letterbox_b64;
      }
      updateSelectedTag();
      updateRunButtons();
      renderResult(h.result);
      switchView("analyze");
    });
    tbody.appendChild(tr);
  });
}

// ── Benchmarks view ───────────────────────────────────────────────────────────
async function loadBenchmarks() {
  const res = await fetch("/api/benchmarks");
  const d = await res.json();
  state.benchmarksLoaded = true;

  const b3Img = d.comparison_table.find((r) => r.scenario === "b3").test_metrics;
  const b3Pat = d.patient_level_aggregation.b3.metrics;
  const kpis = [
    ["TEST GÖRÜNTÜ / HASTA", `${d.test_distribution.images.toLocaleString("tr-TR")} / ${d.test_distribution.patients}`, "Kilitli resmî ThyroidXL test"],
    ["B3 TEST MACRO-F1", `${fmtTr(b3Img.macro_f1.mean, 4)} ± ${fmtTr(b3Img.macro_f1.sample_std, 4)}`, "Görüntü düzeyi (3 tohum)"],
    ["B3 HASTA MACRO-F1", `${fmtTr(b3Pat.macro_f1.mean, 4)} ± ${fmtTr(b3Pat.macro_f1.sample_std, 4)}`, "Ort. olasılık ≥ 0,5"],
    ["B3 HASTA ROC-AUC", `${fmtTr(b3Pat.roc_auc.mean, 4)} ± ${fmtTr(b3Pat.roc_auc.sample_std, 4)}`, "739 test hastası"],
  ];
  $("#bench-kpis").innerHTML = kpis.map(([lbl, val, sub]) => `
    <div class="bench-kpi-card"><span>${lbl}</span><strong>${val}</strong><small>${sub}</small></div>
  `).join("");

  const fmtS = (m) => m.sample_std !== null ? `${fmtTr(m.mean, 4)} ± ${fmtTr(m.sample_std, 4)}` : fmtTr(m.mean, 4);
  const fmtP = (m) => m.sample_std !== null
    ? `${fmtPct(m.mean, 2)} ± ${(m.sample_std * 100).toFixed(2).replace(".", ",")}`
    : fmtPct(m.mean, 2);

  $("#bench-table-body").innerHTML = d.comparison_table.map((r) => `
    <tr class="${r.scenario === "b3" ? "is-hl" : ""}">
      <td>${r.label}</td>
      <td>${r.trainable_parameters.toLocaleString("tr-TR")}</td>
      <td>${fmtS(r.val_macro_f1)}</td>
      <td>${fmtS(r.test_metrics.macro_f1)}</td>
      <td>${fmtP(r.test_metrics.accuracy)}</td>
      <td>${fmtP(r.test_metrics.recall_malignant)}</td>
      <td>${fmtP(r.test_metrics.specificity)}</td>
      <td>${fmtS(r.test_metrics.roc_auc)}</td>
    </tr>
  `).join("");

  const ea = d.error_analysis_a_vs_b3;
  const cmA = ea.confusion_matrices.a_mean;
  const cmB = ea.confusion_matrices.b3_mean;
  const ps = ea.paired_summary;
  $("#bench-error-grid").innerHTML = `
    <div class="err-card">
      <strong>Yanlış Negatif (Kaçırılan Malign)</strong>
      <p>Model A ort. <b>${fmtTr(cmA[1][0], 1)}</b> malign görüntüyü kaçırırken Model B3 bunu <b>${fmtTr(cmB[1][0], 1)}</b>'e düşürdü (%50+ azalma).</p>
    </div>
    <div class="err-card">
      <strong>Eşleştirilmiş Hata Örtüşmesi</strong>
      <p>İkisi de doğru: <b>${fmtTr(ps.both_correct.mean, 1)}</b> · Yalnız A yanlış: <b>${fmtTr(ps.only_a_wrong.mean, 1)}</b> · İkisi de yanlış: <b>${fmtTr(ps.both_wrong.mean, 1)}</b>.</p>
    </div>
    <div class="err-card">
      <strong>Çoklu Görüntü Tutarsızlığı</strong>
      <p>707 çoklu görüntülü test hastasında çelişkili tahmin: Model A <b>%${fmtTr(ea.multi_image_inconsistency_summary.a.inconsistent_pct.mean, 1)}</b> · B3 <b>%${fmtTr(ea.multi_image_inconsistency_summary.b3.inconsistent_pct.mean, 1)}</b>.</p>
    </div>
  `;
}

// ── File upload handling ──────────────────────────────────────────────────────
function handleFile(file) {
  if (!file) return;
  if (file.size > 8 * 1024 * 1024) { showError("Dosya 8 MB sınırını aşıyor."); return; }
  const useq = ++state.uploadSeq;
  const reader = new FileReader();
  reader.onload = () => {
    if (useq !== state.uploadSeq) return;
    state.uploadB64 = reader.result;
    state.uploadName = file.name;
    state.sourceMode = "upload";
    $("#upload-preview-row").hidden = false;
    $("#upload-thumb").src = reader.result;
    $("#upload-name").textContent = file.name;
    $("#upload-meta").textContent = `${(file.size / 1024).toFixed(1)} KB`;
    showPreClassificationPreview(reader.result);
    updateSelectedTag();
    updateRunButtons();
  };
  reader.readAsDataURL(file);
}

// ── Events ────────────────────────────────────────────────────────────────────
function bindControls() {
  bindNav();

  $$(".tab-btn").forEach((b) => {
    b.addEventListener("click", () => {
      const target = b.dataset.srcTab;
      state.sourceMode = target;
      $$(".tab-btn").forEach((x) => {
        x.classList.toggle("is-active", x === b);
        x.setAttribute("aria-selected", String(x === b));
      });
      $("#source-dataset").hidden = target !== "dataset";
      $("#source-upload").hidden = target !== "upload";
      if (target === "upload" && state.uploadB64) {
        showPreClassificationPreview(state.uploadB64);
      } else if (target === "dataset" && state.selectedSample) {
        showPreClassificationPreview(state.selectedSample.full_url);
      } else {
        resetResultState();
        $("#viewer-stage").hidden = true;
        $("#viewer-empty").hidden = false;
      }
      updateSelectedTag();
      updateRunButtons();
    });
  });

  $("#split-select").addEventListener("change", (e) => {
    state.split = e.target.value;
    state.page = 1;
    loadSamples();
  });

  $$(".pill-btn").forEach((b) => {
    b.addEventListener("click", () => {
      state.labelFilter = b.dataset.label;
      state.page = 1;
      $$(".pill-btn").forEach((x) => x.classList.toggle("is-active", x === b));
      loadSamples();
    });
  });

  $("#page-prev").addEventListener("click", () => { if (state.page > 1) { state.page--; loadSamples(); } });
  $("#page-next").addEventListener("click", () => { if (state.page < state.totalPages) { state.page++; loadSamples(); } });

  $("#btn-random").addEventListener("click", async () => {
    const res = await fetch(`/api/samples/random?split=${state.split}&label=${state.labelFilter}`);
    if (!res.ok) return;
    const item = await res.json();
    selectSample(item);
  });

  $("#toggle-truth").addEventListener("change", (e) => {
    state.showTruth = e.target.checked;
    updateSelectedTag();
    loadSamples();
    if (state.lastResult) renderResult(state.lastResult);
  });

  $$(".seed-btn").forEach((b) => {
    b.addEventListener("click", () => {
      if (b.disabled) return;
      state.selectedSeed = Number(b.dataset.seed);
      $$(".seed-btn").forEach((x) => x.classList.toggle("is-active", x === b));
      renderModels();
    });
  });

  $("#btn-classify").addEventListener("click", () => runPrediction("single"));
  $("#btn-compare-all").addEventListener("click", () => runPrediction("compare_all"));

  $$(".mode-btn").forEach((b) => {
    b.addEventListener("click", () => {
      state.viewerMode = b.dataset.mode;
      applyViewerMode();
    });
  });

  $("#opacity-range").addEventListener("input", (e) => {
    state.opacity = Number(e.target.value);
    applyOpacity();
  });
  $("#compare-range").addEventListener("input", (e) => {
    state.comparePct = Number(e.target.value);
    applyCompareSlider();
  });

  const dz = $("#dropzone");
  $("#file-input").addEventListener("change", (e) => handleFile(e.target.files[0]));
  dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("is-drag"); });
  dz.addEventListener("dragleave", () => dz.classList.remove("is-drag"));
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    dz.classList.remove("is-drag");
    handleFile(e.dataTransfer.files[0]);
  });

  $("#btn-clear-history").addEventListener("click", () => {
    state.history = [];
    $("#history-count-pill").hidden = true;
    renderHistory();
  });
}

document.addEventListener("DOMContentLoaded", () => {
  bindControls();
  initApp();
});
