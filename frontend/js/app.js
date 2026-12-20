/**
 * VERIFACT AI — Frontend Application Controller
 * Handles SPA routing, multimodal input UX, report rendering, SQLite history, and theme switching.
 */
(function () {
  "use strict";

  const MAX_IMAGE_BYTES = 5 * 1024 * 1024;
  const MAX_VIDEO_BYTES = 25 * 1024 * 1024;
  const ALLOWED_IMAGE_EXTS = /\.(jpe?g|png|webp)$/i;
  const ALLOWED_VIDEO_EXTS = /\.(mp4|webm|mov|avi|mkv)$/i;
  const BANGLA_CHAR_RE = /[\u0980-\u09FF]/g;

  const state = {
    activeView: "home",
    activeTab: "text",
    selectedFile: null,
    selectedFileObjectUrl: null,
    selectedVideoFile: null,
    currentReport: null,
    history: {
      type: "all",
      status: "",
      q: "",
      page: 1,
      pageSize: 8,
      totalPages: 1,
      clearArmed: false,
      clearTimer: null,
    },
    aboutLoaded: false,
    isBusy: false,
  };

  // Cached DOM references (resolved on DOMContentLoaded)
  const dom = {};

  function $(id) {
    return document.getElementById(id);
  }

  function escapeHtml(value) {
    if (value === null || value === undefined) return "";
    return String(value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function sanitizeHttpUrl(raw) {
    if (!raw || typeof raw !== "string") return "";
    try {
      const parsed = new URL(raw.trim());
      if (parsed.protocol === "http:" || parsed.protocol === "https:") {
        return parsed.href;
      }
      return "";
    } catch {
      return "";
    }
  }

  function formatTimestamp(isoString) {
    if (!isoString) return "";
    try {
      const dt = new Date(isoString);
      if (Number.isNaN(dt.getTime())) return String(isoString);
      return dt.toLocaleString(undefined, {
        year: "numeric",
        month: "short",
        day: "numeric",
        hour: "2-digit",
        minute: "2-digit",
      });
    } catch {
      return String(isoString);
    }
  }

  function formatRelativeDate(isoString) {
    if (!isoString) return "";
    try {
      const dt = new Date(isoString);
      if (Number.isNaN(dt.getTime())) return "";
      const diffSec = Math.floor((Date.now() - dt.getTime()) / 1000);
      if (diffSec < 60) return "Just now";
      if (diffSec < 3600) return `${Math.floor(diffSec / 60)}m ago`;
      if (diffSec < 86400) return `${Math.floor(diffSec / 3600)}h ago`;
      if (diffSec < 604800) return `${Math.floor(diffSec / 86400)}d ago`;
      return dt.toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" });
    } catch {
      return "";
    }
  }

  function detectClientLanguage(text) {
    if (!text || !text.trim()) {
      return { code: "auto", label: "Auto (EN / BN)" };
    }
    const bnMatches = text.match(BANGLA_CHAR_RE);
    const bnCount = bnMatches ? bnMatches.length : 0;
    const latinMatches = text.match(/[A-Za-z]/g);
    const latinCount = latinMatches ? latinMatches.length : 0;
    if (bnCount > 0 && bnCount >= Math.max(2, latinCount * 0.25)) {
      return { code: "bn", label: "Bangla (Detected)" };
    }
    if (latinCount > 0) {
      return { code: "en", label: "English (Detected)" };
    }
    return { code: "auto", label: "Auto (EN / BN)" };
  }

  function updateDetectedLanguageBadge() {
    if (!dom.detectedLangText) return;
    if (state.activeTab === "image") {
      dom.detectedLangText.textContent = "Modality: JPEG / PNG / WEBP";
      return;
    }
    if (state.activeTab === "video") {
      dom.detectedLangText.textContent = "Modality: MP4 / WebM / MOV";
      return;
    }
    if (state.activeTab === "url") {
      dom.detectedLangText.textContent = "Language: Auto on Extract";
      return;
    }
    const detected = detectClientLanguage(dom.textClaimInput ? dom.textClaimInput.value : "");
    dom.detectedLangText.textContent = `Language: ${detected.label}`;
  }

  // =========================================================
  // THEME SWITCHING (VIEW TRANSITIONS API + ZERO FLICKER)
  // =========================================================
  let intendedTheme =
    document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";

  function applyTheme(nextTheme) {
    intendedTheme = nextTheme;
    const html = document.documentElement;
    const commitTheme = () => {
      html.classList.add("theme-instant-swap");
      html.setAttribute("data-theme", nextTheme);
      localStorage.setItem("vf_theme", nextTheme);
      if (typeof window.refreshBackgroundTheme === "function") {
        window.refreshBackgroundTheme();
      }
      window.requestAnimationFrame(() => {
        window.requestAnimationFrame(() => {
          html.classList.remove("theme-instant-swap");
        });
      });
    };

    if (typeof document.startViewTransition === "function") {
      try {
        document.startViewTransition(commitTheme);
        return;
      } catch {
        // Fallback below
      }
    }
    commitTheme();
  }

  function toggleTheme() {
    applyTheme(intendedTheme === "dark" ? "light" : "dark");
  }

  // =========================================================
  // SPA ROUTING & VIEW MANAGEMENT
  // =========================================================
  function switchView(viewName, { pushHash = true, resultId = null } = {}) {
    state.activeView = viewName;

    const views = {
      home: dom.viewHome,
      result: dom.viewResult,
      history: dom.viewHistory,
      about: dom.viewAbout,
    };

    Object.entries(views).forEach(([key, el]) => {
      if (!el) return;
      el.classList.toggle("hidden", key !== viewName);
    });

    // Update top nav active indicator ("result" maps cleanly under no active tab or Home)
    document.querySelectorAll(".vf-nav-link").forEach((btn) => {
      const target = btn.getAttribute("data-nav");
      btn.classList.toggle("active", target === viewName);
    });

    if (pushHash) {
      let nextHash = `#${viewName}`;
      if (viewName === "result" && resultId) {
        nextHash = `#result/${encodeURIComponent(resultId)}`;
      }
      if (window.location.hash !== nextHash) {
        window.history.pushState(null, "", nextHash);
      }
    }

    if (viewName === "history") {
      loadHistory();
    } else if (viewName === "about") {
      loadAboutInfo();
    }

    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function handleHashNavigation() {
    const hash = window.location.hash || "#home";
    if (hash.startsWith("#history")) {
      switchView("history", { pushHash: false });
    } else if (hash.startsWith("#about")) {
      switchView("about", { pushHash: false });
    } else if (hash.startsWith("#result/")) {
      const id = decodeURIComponent(hash.slice("#result/".length));
      if (id && /^[a-f0-9_-]{6,64}$/i.test(id)) {
        openSavedReport(id, { pushHash: false });
      } else {
        switchView("home", { pushHash: false });
      }
    } else {
      switchView("home", { pushHash: false });
    }
  }

  // =========================================================
  // HOME MODALITY TABS & LOADING / ERROR HELPERS
  // =========================================================
  function switchTab(tabName) {
    state.activeTab = tabName;
    hideHomeError();

    const tabs = {
      text: dom.tabBtnText,
      url: dom.tabBtnUrl,
      image: dom.tabBtnImage,
      video: dom.tabBtnVideo,
    };
    const panels = {
      text: dom.panelText,
      url: dom.panelUrl,
      image: dom.panelImage,
      video: dom.panelVideo,
    };

    Object.entries(tabs).forEach(([key, btn]) => {
      if (!btn) return;
      const isActive = key === tabName;
      btn.classList.toggle("active", isActive);
      btn.setAttribute("aria-selected", isActive ? "true" : "false");
    });

    Object.entries(panels).forEach(([key, panel]) => {
      if (!panel) return;
      panel.classList.toggle("hidden", key !== tabName);
    });

    updateDetectedLanguageBadge();
  }

  function setBusy(busy, titleText = "Running verification analysis...", subText = "Querying model inference and evidence sources.") {
    state.isBusy = busy;

    [dom.analyzeTextBtn, dom.analyzeUrlBtn, dom.previewUrlBtn, dom.analyzeImageBtn, dom.analyzeVideoBtn].forEach((btn) => {
      if (btn) btn.disabled = busy;
    });

    if (dom.homeLoadingBox) {
      dom.homeLoadingBox.classList.toggle("hidden", !busy);
    }
    if (dom.homeLoadingTitle && titleText) {
      dom.homeLoadingTitle.textContent = titleText;
    }
    if (dom.homeLoadingSub && subText) {
      dom.homeLoadingSub.textContent = subText;
    }
  }

  function showHomeError(message) {
    if (!dom.homeErrorBox || !dom.homeErrorMsg) return;
    dom.homeErrorMsg.textContent = message || "An unexpected error occurred while running verification.";
    dom.homeErrorBox.classList.remove("hidden");
  }

  function hideHomeError() {
    if (!dom.homeErrorBox) return;
    dom.homeErrorBox.classList.add("hidden");
  }

  // =========================================================
  // HEALTH & ABOUT HYDRATION (with Render Cold-Start Banner)
  // =========================================================
  let wakeupBannerDismissed = false;
  let wakeupHideTimer = null;

  function showWakeupBanner(mode, elapsedSec = 0) {
    if (!dom.serverWakeupBanner || (wakeupBannerDismissed && mode === "waking")) return;

    if (wakeupHideTimer) {
      window.clearTimeout(wakeupHideTimer);
      wakeupHideTimer = null;
    }

    dom.serverWakeupBanner.classList.remove("hidden");

    if (dom.serverWakeupElapsed) {
      dom.serverWakeupElapsed.textContent = `${Math.max(0, Math.floor(elapsedSec))}s`;
    }

    if (mode === "waking") {
      if (dom.serverWakeupIconWrap) {
        dom.serverWakeupIconWrap.className =
          "mt-0.5 shrink-0 w-8 h-8 rounded-lg bg-amber-500/15 text-amber-600 dark:text-amber-400 flex items-center justify-center";
      }
      if (dom.serverWakeupSpinner) dom.serverWakeupSpinner.classList.add("animate-spin");
      if (dom.serverWakeupTitle) dom.serverWakeupTitle.textContent = "Waking up API server...";
      if (dom.serverWakeupSubtitle) {
        dom.serverWakeupSubtitle.textContent =
          "Render backend is starting from sleep. Please wait 15–50s before running a check.";
      }
      if (dom.serverWakeupActions) dom.serverWakeupActions.classList.add("hidden");
    } else if (mode === "ready") {
      if (dom.serverWakeupIconWrap) {
        dom.serverWakeupIconWrap.className =
          "mt-0.5 shrink-0 w-8 h-8 rounded-lg bg-emerald-500/15 text-emerald-600 dark:text-emerald-400 flex items-center justify-center";
      }
      if (dom.serverWakeupSpinner) dom.serverWakeupSpinner.classList.remove("animate-spin");
      if (dom.serverWakeupTitle) dom.serverWakeupTitle.textContent = "API Server Ready";
      if (dom.serverWakeupSubtitle) {
        dom.serverWakeupSubtitle.textContent = "All verification engines are online. You can run checks now.";
      }
      if (dom.serverWakeupActions) dom.serverWakeupActions.classList.add("hidden");
      wakeupHideTimer = window.setTimeout(() => {
        if (dom.serverWakeupBanner) dom.serverWakeupBanner.classList.add("hidden");
      }, 2800);
    } else if (mode === "offline") {
      if (dom.serverWakeupIconWrap) {
        dom.serverWakeupIconWrap.className =
          "mt-0.5 shrink-0 w-8 h-8 rounded-lg bg-red-500/15 text-red-600 dark:text-red-400 flex items-center justify-center";
      }
      if (dom.serverWakeupSpinner) dom.serverWakeupSpinner.classList.remove("animate-spin");
      if (dom.serverWakeupTitle) dom.serverWakeupTitle.textContent = "API Server Offline";
      if (dom.serverWakeupSubtitle) {
        dom.serverWakeupSubtitle.textContent =
          "Could not reach the backend after waiting. Click retry to wake it up.";
      }
      if (dom.serverWakeupActions) dom.serverWakeupActions.classList.remove("hidden");
    }
  }

  async function refreshHealthStatus() {
    if (!dom.navHealthDot || !dom.navHealthLabel) return;
    wakeupBannerDismissed = false;

    const startedAt = Date.now();
    let bannerShown = false;

    dom.navHealthDot.className = "w-2 h-2 rounded-full bg-amber-500 animate-pulse";
    dom.navHealthLabel.textContent = "Waking up...";

    const showTimer = window.setTimeout(() => {
      bannerShown = true;
      showWakeupBanner("waking", (Date.now() - startedAt) / 1000);
    }, 1200);

    const elapsedInterval = window.setInterval(() => {
      if (bannerShown && dom.serverWakeupElapsed) {
        dom.serverWakeupElapsed.textContent = `${Math.floor((Date.now() - startedAt) / 1000)}s`;
      }
    }, 1000);

    const maxWaitMs = 90000;
    let lastData = null;

    try {
      while (Date.now() - startedAt < maxWaitMs) {
        try {
          lastData = await window.VerifactApi.getHealth(20000);
          break;
        } catch {
          if (Date.now() - startedAt >= maxWaitMs) break;
          if (!bannerShown && Date.now() - startedAt >= 1200) {
            bannerShown = true;
            showWakeupBanner("waking", (Date.now() - startedAt) / 1000);
          }
          await new Promise((r) => window.setTimeout(r, 2500));
        }
      }
    } finally {
      window.clearTimeout(showTimer);
      window.clearInterval(elapsedInterval);
    }

    if (lastData) {
      const m = (lastData && lastData.models_status) || {};
      const allTextReady = Boolean(m.english_model_loaded && m.bangla_model_loaded);
      const partialReady = Boolean(m.image_model_loaded || m.english_model_loaded || m.bangla_model_loaded);

      if (allTextReady) {
        dom.navHealthDot.className = "w-2 h-2 rounded-full bg-emerald-500";
        dom.navHealthLabel.textContent = "All Engines Ready";
      } else if (partialReady) {
        dom.navHealthDot.className = "w-2 h-2 rounded-full bg-amber-500";
        dom.navHealthLabel.textContent = "ELA + Retrieval Ready";
      } else {
        dom.navHealthDot.className = "w-2 h-2 rounded-full bg-amber-500";
        dom.navHealthLabel.textContent = "Retrieval Mode";
      }

      if (bannerShown && !wakeupBannerDismissed) {
        showWakeupBanner("ready", (Date.now() - startedAt) / 1000);
      }
    } else {
      dom.navHealthDot.className = "w-2 h-2 rounded-full bg-red-500";
      dom.navHealthLabel.textContent = "API Offline";
      wakeupBannerDismissed = false;
      showWakeupBanner("offline", (Date.now() - startedAt) / 1000);
    }
  }

  async function loadAboutInfo() {
    if (!dom.aboutComponentsGrid) return;
    dom.aboutComponentsGrid.innerHTML =
      '<div class="vf-card-subtle p-4 text-[var(--text-muted)]">Loading runtime status...</div>';

    try {
      const info = await window.VerifactApi.getAboutInfo();
      state.aboutLoaded = true;

      if (dom.aboutVersionBadge) {
        dom.aboutVersionBadge.textContent = `${info.project_name || "Verifact AI"} v${info.version || "2.1.0"}`;
      }

      const models = info.models || {};
      const retrieval = info.retrieval || {};
      const storage = info.storage || {};

      const cards = [
        {
          title: "English Classifier",
          status: models.english_classifier && models.english_classifier.loaded ? "Loaded" : "Not Trained on Disk",
          ok: Boolean(models.english_classifier && models.english_classifier.loaded),
          detail: (models.english_classifier && models.english_classifier.architecture) || "TF-IDF + LogisticRegression",
          meta: (models.english_classifier && models.english_classifier.dataset_target) || "ISOT Dataset",
        },
        {
          title: "Bangla Classifier",
          status: models.bangla_classifier && models.bangla_classifier.loaded ? "Loaded" : "Not Trained on Disk",
          ok: Boolean(models.bangla_classifier && models.bangla_classifier.loaded),
          detail: (models.bangla_classifier && models.bangla_classifier.architecture) || "Word+Char TF-IDF + LR",
          meta: (models.bangla_classifier && models.bangla_classifier.dataset_target) || "BanFakeNews Dataset",
        },
        {
          title: "Image Forensics (ELA)",
          status: models.image_forensics && models.image_forensics.loaded ? "ML Model Loaded" : "Heuristic Mode",
          ok: Boolean(models.image_forensics && models.image_forensics.loaded),
          detail: (models.image_forensics && models.image_forensics.architecture) || "JPEG ELA + Classifier",
          meta: `Mode: ${(models.image_forensics && models.image_forensics.active_mode) || "heuristic"}`,
        },
        {
          title: "AI Image API",
          status: models.ai_image_detector && models.ai_image_detector.hf_vit_enabled ? "Active" : "Metadata Only",
          ok: Boolean(models.ai_image_detector && models.ai_image_detector.hf_vit_enabled),
          detail: "Deep-learning AI vs Real image classification",
          meta: "EXIF / C2PA + Vision Classifier",
        },
        {
          title: "AI Reasoning API",
          status: retrieval.gemini_evidence_synthesis ? "Active" : "Not Configured",
          ok: Boolean(retrieval.gemini_evidence_synthesis),
          detail: "Evidence-grounded claim reasoning & summary",
          meta: retrieval.gemini_evidence_synthesis ? "Ready for text, URL & media" : "API key not set",
        },
        {
          title: "Fact Check API",
          status: retrieval.google_fact_check_api ? "Active" : "Not Configured",
          ok: Boolean(retrieval.google_fact_check_api),
          detail: "Verified ClaimReview fact-check lookup",
          meta: retrieval.google_fact_check_api ? "Ready for text, URL & media" : "API key not set",
        },
        {
          title: "Reverse Search API",
          status: retrieval.reverse_image_live_search ? "Active" : "Local Only",
          ok: Boolean(retrieval.reverse_image_live_search),
          detail: retrieval.reverse_image_live_search ? "Web visual match + Local dHash" : "Offline perceptual hash archive only",
          meta: "Detects old/recycled photos",
        },
        {
          title: "Local Corpus Index",
          status:
            (retrieval.english_indexed_articles || 0) + (retrieval.bangla_indexed_articles || 0) > 0
              ? "Indexed"
              : "Live Web Mode",
          ok: true,
          detail: `EN: ${retrieval.english_indexed_articles || 0} | BN: ${retrieval.bangla_indexed_articles || 0}`,
          meta: "Live Retrieval: Google News RSS + DuckDuckGo",
        },
        {
          title: "Article Extraction",
          status: "Active (SSRF-Guarded)",
          ok: true,
          detail: retrieval.web_fallback || "Trafilatura + Private IP Guard",
          meta: "HTTP / HTTPS public URLs",
        },
        {
          title: "Persistent Storage",
          status: "Active",
          ok: true,
          detail: storage.engine || "SQLite + Local Uploads",
          meta: `${storage.total_saved_verifications ?? 0} saved verification report(s)`,
        },
      ];

      dom.aboutComponentsGrid.innerHTML = cards
        .map((card) => {
          const pillCls = card.ok ? "status-supported" : "status-inconclusive";
          return `
            <div class="vf-card-subtle p-4 space-y-2">
              <div class="flex items-center justify-between gap-2">
                <span class="font-semibold text-[var(--text-main)]">${escapeHtml(card.title)}</span>
                <span class="${pillCls} px-2 py-0.5 rounded-full text-[11px] font-semibold shrink-0">${escapeHtml(card.status)}</span>
              </div>
              <p class="text-[var(--text-secondary)] leading-snug">${escapeHtml(card.detail)}</p>
              <p class="text-[11px] text-[var(--text-muted)]">${escapeHtml(card.meta)}</p>
            </div>
          `;
        })
        .join("");

      if (dom.aboutTechStack && Array.isArray(info.technologies)) {
        dom.aboutTechStack.innerHTML = info.technologies
          .map(
            (tech) =>
              `<span class="px-2 py-0.5 rounded bg-[var(--bg-subtle)] border border-[var(--card-border)] text-[var(--text-secondary)]">${escapeHtml(tech)}</span>`
          )
          .join("");
      }
    } catch (err) {
      dom.aboutComponentsGrid.innerHTML = `<div class="vf-card-subtle p-4 text-xs text-red-600 dark:text-red-400">Could not load system status: ${escapeHtml(err.message)}</div>`;
    }
  }

  // =========================================================
  // MODALITY 1: TEXT / HEADLINE VERIFICATION
  // =========================================================
  async function handleAnalyzeText() {
    if (state.isBusy) return;
    hideHomeError();

    const text = (dom.textClaimInput && dom.textClaimInput.value ? dom.textClaimInput.value : "").trim();
    if (text.length < 3) {
      showHomeError("Please enter a news headline or claim of at least 3 characters before analyzing.");
      return;
    }

    setBusy(true, "Analyzing claim...", "Running bilingual detection, classification, and evidence retrieval.");
    try {
      const report = await window.VerifactApi.verifyText(text, "auto");
      saveReportToLocalHistory(report);
      renderReport(report);
      switchView("result", { resultId: report.verification_id });
    } catch (err) {
      showHomeError(err.message || "Failed to analyze claim.");
    } finally {
      setBusy(false);
    }
  }

  // =========================================================
  // MODALITY 2: ARTICLE URL VERIFICATION & PREVIEW
  // =========================================================
  function validateUrlInput(rawUrl) {
    const trimmed = (rawUrl || "").trim();
    if (!trimmed) {
      return { valid: false, message: "Please enter an article URL starting with https:// or http://." };
    }
    const safeUrl = sanitizeHttpUrl(trimmed);
    if (!safeUrl) {
      return { valid: false, message: "Invalid URL format. Use a full URL such as https://example.com/article." };
    }
    try {
      const parsed = new URL(safeUrl);
      const host = parsed.hostname.toLowerCase();
      if (
        host === "localhost" ||
        host === "127.0.0.1" ||
        host === "0.0.0.0" ||
        host === "::1" ||
        host.endsWith(".local") ||
        /^10\./.test(host) ||
        /^192\.168\./.test(host) ||
        /^172\.(1[6-9]|2\d|3[01])\./.test(host)
      ) {
        return { valid: false, message: "Localhost and private network URLs are blocked by SSRF security controls." };
      }
      return { valid: true, url: safeUrl };
    } catch {
      return { valid: false, message: "Could not parse the entered URL." };
    }
  }

  function updateUrlFeedback() {
    if (!dom.urlInput || !dom.urlValidationMsg) return;
    const raw = dom.urlInput.value.trim();
    if (!raw) {
      dom.urlValidationMsg.textContent =
        "Public article URLs only. Private, loopback, and local network addresses are blocked for security.";
      dom.urlValidationMsg.className = "text-xs text-[var(--text-muted)]";
      return;
    }
    const check = validateUrlInput(raw);
    if (!check.valid) {
      dom.urlValidationMsg.textContent = check.message;
      dom.urlValidationMsg.className = "text-xs text-red-600 dark:text-red-400";
    } else {
      dom.urlValidationMsg.textContent = "Valid public URL format ready for extraction.";
      dom.urlValidationMsg.className = "text-xs text-emerald-700 dark:text-emerald-400";
    }
  }

  async function handlePreviewUrl() {
    if (state.isBusy) return;
    hideHomeError();

    const check = validateUrlInput(dom.urlInput ? dom.urlInput.value : "");
    if (!check.valid) {
      updateUrlFeedback();
      showHomeError(check.message);
      return;
    }

    setBusy(true, "Extracting article preview...", "Validating URL safety and parsing article metadata.");
    try {
      const preview = await window.VerifactApi.previewUrl(check.url, "auto");
      if (dom.urlPreviewCard) {
        dom.urlPreviewCard.classList.remove("hidden");
        dom.urlPreviewTitle.textContent = preview.title || "Untitled Article";
        const metaParts = [preview.domain, preview.publication_date, `${preview.word_count || 0} words`, preview.detected_language].filter(Boolean);
        dom.urlPreviewMeta.textContent = metaParts.join(" • ");
        dom.urlPreviewSummary.textContent = preview.summary || "No preview text extracted.";
      }
    } catch (err) {
      showHomeError(err.message || "Could not extract article preview from this URL.");
    } finally {
      setBusy(false);
    }
  }

  async function handleAnalyzeUrl() {
    if (state.isBusy) return;
    hideHomeError();

    const check = validateUrlInput(dom.urlInput ? dom.urlInput.value : "");
    if (!check.valid) {
      updateUrlFeedback();
      showHomeError(check.message);
      return;
    }

    setBusy(true, "Extracting and verifying article...", "Fetching article text and running cross-source evidence analysis.");
    try {
      const report = await window.VerifactApi.verifyUrl(check.url, "auto");
      saveReportToLocalHistory(report);
      renderReport(report);
      switchView("result", { resultId: report.verification_id });
    } catch (err) {
      showHomeError(err.message || "Failed to analyze article URL.");
    } finally {
      setBusy(false);
    }
  }

  // =========================================================
  // MODALITY 3: IMAGE FORENSICS (ELA)
  // =========================================================
  function clearSelectedImage() {
    if (state.selectedFileObjectUrl) {
      URL.revokeObjectURL(state.selectedFileObjectUrl);
    }
    state.selectedFile = null;
    state.selectedFileObjectUrl = null;
    if (dom.imageFileInput) dom.imageFileInput.value = "";
    if (dom.imageClaimInput) dom.imageClaimInput.value = "";
    if (dom.imagePreviewThumb) dom.imagePreviewThumb.src = "";
    if (dom.imagePreviewCard) dom.imagePreviewCard.classList.add("hidden");
    if (dom.imageDropzone) dom.imageDropzone.classList.remove("hidden");
  }

  function selectImageFile(file) {
    hideHomeError();
    if (!file) return;

    const mimeType = String(file.type || "").toLowerCase();
    const isValidType =
      ALLOWED_IMAGE_EXTS.test(file.name || "") ||
      ["image/jpeg", "image/jpg", "image/png", "image/webp"].includes(mimeType);
    if (!isValidType) {
      showHomeError("Unsupported image format. Please select a JPG, JPEG, PNG, or WEBP file.");
      return;
    }

    if (file.size > MAX_IMAGE_BYTES) {
      showHomeError("Image exceeds the 5 MB upload limit. Please select a smaller file.");
      return;
    }

    if (state.selectedFileObjectUrl) {
      URL.revokeObjectURL(state.selectedFileObjectUrl);
    }

    state.selectedFile = file;
    const objUrl = URL.createObjectURL(file);
    state.selectedFileObjectUrl = objUrl;

    if (dom.imagePreviewThumb) dom.imagePreviewThumb.src = objUrl;
    if (dom.imagePreviewName) dom.imagePreviewName.textContent = file.name || "pasted_image.png";

    const sizeKb = (file.size / 1024).toFixed(1);
    if (dom.imagePreviewMeta) dom.imagePreviewMeta.textContent = `${sizeKb} KB • Inspecting dimensions...`;

    const probe = new Image();
    probe.onload = () => {
      if (dom.imagePreviewMeta) {
        dom.imagePreviewMeta.textContent = `${probe.naturalWidth} x ${probe.naturalHeight} px • ${sizeKb} KB`;
      }
    };
    probe.src = objUrl;

    if (dom.imageDropzone) dom.imageDropzone.classList.add("hidden");
    if (dom.imagePreviewCard) dom.imagePreviewCard.classList.remove("hidden");
  }

  async function handleAnalyzeImage() {
    if (state.isBusy) return;
    hideHomeError();

    if (!state.selectedFile) {
      showHomeError("Please upload or drop an image first.");
      return;
    }

    const quality = dom.elaQualitySlider ? Number(dom.elaQualitySlider.value) || 90 : 90;
    const claimText = dom.imageClaimInput ? dom.imageClaimInput.value.trim() : "";
    setBusy(true, "Running Image Forensics & Origin Checks...", "Inspecting ELA residuals, AI signatures, perceptual hash memory, and reverse image matches.");
    try {
      const report = await window.VerifactApi.verifyImage(state.selectedFile, quality, claimText);
      saveReportToLocalHistory(report);
      renderReport(report);
      switchView("result", { resultId: report.verification_id });
    } catch (err) {
      showHomeError(err.message || "Failed to analyze uploaded image.");
    } finally {
      setBusy(false);
    }
  }

  // =========================================================
  // MODALITY 4: VIDEO KEY-FRAME FORENSICS
  // =========================================================
  function clearSelectedVideo() {
    state.selectedVideoFile = null;
    if (dom.videoFileInput) dom.videoFileInput.value = "";
    if (dom.videoClaimInput) dom.videoClaimInput.value = "";
    if (dom.videoPreviewCard) dom.videoPreviewCard.classList.add("hidden");
    if (dom.videoDropzone) dom.videoDropzone.classList.remove("hidden");
  }

  function selectVideoFile(file) {
    hideHomeError();
    if (!file) return;
    const isValidType =
      ALLOWED_VIDEO_EXTS.test(file.name || "") ||
      (file.type && file.type.startsWith("video/"));
    if (!isValidType) {
      showHomeError("Unsupported video format. Please select an MP4, WebM, MOV, AVI, or MKV file.");
      return;
    }
    if (file.size > MAX_VIDEO_BYTES) {
      showHomeError("Video exceeds the 25 MB upload limit. Please select a shorter clip.");
      return;
    }
    state.selectedVideoFile = file;
    if (dom.videoPreviewName) dom.videoPreviewName.textContent = file.name || "uploaded_video.mp4";
    if (dom.videoPreviewMeta) {
      dom.videoPreviewMeta.textContent = `${(file.size / (1024 * 1024)).toFixed(2)} MB • Ready for key-frame extraction`;
    }
    if (dom.videoDropzone) dom.videoDropzone.classList.add("hidden");
    if (dom.videoPreviewCard) dom.videoPreviewCard.classList.remove("hidden");
  }

  async function handleAnalyzeVideo() {
    if (state.isBusy) return;
    hideHomeError();
    if (!state.selectedVideoFile) {
      showHomeError("Please select a video file first.");
      return;
    }
    const claimText = dom.videoClaimInput ? dom.videoClaimInput.value.trim() : "";
    setBusy(true, "Extracting & Analyzing Video Key-Frames...", "Running AI-generation, ELA, and origin checks on extracted frames.");
    try {
      const report = await window.VerifactApi.verifyVideo(state.selectedVideoFile, claimText);
      saveReportToLocalHistory(report);
      renderReport(report);
      switchView("result", { resultId: report.verification_id });
    } catch (err) {
      showHomeError(err.message || "Failed to analyze uploaded video.");
    } finally {
      setBusy(false);
    }
  }

  // =========================================================
  // REPORT RENDERING (TEXT / URL / IMAGE)
  // =========================================================
  function getVerdictStyleMeta(verdict) {
    switch ((verdict || "").toUpperCase()) {
      case "SUPPORTED":
        return {
          statusCls: "status-supported",
          textCls: "verdict-text-supported",
          iconBgCls: "verdict-icon-bg-supported",
          iconSvg: `<svg class="w-7 h-7" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/></svg>`,
        };
      case "FALSE":
        return {
          statusCls: "status-false",
          textCls: "verdict-text-false",
          iconBgCls: "verdict-icon-bg-false",
          iconSvg: `<svg class="w-7 h-7" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="m15 9-6 6"/><path d="m9 9 6 6"/></svg>`,
        };
      case "MISLEADING":
        return {
          statusCls: "status-misleading",
          textCls: "verdict-text-misleading",
          iconBgCls: "verdict-icon-bg-misleading",
          iconSvg: `<svg class="w-7 h-7" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><path d="M12 9v4"/><path d="M12 17h.01"/></svg>`,
        };
      case "INCONCLUSIVE":
        return {
          statusCls: "status-inconclusive",
          textCls: "verdict-text-inconclusive",
          iconBgCls: "verdict-icon-bg-inconclusive",
          iconSvg: `<svg class="w-7 h-7" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"/><path d="M12 17h.01"/></svg>`,
        };
      default:
        return {
          statusCls: "status-unverified",
          textCls: "verdict-text-unverified",
          iconBgCls: "verdict-icon-bg-unverified",
          iconSvg: `<svg class="w-7 h-7" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>`,
        };
    }
  }

  function getVerdictDisplayLabel(verdict) {
    switch ((verdict || "").toUpperCase()) {
      case "SUPPORTED":
        return "Supported (Likely Real)";
      case "FALSE":
        return "False (Fake / AI)";
      case "MISLEADING":
        return "Misleading (Out of Context)";
      case "INCONCLUSIVE":
      case "UNVERIFIED":
      default:
        return "Unverified (Low Confidence)";
    }
  }

  function getRelationshipBadgeClass(relationship) {
    const r = (relationship || "").toLowerCase();
    if (r.includes("support")) return "status-supported";
    if (r.includes("contradict")) return "status-false";
    if (r.includes("insufficient")) return "status-inconclusive";
    return "status-unverified";
  }

  function renderReport(report) {
    if (!report || !report.result) return;
    state.currentReport = report;

    const r = report.result;
    const vType = (report.verification_type || "text").toLowerCase();
    const verdict = (r.verdict || "UNVERIFIED").toUpperCase();
    const meta = getVerdictStyleMeta(verdict);

    // Header meta
    if (dom.resTypeBadge) dom.resTypeBadge.textContent = vType.toUpperCase();
    if (dom.resTimestamp) dom.resTimestamp.textContent = formatTimestamp(report.created_at);

    // Verdict Summary Card
    if (dom.resVerdictIconWrap) {
      dom.resVerdictIconWrap.className = `w-14 h-14 rounded-full flex items-center justify-center shrink-0 ${meta.iconBgCls}`;
    }
    if (dom.resVerdictIconSvg) dom.resVerdictIconSvg.innerHTML = meta.iconSvg;

    if (dom.resVerdictLabel) {
      dom.resVerdictLabel.className = `text-2xl sm:text-3xl font-bold tracking-tight ${meta.textCls}`;
      dom.resVerdictLabel.textContent = getVerdictDisplayLabel(verdict);
    }

    if (dom.resPredictedClassBadge) {
      dom.resPredictedClassBadge.className = `px-2.5 py-0.5 rounded-full text-xs font-semibold ${meta.statusCls}`;
      dom.resPredictedClassBadge.textContent = r.status_label || r.predicted_class || verdict;
    }

    if (dom.resVerdictSubtitle) {
      dom.resVerdictSubtitle.textContent = r.summary || "";
    }

    // Confidence box (honest N/A when null)
    const hasConf = r.confidence_percent !== null && r.confidence_percent !== undefined;
    if (dom.resConfidenceValue) {
      dom.resConfidenceValue.textContent = hasConf ? `${Number(r.confidence_percent).toFixed(1)}%` : "N/A";
    }
    if (dom.resConfidenceNote) {
      const technical = report.technical || {};
      const pClass = String(r.predicted_class || "").toLowerCase();
      let noteText = "";
      let badgeCls = "status-unverified";

      if (!hasConf) {
        noteText = vType === "image"
          ? "AI detector offline (ELA clean only)"
          : "Evidence / retrieval only";
      } else if (vType === "image") {
        if (pClass === "ai_generated") {
          noteText = "Class: AI-Generated";
          badgeCls = "status-false";
        } else if (pClass === "likely_real_photo") {
          noteText = "Class: Real Photo";
          badgeCls = "status-supported";
        } else if (pClass === "possible_edited_media" || pClass === "recycled_out_of_context") {
          noteText = pClass === "recycled_out_of_context" ? "Class: Recycled" : "Class: Edited";
          badgeCls = "status-misleading";
        } else {
          noteText = technical.model_loaded ? "Class: Forensic Check" : "Class: Baseline";
        }
      } else {
        const confVal = Number(r.confidence_percent);
        const isBorderline = Number.isFinite(confVal) && confVal < 65;
        const isUncertainVerdict = verdict === "UNVERIFIED" || verdict === "INCONCLUSIVE";
        const displayClass = pClass ? pClass.toUpperCase() : "EVALUATED";

        if (isUncertainVerdict) {
          noteText = isBorderline
            ? `ML Lean: ${displayClass} (Borderline)`
            : `ML Lean: ${displayClass}`;
          badgeCls = isBorderline ? "status-misleading" : "status-unverified";
        } else if (verdict === "MISLEADING") {
          noteText = `ML Lean: ${displayClass}`;
          badgeCls = "status-misleading";
        } else {
          noteText = `Class: ${displayClass}`;
          if (pClass === "real") {
            badgeCls = "status-supported";
          } else if (pClass === "fake") {
            badgeCls = "status-false";
          }
        }
      }
      dom.resConfidenceNote.className = `inline-block mt-1.5 px-3 py-1 rounded-full text-xs sm:text-sm font-semibold ${badgeCls}`;
      dom.resConfidenceNote.textContent = noteText;
    }

    // Submitted Content + Language
    if (dom.resSubmittedContent) {
      dom.resSubmittedContent.textContent = report.submitted_content || "";
    }
    if (dom.resDetectedLanguage) {
      dom.resDetectedLanguage.textContent = report.language ? `Detected: ${report.language}` : "";
    }

    // Evidence Overview & AI Explanation
    const ev = report.evidence || {};
    const isImageReport = vType === "image";
    if (dom.resEvidenceInsightsRow) {
      dom.resEvidenceInsightsRow.classList.toggle("hidden", isImageReport);
    }
    if (dom.resTechnicalDetails) {
      dom.resTechnicalDetails.open = false;
    }
    if (dom.resToggleReportBtn) {
      const span = dom.resToggleReportBtn.querySelector("span");
      if (span) span.textContent = "View Full Report";
    }

    if (!isImageReport) {
      if (dom.resSupportingCount) dom.resSupportingCount.textContent = String(ev.supporting_sources ?? 0);
      if (dom.resContradictingCount) dom.resContradictingCount.textContent = String(ev.contradicting_sources ?? 0);
      if (dom.resUnverifiedCount) dom.resUnverifiedCount.textContent = String(ev.unverified_details ?? 0);

      if (dom.resAiExplanation) {
        dom.resAiExplanation.textContent = report.explanation || "";
      }

      if (dom.resKeyInsightsList) {
        const insights = Array.isArray(report.key_insights) ? report.key_insights : [];
        dom.resKeyInsightsList.innerHTML = insights.length
          ? insights
              .map(
                (item) => `
                <li class="flex items-start gap-2">
                  <svg class="w-4 h-4 mt-0.5 shrink-0 text-[var(--text-main)]" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                    <path d="M22 11.08V12a10 10 0 1 1-5.93-9.14" />
                    <polyline points="22 4 12 14.01 9 11.01" />
                  </svg>
                  <span>${escapeHtml(item)}</span>
                </li>
              `
              )
              .join("")
          : '<li class="text-[var(--text-muted)]">No extra pattern signals recorded.</li>';
      }
    }

    // URL Details Section
    if (dom.resUrlSection) {
      if (vType === "url" && report.url_details) {
        const u = report.url_details;
        dom.resUrlSection.classList.remove("hidden");
        const safeUrl = sanitizeHttpUrl(u.original_url);
        if (dom.resUrlExternalLink) {
          dom.resUrlExternalLink.href = safeUrl || "#";
          dom.resUrlExternalLink.classList.toggle("hidden", !safeUrl);
        }
        if (dom.resUrlDomain) dom.resUrlDomain.textContent = u.domain || "Unknown";
        if (dom.resUrlDate) dom.resUrlDate.textContent = u.publication_date || "Not specified";
        if (dom.resUrlWords) dom.resUrlWords.textContent = `${u.word_count || 0} words`;
        if (dom.resUrlTitle) dom.resUrlTitle.textContent = u.title || "Untitled Article";
        if (dom.resUrlSummary) dom.resUrlSummary.textContent = u.summary || "";
      } else {
        dom.resUrlSection.classList.add("hidden");
      }
    }

    // Image Forensics Section (Reference Screenshot 2 + Section 5.C)
    if (dom.resImageSection) {
      if (isImageReport && report.image_forensics) {
        const imgF = report.image_forensics;
        dom.resImageSection.classList.remove("hidden");

        const badgeText = imgF.review_badge || "Inconclusive Forensic Result";
        const badgeLower = badgeText.toLowerCase();
        let forensicBadgeCls = "status-supported";
        if (badgeLower.includes("ai-generated")) {
          forensicBadgeCls = "status-false";
        } else if (badgeLower.includes("recycled") || badgeLower.includes("old")) {
          forensicBadgeCls = "status-misleading";
        } else if (badgeLower.includes("review") || badgeLower.includes("inconclusive")) {
          forensicBadgeCls = "status-review-required";
        }
        if (dom.resForensicBadge) {
          dom.resForensicBadge.className = `inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-semibold ${forensicBadgeCls}`;
          dom.resForensicBadge.textContent = badgeText;
        }
        if (dom.resImageQualityBadge) {
          dom.resImageQualityBadge.textContent = `Recompression Q=${imgF.quality || 90}`;
        }

        const origUrl = window.VerifactApi.resolveAssetUrl(imgF.original_image_url);
        const elaUrl = window.VerifactApi.resolveAssetUrl(imgF.ela_image_url);
        if (dom.resOrigImageImg) {
          dom.resOrigImageImg.src = origUrl || "";
        }
        if (dom.resElaImageImg) {
          dom.resElaImageImg.src = elaUrl || "";
        }

        const ela = imgF.ela_metrics || {};
        if (dom.resImgDimensions) dom.resImgDimensions.textContent = imgF.dimensions || `${imgF.width} x ${imgF.height} px`;
        if (dom.resImgFormat) dom.resImgFormat.textContent = `${imgF.format || "IMG"} / Q${imgF.quality || 90}`;
        if (dom.resImgElaMean) dom.resImgElaMean.textContent = ela.ela_mean !== undefined ? Number(ela.ela_mean).toFixed(4) : "—";
        if (dom.resImgElaMax) dom.resImgElaMax.textContent = ela.ela_max !== undefined ? Number(ela.ela_max).toFixed(2) : "—";

        const anomalies = Array.isArray(imgF.detected_anomalies) ? imgF.detected_anomalies : [];
        if (dom.resImgAnomaliesList) {
          dom.resImgAnomaliesList.innerHTML = anomalies.length
            ? anomalies.map((a) => `<li>${escapeHtml(a)}</li>`).join("")
            : "<li>No significant compression anomaly flagged.</li>";
        }

        const indicators = Array.isArray(imgF.manipulation_indicators) ? imgF.manipulation_indicators : [];
        if (dom.resImgIndicatorsList) {
          dom.resImgIndicatorsList.innerHTML = indicators.length
            ? indicators.map((m) => `<li>${escapeHtml(m)}</li>`).join("")
            : "<li>No secondary manipulation indicator triggered.</li>";
        }

        if (dom.resImgMetadataList) {
          const metaObj = imgF.metadata || {};
          const entries = [];
          if (metaObj.color_mode) entries.push(["Color Mode", metaObj.color_mode]);
          if (metaObj.file_size_kb !== undefined) entries.push(["File Size", `${metaObj.file_size_kb} KB`]);
          if (metaObj.dpi) entries.push(["Resolution (DPI)", metaObj.dpi]);
          entries.push(["ICC Profile", metaObj.has_icc_profile ? "Present" : "None"]);
          if (metaObj.exif && typeof metaObj.exif === "object") {
            Object.entries(metaObj.exif).forEach(([k, v]) => entries.push([`EXIF: ${k}`, String(v)]));
          } else {
            entries.push(["EXIF Tags", "No camera/software EXIF metadata present"]);
          }

          dom.resImgMetadataList.innerHTML = entries
            .map(
              ([k, v]) =>
                `<div class="flex items-center justify-between gap-2 bg-[var(--card-bg)] border border-[var(--card-border)] rounded px-2.5 py-1.5"><span class="text-[var(--text-muted)]">${escapeHtml(k)}</span><span class="font-medium text-[var(--text-main)] text-right truncate">${escapeHtml(v)}</span></div>`
            )
            .join("");
        }

        if (dom.resImgAssessment) {
          dom.resImgAssessment.textContent =
            imgF.forensic_assessment ||
            "ELA anomalies indicate compression differences and do not independently prove tampering.";
        }

        // AI-Generated vs Real Card
        const aiGen = imgF.ai_generation || null;
        if (dom.resAiGenBadge) {
          const aiLabel = aiGen && aiGen.label ? aiGen.label : "UNCERTAIN";
          let badgeCls = "status-unverified";
          let labelText = "Uncertain";
          if (aiLabel === "AI_GENERATED") {
            badgeCls = "status-false";
            labelText = "AI-Generated";
          } else if (aiLabel === "LIKELY_REAL") {
            badgeCls = "status-supported";
            labelText = "Likely Real";
          }
          dom.resAiGenBadge.className = `px-2.5 py-0.5 rounded-full text-xs font-semibold ${badgeCls}`;
          dom.resAiGenBadge.textContent = labelText;
        }
        if (dom.resAiGenScore) {
          if (aiGen && aiGen.ai_probability !== null && aiGen.ai_probability !== undefined) {
            dom.resAiGenScore.textContent = `AI Probability: ${aiGen.ai_probability}% • Real: ${aiGen.real_probability ?? (100 - aiGen.ai_probability).toFixed(1)}%`;
          } else {
            dom.resAiGenScore.textContent = "Deep-learning probability: N/A (Metadata/C2PA inspection active)";
          }
        }
        if (dom.resAiGenMode) {
          const isDeep = aiGen && aiGen.ai_probability !== null && aiGen.ai_probability !== undefined;
          dom.resAiGenMode.textContent = aiGen
            ? (isDeep ? "Detector: AI Vision API" : "Detector: Metadata Inspector")
            : "";
        }
        if (dom.resAiGenNote) {
          dom.resAiGenNote.textContent = (aiGen && aiGen.note) || "Metadata and C2PA signature scan completed.";
        }

        // Reverse Image & Recycled Media Card
        const rev = imgF.reverse_image || null;
        if (dom.resReverseImgBadge) {
          const recycled = Boolean(rev && rev.recycled_media_suspected);
          const hasMatches = rev && rev.status === "matches_found";
          let revCls = "status-unverified";
          let revText = "Not Configured";
          if (recycled) {
            revCls = "status-misleading";
            revText = "Recycled / Old Media";
          } else if (hasMatches) {
            revCls = "status-inconclusive";
            revText = "Matches Found";
          } else if (rev && rev.status === "no_matches") {
            revCls = "status-supported";
            revText = "No Prior Match";
          } else {
            revText = "Local dHash Only";
          }
          dom.resReverseImgBadge.className = `px-2.5 py-0.5 rounded-full text-xs font-semibold ${revCls}`;
          dom.resReverseImgBadge.textContent = revText;
        }
        if (dom.resReverseImgDate) {
          dom.resReverseImgDate.textContent =
            rev && rev.earliest_date ? `Earliest Seen: ${rev.earliest_date}` : "Earliest Seen: Unknown";
        }
        if (dom.resReverseImgHash) {
          dom.resReverseImgHash.textContent =
            rev && rev.perceptual_hash ? `dHash: ${rev.perceptual_hash}` : "";
        }
        if (dom.resReverseImgNote) {
          dom.resReverseImgNote.textContent =
            (rev && (rev.context_mismatch_warning || rev.note)) ||
            "Perceptual hash check completed.";
        }
        if (dom.resReverseImgList) {
          const dupItems = (rev && Array.isArray(rev.local_duplicates) ? rev.local_duplicates : []).map(
            (d) =>
              `<li>Local archive match (${escapeHtml(d.similarity_percent)}% similar) from ${escapeHtml(String(d.created_at || "").slice(0, 10))} — Verdict: <strong>${escapeHtml(d.verdict)}</strong></li>`
          );
          const webItems = (rev && Array.isArray(rev.web_matches) ? rev.web_matches : []).slice(0, 4).map((w) => {
            const safeUrl = sanitizeHttpUrl(w.url);
            const titleHtml = safeUrl
              ? `<a href="${escapeHtml(safeUrl)}" target="_blank" rel="noopener noreferrer" class="underline hover:text-[var(--text-main)]">${escapeHtml(w.title || w.domain || "Web Match")}</a>`
              : escapeHtml(w.title || w.domain || "Web Match");
            const badge = w.is_fact_check ? ` <span class="status-false px-1.5 py-0.5 rounded text-[10px] font-semibold">Fact-Check</span>` : "";
            const dateStr = w.date ? ` (${escapeHtml(w.date)})` : "";
            return `<li>${titleHtml}${dateStr}${badge}</li>`;
          });
          dom.resReverseImgList.innerHTML = [...dupItems, ...webItems].join("");
        }
      } else {
        dom.resImageSection.classList.add("hidden");
      }
    }

    // Video Forensics Section
    if (dom.resVideoSection && dom.resVideoFramesGrid) {
      const vf = report.video_forensics || null;
      if (vType === "video" && vf && Array.isArray(vf.frames) && vf.frames.length > 0) {
        dom.resVideoSection.classList.remove("hidden");
        if (dom.resVideoMetaBadge) {
          const dur = vf.duration_seconds ? `${vf.duration_seconds}s • ` : "";
          dom.resVideoMetaBadge.textContent = `${dur}${vf.frame_count_analyzed} key-frame(s) analyzed`;
        }
        dom.resVideoFramesGrid.innerHTML = vf.frames
          .map((fr, idx) => {
            const imgUrl = window.VerifactApi.resolveAssetUrl(fr.frame_image_url);
            const aiLbl = fr.ai_generation ? fr.ai_generation.label : "UNCERTAIN";
            const aiProb = fr.ai_generation && fr.ai_generation.ai_probability !== null && fr.ai_generation.ai_probability !== undefined
              ? `${fr.ai_generation.ai_probability}% AI`
              : aiLbl;
            const revBadge = fr.reverse_image && fr.reverse_image.recycled_media_suspected
              ? "Recycled Match"
              : "Origin Checked";
            return `
              <div class="vf-card-subtle p-3 space-y-2">
                <div class="rounded-lg overflow-hidden border border-[var(--card-border)] bg-[var(--bg-subtle)] aspect-[16/10] flex items-center justify-center">
                  <img src="${escapeHtml(imgUrl)}" alt="Video key-frame ${idx + 1}" class="w-full h-full object-contain" />
                </div>
                <div class="flex items-center justify-between text-xs">
                  <span class="font-semibold text-[var(--text-main)]">Frame #${idx + 1} (${escapeHtml(fr.timestamp_seconds)}s)</span>
                  <span class="font-code text-[var(--text-secondary)]">${escapeHtml(aiProb)} • ${escapeHtml(revBadge)}</span>
                </div>
              </div>
            `;
          })
          .join("");
      } else {
        dom.resVideoSection.classList.add("hidden");
        dom.resVideoFramesGrid.innerHTML = "";
      }
    }

    // Fact-Check Organization Verdicts Section
    if (dom.resFactCheckSection && dom.resFactCheckList) {
      const fcClaims = Array.isArray(report.fact_check_claims) ? report.fact_check_claims : [];
      if (fcClaims.length > 0) {
        dom.resFactCheckSection.classList.remove("hidden");
        if (dom.resFactCheckCount) {
          dom.resFactCheckCount.textContent = `${fcClaims.length} fact-check match(es)`;
        }
        dom.resFactCheckList.innerHTML = fcClaims
          .map((fc) => {
            const safeUrl = sanitizeHttpUrl(fc.url);
            const dateText = fc.review_date ? ` • ${escapeHtml(fc.review_date)}` : "";
            return `
              <div class="vf-card-subtle p-3.5 flex flex-col sm:flex-row sm:items-center justify-between gap-2.5">
                <div class="space-y-1 min-w-0">
                  <div class="flex flex-wrap items-center gap-2 text-xs">
                    <span class="font-semibold text-[var(--text-main)]">${escapeHtml(fc.publisher || "Fact-Checker")}</span>
                    <span class="status-misleading px-2 py-0.5 rounded-full font-semibold">${escapeHtml(fc.rating || "Reviewed")}</span>
                    <span class="text-[var(--text-muted)]">${dateText}</span>
                  </div>
                  <p class="text-xs sm:text-sm text-[var(--text-secondary)] leading-snug">${escapeHtml(fc.claim_text || "")}</p>
                </div>
                ${
                  safeUrl
                    ? `<a href="${escapeHtml(safeUrl)}" target="_blank" rel="noopener noreferrer" class="text-xs font-medium text-[var(--text-secondary)] hover:text-[var(--text-main)] underline shrink-0">Read Fact-Check</a>`
                    : ""
                }
              </div>
            `;
          })
          .join("");
      } else {
        dom.resFactCheckSection.classList.add("hidden");
        dom.resFactCheckList.innerHTML = "";
      }
    }

    // Source Analysis Section
    if (dom.resSourceSection) {
      const sources = Array.isArray(ev.sources) ? ev.sources : [];
      const hideSources = isImageReport && sources.length === 0;
      dom.resSourceSection.classList.toggle("hidden", hideSources);
      if (!hideSources && dom.resSourcesList) {
        if (dom.resSourceCountBadge) {
          dom.resSourceCountBadge.textContent = `${sources.length} source(s) retrieved`;
        }
        if (!sources.length) {
          dom.resSourcesList.innerHTML = `
            <div class="vf-card-subtle p-4 text-xs sm:text-sm text-[var(--text-muted)]">
              No matching verified dataset articles or live web references were retrieved for this query.
            </div>
          `;
        } else {
          dom.resSourcesList.innerHTML = sources
            .map((src) => {
              const pubName = src.publisher || "Source";
              const initial = escapeHtml(pubName.trim().charAt(0).toUpperCase() || "S");
              const relCls = getRelationshipBadgeClass(src.relationship);
              const safeSrcUrl = sanitizeHttpUrl(src.url);
              const dateMeta = [src.date, src.subject, src.relevance].filter(Boolean).join(" • ");
              return `
                <div class="vf-card-subtle p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                  <div class="flex items-start gap-3 min-w-0">
                    <span class="vf-source-badge w-9 h-9 rounded-lg font-bold text-sm flex items-center justify-center shrink-0">
                      ${initial}
                    </span>
                    <div class="min-w-0 space-y-1">
                      <div class="flex flex-wrap items-center gap-2">
                        <span class="text-sm font-semibold text-[var(--text-main)]">${escapeHtml(pubName)}</span>
                        <span class="text-xs text-[var(--text-muted)]">${escapeHtml(dateMeta)}</span>
                      </div>
                      <p class="text-sm font-medium text-[var(--text-secondary)] leading-snug">${escapeHtml(src.title || "")}</p>
                      ${
                        src.snippet
                          ? `<p class="text-xs text-[var(--text-muted)] line-clamp-2">${escapeHtml(src.snippet)}</p>`
                          : ""
                      }
                    </div>
                  </div>
                  <div class="flex items-center gap-2 shrink-0 sm:flex-col sm:items-end">
                    <span class="${relCls} px-2.5 py-0.5 rounded-full text-xs font-semibold whitespace-nowrap">
                      ${escapeHtml(src.relationship || "Related Information")}
                    </span>
                    ${
                      safeSrcUrl
                        ? `<a href="${escapeHtml(safeSrcUrl)}" target="_blank" rel="noopener noreferrer" class="text-xs font-medium text-[var(--text-secondary)] hover:text-[var(--text-main)] underline whitespace-nowrap">Open Source</a>`
                        : ""
                    }
                  </div>
                </div>
              `;
            })
            .join("");
        }
      }
    }

    // Expandable Technical Details (concise, generic API status)
    if (dom.resTechnicalGrid) {
      const tech = report.technical || {};
      const apiStatus = tech.api_status || {};
      const formatAiApiStatus = () => {
        const g = apiStatus.gemini;
        if (!g) return "—";
        if (g.status === "ok") return "Active";
        if (g.status === "error") return "Unavailable";
        if (g.status === "not_configured") return "Not Configured";
        return g.status || "—";
      };
      const formatFactCheckStatus = () => {
        const fc = apiStatus.google_fact_check;
        if (!fc) return "—";
        if (fc.status === "ok") return `Active (${fc.matches ?? 0} match)`;
        if (fc.status === "no_matches") return "Active (0 matches)";
        if (fc.status === "error") return "Unavailable";
        if (fc.status === "skipped") return "Skipped";
        if (fc.status === "not_configured") return "Not Configured";
        return fc.status || "—";
      };

      const techFields = [
        ["Model", tech.model_name || "—"],
        ["Confidence", tech.confidence !== null && tech.confidence !== undefined ? `${tech.confidence}%` : "N/A"],
        ["Time", `${tech.processing_time ?? report.processing_time ?? 0} s`],
        ["Pipeline", tech.pipeline || "—"],
        ["AI API", formatAiApiStatus()],
        ["Fact Check API", formatFactCheckStatus()],
      ];
      if (apiStatus.ai_image_detector) {
        const aiSt = apiStatus.ai_image_detector;
        techFields.push([
          "AI Image API",
          aiSt.error ? "Unavailable" : (aiSt.status === "ok" ? "Active" : "Metadata Only"),
        ]);
      }
      if (apiStatus.reverse_image_search) {
        const revSt = apiStatus.reverse_image_search;
        techFields.push([
          "Reverse Search API",
          revSt.error ? "Unavailable" : (revSt.status === "not_configured" ? "Local Only" : "Active"),
        ]);
      }
      dom.resTechnicalGrid.innerHTML = techFields
        .map(
          ([label, val]) => `
          <div class="vf-card-subtle p-2.5 space-y-0.5">
            <p class="text-[11px] text-[var(--text-muted)]">${escapeHtml(label)}</p>
            <p class="font-medium text-[var(--text-main)] break-words">${escapeHtml(val)}</p>
          </div>
        `
        )
        .join("");
    }
  }

  // =========================================================
  // BROWSER LOCALSTORAGE HISTORY STORE (Zero Server Storage)
  // =========================================================
  const LOCAL_HISTORY_KEY = "verifact_local_history_v1";
  const MAX_LOCAL_HISTORY_ITEMS = 30;

  function readLocalHistory() {
    try {
      const raw = window.localStorage.getItem(LOCAL_HISTORY_KEY);
      if (!raw) return [];
      const parsed = JSON.parse(raw);
      return Array.isArray(parsed) ? parsed : [];
    } catch {
      return [];
    }
  }

  function writeLocalHistory(records) {
    const list = Array.isArray(records) ? records.slice(0, MAX_LOCAL_HISTORY_ITEMS) : [];
    while (list.length >= 0) {
      try {
        window.localStorage.setItem(LOCAL_HISTORY_KEY, JSON.stringify(list));
        return;
      } catch {
        if (list.length <= 1) return;
        list.pop();
      }
    }
  }

  function saveReportToLocalHistory(report) {
    if (!report || !report.verification_id) return;
    const res = report.result || {};
    const vType = (report.verification_type || "text").toLowerCase();
    const urlTitle = report.url_details && report.url_details.title ? report.url_details.title : "";
    const imgFilename = report.image_forensics && report.image_forensics.filename ? report.image_forensics.filename : "";
    const title = String(urlTitle || report.submitted_content || imgFilename || "Untitled Verification").slice(0, 160);
    const origImg = report.image_forensics && report.image_forensics.original_image_url
      ? report.image_forensics.original_image_url
      : null;

    const entry = {
      id: report.verification_id,
      verification_type: vType,
      title,
      submitted_input: String(report.submitted_content || "").slice(0, 255),
      verdict: res.verdict || "UNVERIFIED",
      predicted_class: res.predicted_class || "unverified",
      confidence: res.confidence_percent ?? null,
      language: report.language || "Unknown",
      original_image_path: origImg,
      created_at: report.created_at || new Date().toISOString(),
      report,
    };

    const existing = readLocalHistory().filter((item) => item && item.id !== entry.id);
    existing.unshift(entry);
    writeLocalHistory(existing);
  }

  function queryLocalHistory({ type = "all", status = "", q = "", page = 1, page_size = 8 } = {}) {
    let items = readLocalHistory();
    const tFilter = (type || "all").toLowerCase().trim();
    const sFilter = (status || "").toUpperCase().trim();
    const qFilter = (q || "").toLowerCase().trim();

    if (tFilter && tFilter !== "all") {
      items = items.filter((item) => (item.verification_type || "").toLowerCase() === tFilter);
    }
    if (sFilter) {
      items = items.filter((item) => (item.verdict || "").toUpperCase() === sFilter);
    }
    if (qFilter) {
      items = items.filter((item) => {
        const hay = `${item.title || ""} ${item.submitted_input || ""} ${item.verdict || ""}`.toLowerCase();
        return hay.includes(qFilter);
      });
    }

    const total = items.length;
    const size = Math.max(1, Number(page_size) || 8);
    const totalPages = Math.max(1, Math.ceil(total / size));
    const safePage = Math.min(Math.max(1, Number(page) || 1), totalPages);
    const start = (safePage - 1) * size;
    return {
      total,
      page: safePage,
      page_size: size,
      total_pages: totalPages,
      items: items.slice(start, start + size),
    };
  }

  async function openSavedReport(verificationId, { pushHash = true } = {}) {
    try {
      const localMatch = readLocalHistory().find((item) => item && item.id === verificationId);
      const record = localMatch || (await window.VerifactApi.getHistoryDetail(verificationId));
      const report = record && record.report && record.report.result ? record.report : record;
      renderReport(report);
      switchView("result", { pushHash, resultId: verificationId });
    } catch (err) {
      switchView("home", { pushHash: true });
      showHomeError(err.message || "Could not load saved verification report.");
    }
  }

  // =========================================================
  // BROWSER-PERSISTED HISTORY PAGE
  // =========================================================
  function getModalitySmallIcon(vType) {
    if (vType === "url") {
      return `<svg class="w-4 h-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71"/><path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71"/></svg>`;
    }
    if (vType === "image") {
      return `<svg class="w-4 h-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect width="18" height="18" x="3" y="3" rx="2" ry="2"/><circle cx="9" cy="9" r="2"/><path d="m21 15-3.086-3.086a2 2 0 0 0-2.828 0L6 21"/></svg>`;
    }
    return `<span class="font-bold text-sm">T</span>`;
  }

  function formatVerdictTitleCase(verdict) {
    const v = (verdict || "UNVERIFIED").toLowerCase();
    return v.charAt(0).toUpperCase() + v.slice(1);
  }

  async function loadHistory() {
    if (!dom.historyListContainer) return;
    dom.historyListContainer.innerHTML =
      '<div class="vf-card-subtle p-6 text-center text-sm text-[var(--text-muted)]">Loading verification history...</div>';

    try {
      const data = queryLocalHistory({
        type: state.history.type,
        status: state.history.status,
        q: state.history.q,
        page: state.history.page,
        page_size: state.history.pageSize,
      });

      const items = Array.isArray(data.items) ? data.items : [];
      state.history.totalPages = Math.max(1, data.total_pages || 1);

      if (dom.historyCountSummary) {
        dom.historyCountSummary.textContent = `${data.total || 0} record(s) found • Page ${data.page || 1} of ${state.history.totalPages}`;
      }

      if (!items.length) {
        dom.historyListContainer.innerHTML = `
          <div class="vf-card-subtle p-8 text-center space-y-2">
            <p class="text-sm font-semibold text-[var(--text-main)]">No verification records found</p>
            <p class="text-xs text-[var(--text-muted)]">Run a text claim, URL, or image analysis on the Home workspace to record history.</p>
          </div>
        `;
      } else {
        dom.historyListContainer.innerHTML = items
          .map((item) => {
            const vType = (item.verification_type || "text").toLowerCase();
            const meta = getVerdictStyleMeta(item.verdict);
            const relDate = formatRelativeDate(item.created_at) || formatTimestamp(item.created_at);

            let thumbHtml = `
              <span class="w-11 h-11 rounded-lg bg-[var(--bg-muted)] text-[var(--text-main)] flex items-center justify-center shrink-0">
                ${getModalitySmallIcon(vType)}
              </span>
            `;
            if (vType === "image" && item.original_image_path) {
              const rawPath = /^(https?:|data:|blob:|\/)/i.test(item.original_image_path)
                ? item.original_image_path
                : `/api/uploads/${item.original_image_path}`;
              const fullThumb = window.VerifactApi.resolveAssetUrl(rawPath);
              thumbHtml = `
                <img src="${escapeHtml(fullThumb)}" alt="" class="w-11 h-11 rounded-lg object-cover border border-[var(--card-border)] shrink-0" />
              `;
            }

            const titleText = item.title || item.submitted_input || "Untitled Verification";
            const subMeta = `${vType === "url" ? "URL" : vType === "image" ? "Image" : vType === "video" ? "Video" : "Text"} • ${relDate}`;

            return `
              <div
                class="history-row vf-card-subtle px-4 py-3 flex items-center justify-between gap-3 cursor-pointer hover:border-[var(--text-subtle)] transition-colors"
                data-open-id="${escapeHtml(item.id)}"
              >
                <div class="flex items-center gap-3.5 min-w-0">
                  ${thumbHtml}
                  <div class="min-w-0">
                    <p class="text-sm font-medium text-[var(--text-main)] truncate" title="${escapeHtml(titleText)}">
                      ${escapeHtml(titleText)}
                    </p>
                    <p class="text-xs text-[var(--text-muted)] mt-0.5">${escapeHtml(subMeta)}</p>
                  </div>
                </div>

                <div class="flex items-center gap-2 shrink-0">
                  <span class="${meta.statusCls} px-2.5 py-0.5 rounded-full text-xs font-semibold">
                    ${escapeHtml(getVerdictDisplayLabel(item.verdict))}
                  </span>
                  <button
                    type="button"
                    class="history-delete-btn p-1.5 rounded-md text-[var(--text-muted)] hover:text-red-600 dark:hover:text-red-400 hover:bg-[var(--bg-muted)] transition-colors"
                    data-delete-id="${escapeHtml(item.id)}"
                    title="Delete record"
                    aria-label="Delete verification record"
                  >
                    <svg class="w-3.5 h-3.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                      <path d="M3 6h18" />
                      <path d="M19 6v14c0 1-1 2-2 2H7c-1 0-2-1-2-2V6" />
                    </svg>
                  </button>
                  <svg class="w-4 h-4 text-[var(--text-subtle)]" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                    <path d="m9 18 6-6-6-6" />
                  </svg>
                </div>
              </div>
            `;
          })
          .join("");
      }

      renderHistoryPagination(data.page || 1, state.history.totalPages);
    } catch (err) {
      dom.historyListContainer.innerHTML = `<div class="vf-card-subtle p-4 text-xs text-red-600 dark:text-red-400">Failed to load history: ${escapeHtml(err.message)}</div>`;
    }
  }

  function renderHistoryPagination(currentPage, totalPages) {
    if (!dom.historyPagination) return;
    if (totalPages <= 1) {
      dom.historyPagination.innerHTML = "";
      return;
    }

    const parts = [];
    parts.push(`
      <button
        type="button"
        class="history-page-btn vf-btn-secondary px-2.5 py-1 text-xs"
        data-page="${currentPage - 1}"
        ${currentPage <= 1 ? "disabled" : ""}
        aria-label="Previous page"
      >&lsaquo;</button>
    `);

    const startPage = Math.max(1, currentPage - 2);
    const endPage = Math.min(totalPages, startPage + 4);
    for (let p = startPage; p <= endPage; p++) {
      const isCurrent = p === currentPage;
      parts.push(`
        <button
          type="button"
          class="history-page-btn ${isCurrent ? "vf-btn-primary" : "vf-btn-secondary"} px-2.5 py-1 text-xs min-w-[28px]"
          data-page="${p}"
        >${p}</button>
      `);
    }

    parts.push(`
      <button
        type="button"
        class="history-page-btn vf-btn-secondary px-2.5 py-1 text-xs"
        data-page="${currentPage + 1}"
        ${currentPage >= totalPages ? "disabled" : ""}
        aria-label="Next page"
      >&rsaquo;</button>
    `);

    dom.historyPagination.innerHTML = parts.join("");
  }

  async function handleDeleteSingleHistory(verificationId) {
    try {
      const filtered = readLocalHistory().filter((item) => item && item.id !== verificationId);
      writeLocalHistory(filtered);
      if (state.history.page > 1 && dom.historyListContainer && dom.historyListContainer.querySelectorAll(".history-row").length <= 1) {
        state.history.page -= 1;
      }
      await loadHistory();
    } catch {
      await loadHistory();
    }
  }

  async function handleClearHistoryClick() {
    if (!state.history.clearArmed) {
      state.history.clearArmed = true;
      if (dom.clearHistoryLabel) dom.clearHistoryLabel.textContent = "Confirm Clear All?";
      if (state.history.clearTimer) clearTimeout(state.history.clearTimer);
      state.history.clearTimer = setTimeout(() => {
        state.history.clearArmed = false;
        if (dom.clearHistoryLabel) dom.clearHistoryLabel.textContent = "Clear History";
      }, 3500);
      return;
    }

    state.history.clearArmed = false;
    if (state.history.clearTimer) clearTimeout(state.history.clearTimer);
    if (dom.clearHistoryLabel) dom.clearHistoryLabel.textContent = "Clear History";

    try {
      writeLocalHistory([]);
      state.history.page = 1;
      await loadHistory();
    } catch {
      await loadHistory();
    }
  }

  // =========================================================
  // REPORT EXPORT / COPY HELPERS
  // =========================================================
  function handleCopySummary() {
    if (!state.currentReport || !dom.resCopySummaryBtn) return;
    const r = state.currentReport;
    const res = r.result || {};
    const conf = res.confidence_percent !== null && res.confidence_percent !== undefined ? `${res.confidence_percent}%` : "N/A";
    const summaryText = [
      `VERIFACT AI Verification Report (${r.verification_id})`,
      `Type: ${(r.verification_type || "").toUpperCase()}`,
      `Verdict: ${res.verdict || "UNVERIFIED"} (${res.status_label || ""})`,
      `Confidence: ${conf}`,
      `Input: ${r.submitted_content || ""}`,
      `Explanation: ${r.explanation || ""}`,
    ].join("\n");

    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(summaryText).then(() => {
        const span = dom.resCopySummaryBtn.querySelector("span");
        if (span) {
          span.textContent = "Copied";
          setTimeout(() => {
            span.textContent = "Copy Summary";
          }, 1800);
        }
      });
    }
  }

  function handleExportJson() {
    if (!state.currentReport) return;
    const blob = new Blob([JSON.stringify(state.currentReport, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `verifact-report-${state.currentReport.verification_id || "export"}.json`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  // =========================================================
  // EVENT WIRING
  // =========================================================
  function bindEvents() {
    // Theme toggle
    if (dom.themeToggleBtn) {
      dom.themeToggleBtn.addEventListener("click", toggleTheme);
    }

    // Navigation
    if (dom.navBrandLink) {
      dom.navBrandLink.addEventListener("click", (e) => {
        e.preventDefault();
        switchView("home");
      });
    }
    if (dom.navHomeBtn) dom.navHomeBtn.addEventListener("click", () => switchView("home"));
    if (dom.navHistoryBtn) dom.navHistoryBtn.addEventListener("click", () => switchView("history"));
    if (dom.navAboutBtn) dom.navAboutBtn.addEventListener("click", () => switchView("about"));
    if (dom.navHealthBtn) dom.navHealthBtn.addEventListener("click", () => switchView("about"));
    if (dom.serverWakeupCloseBtn) {
      dom.serverWakeupCloseBtn.addEventListener("click", () => {
        wakeupBannerDismissed = true;
        if (dom.serverWakeupBanner) dom.serverWakeupBanner.classList.add("hidden");
      });
    }
    if (dom.serverWakeupRetryBtn) {
      dom.serverWakeupRetryBtn.addEventListener("click", () => {
        refreshHealthStatus();
      });
    }

    // Modality tabs
    if (dom.tabBtnText) dom.tabBtnText.addEventListener("click", () => switchTab("text"));
    if (dom.tabBtnUrl) dom.tabBtnUrl.addEventListener("click", () => switchTab("url"));
    if (dom.tabBtnImage) dom.tabBtnImage.addEventListener("click", () => switchTab("image"));
    // Video Key-Frames tab is intentionally locked as Future Implementation

    // Text inputs & samples
    if (dom.textClaimInput) {
      dom.textClaimInput.addEventListener("input", () => {
        if (dom.textCharCounter) {
          dom.textCharCounter.textContent = `${dom.textClaimInput.value.length} characters`;
        }
        updateDetectedLanguageBadge();
      });
      dom.textClaimInput.addEventListener("keydown", (e) => {
        if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
          e.preventDefault();
          handleAnalyzeText();
        }
      });
    }

    // Collapsible grouped sample library headers
    document.querySelectorAll("[data-sample-toggle]").forEach((hdr) => {
      hdr.addEventListener("click", () => {
        const box = hdr.closest(".vf-sample-library");
        if (!box) return;
        const collapsed = box.classList.toggle("is-collapsed");
        hdr.setAttribute("aria-expanded", collapsed ? "false" : "true");
      });
    });

    function clearSelectedSamples(selector) {
      document.querySelectorAll(selector).forEach((el) => el.classList.remove("is-selected"));
    }

    document.querySelectorAll(".sample-claim-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const sample = btn.getAttribute("data-sample-text") || "";
        clearSelectedSamples(".sample-claim-btn");
        btn.classList.add("is-selected");
        if (dom.textClaimInput) {
          dom.textClaimInput.value = sample;
          dom.textClaimInput.dispatchEvent(new Event("input"));
          dom.textClaimInput.focus();
        }
      });
    });

    async function pasteClipboardTextInto(inputEl, onUpdated) {
      if (!inputEl) return;
      hideHomeError();
      try {
        if (!navigator.clipboard || !navigator.clipboard.readText) {
          throw new Error("Clipboard read is not available in this browser.");
        }
        const clipText = await navigator.clipboard.readText();
        if (!clipText || !clipText.trim()) {
          showHomeError("Clipboard is empty. Copy a headline or URL first, then tap Paste.");
          return;
        }
        inputEl.value = clipText.trim();
        if (onUpdated) onUpdated();
        inputEl.focus();
      } catch {
        inputEl.focus();
        showHomeError("Clipboard access was blocked by the browser. Tap the input field and paste manually.");
      }
    }

    if (dom.pasteTextBtn) {
      dom.pasteTextBtn.addEventListener("click", () => {
        pasteClipboardTextInto(dom.textClaimInput, () => {
          dom.textClaimInput.dispatchEvent(new Event("input"));
        });
      });
    }

    if (dom.clearTextBtn) {
      dom.clearTextBtn.addEventListener("click", () => {
        clearSelectedSamples(".sample-claim-btn");
        if (dom.textClaimInput) {
          dom.textClaimInput.value = "";
          dom.textClaimInput.dispatchEvent(new Event("input"));
        }
        hideHomeError();
      });
    }
    if (dom.analyzeTextBtn) dom.analyzeTextBtn.addEventListener("click", handleAnalyzeText);

    // URL inputs & actions
    if (dom.urlInput) {
      dom.urlInput.addEventListener("input", () => {
        updateUrlFeedback();
        if (dom.urlPreviewCard) dom.urlPreviewCard.classList.add("hidden");
      });
      dom.urlInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter") {
          e.preventDefault();
          handleAnalyzeUrl();
        }
      });
    }

    document.querySelectorAll(".sample-url-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const sampleUrl = btn.getAttribute("data-sample-url") || "";
        clearSelectedSamples(".sample-url-btn");
        btn.classList.add("is-selected");
        if (dom.urlPreviewCard) dom.urlPreviewCard.classList.add("hidden");
        if (dom.urlInput) {
          dom.urlInput.value = sampleUrl;
          updateUrlFeedback();
          dom.urlInput.focus();
        }
      });
    });

    if (dom.pasteUrlBtn) {
      dom.pasteUrlBtn.addEventListener("click", () => {
        pasteClipboardTextInto(dom.urlInput, () => {
          if (dom.urlPreviewCard) dom.urlPreviewCard.classList.add("hidden");
          updateUrlFeedback();
        });
      });
    }

    if (dom.clearUrlBtn) {
      dom.clearUrlBtn.addEventListener("click", () => {
        clearSelectedSamples(".sample-url-btn");
        if (dom.urlInput) dom.urlInput.value = "";
        if (dom.urlPreviewCard) dom.urlPreviewCard.classList.add("hidden");
        updateUrlFeedback();
        hideHomeError();
      });
    }
    if (dom.previewUrlBtn) dom.previewUrlBtn.addEventListener("click", handlePreviewUrl);
    if (dom.analyzeUrlBtn) dom.analyzeUrlBtn.addEventListener("click", handleAnalyzeUrl);

    // Image Forensics events
    if (dom.imageDropzone && dom.imageFileInput) {
      dom.imageDropzone.addEventListener("click", () => dom.imageFileInput.click());
      dom.imageDropzone.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          dom.imageFileInput.click();
        }
      });

      ["dragenter", "dragover"].forEach((evt) => {
        dom.imageDropzone.addEventListener(evt, (e) => {
          e.preventDefault();
          dom.imageDropzone.classList.add("is-dragover");
        });
      });

      ["dragleave", "drop"].forEach((evt) => {
        dom.imageDropzone.addEventListener(evt, (e) => {
          e.preventDefault();
          dom.imageDropzone.classList.remove("is-dragover");
        });
      });

      dom.imageDropzone.addEventListener("drop", (e) => {
        const files = e.dataTransfer && e.dataTransfer.files;
        if (files && files[0]) selectImageFile(files[0]);
      });

      dom.imageFileInput.addEventListener("change", () => {
        if (dom.imageFileInput.files && dom.imageFileInput.files[0]) {
          selectImageFile(dom.imageFileInput.files[0]);
        }
      });
    }

    document.addEventListener("paste", (e) => {
      if (state.activeView !== "home" || state.activeTab !== "image") return;
      const items = e.clipboardData && e.clipboardData.items;
      if (!items) return;
      for (const item of items) {
        if (item.type && item.type.startsWith("image/")) {
          const blob = item.getAsFile();
          if (blob) {
            selectImageFile(blob);
            break;
          }
        }
      }
    });

    if (dom.pasteImageBtn) {
      dom.pasteImageBtn.addEventListener("click", async (e) => {
        e.preventDefault();
        e.stopPropagation();
        hideHomeError();
        try {
          if (!navigator.clipboard || !navigator.clipboard.read) {
            throw new Error("Clipboard image read unsupported.");
          }
          const items = await navigator.clipboard.read();
          for (const item of items) {
            const imgType = (item.types || []).find((t) => t.startsWith("image/"));
            if (imgType) {
              const blob = await item.getType(imgType);
              const ext = imgType.split("/")[1] || "png";
              const file = new File([blob], `pasted_image.${ext}`, { type: imgType });
              selectImageFile(file);
              return;
            }
          }
          showHomeError("No image found in clipboard. Copy an image first or tap Choose Image.");
        } catch {
          showHomeError("Browser blocked clipboard image access. Use Choose Image or press Ctrl + V.");
        }
      });
    }

    if (dom.replaceImageBtn && dom.imageFileInput) {
      dom.replaceImageBtn.addEventListener("click", () => dom.imageFileInput.click());
    }
    if (dom.removeImageBtn) {
      dom.removeImageBtn.addEventListener("click", () => {
        clearSelectedSamples(".sample-image-btn");
        clearSelectedImage();
      });
    }
    document.querySelectorAll(".sample-image-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const imgPath = btn.getAttribute("data-sample-image");
        const imgName = btn.getAttribute("data-sample-name") || "sample.jpg";
        if (!imgPath) return;
        clearSelectedSamples(".sample-image-btn");
        btn.classList.add("is-selected");
        hideHomeError();
        try {
          const resp = await window.fetch(imgPath);
          if (!resp.ok) throw new Error("Failed to load sample image.");
          const blob = await resp.blob();
          const file = new File([blob], imgName, { type: blob.type || "image/jpeg" });
          selectImageFile(file);
        } catch (err) {
          btn.classList.remove("is-selected");
          showHomeError(err && err.message ? err.message : "Could not load sample image.");
        }
      });
    });

    if (dom.elaQualitySlider && dom.elaQualityValue) {
      dom.elaQualitySlider.addEventListener("input", () => {
        dom.elaQualityValue.textContent = `${dom.elaQualitySlider.value}%`;
      });
    }
    if (dom.analyzeImageBtn) dom.analyzeImageBtn.addEventListener("click", handleAnalyzeImage);

    // Video Forensics events
    if (dom.videoDropzone && dom.videoFileInput) {
      dom.videoDropzone.addEventListener("click", () => dom.videoFileInput.click());
      dom.videoFileInput.addEventListener("change", () => {
        if (dom.videoFileInput.files && dom.videoFileInput.files[0]) {
          selectVideoFile(dom.videoFileInput.files[0]);
        }
      });
    }
    if (dom.removeVideoBtn) dom.removeVideoBtn.addEventListener("click", clearSelectedVideo);
    if (dom.analyzeVideoBtn) dom.analyzeVideoBtn.addEventListener("click", handleAnalyzeVideo);

    // Error dismiss
    if (dom.dismissErrorBtn) dom.dismissErrorBtn.addEventListener("click", hideHomeError);

    // Result actions
    if (dom.resultBackHomeBtn) dom.resultBackHomeBtn.addEventListener("click", () => switchView("home"));
    if (dom.resAnotherClaimBtn) dom.resAnotherClaimBtn.addEventListener("click", () => switchView("home"));
    if (dom.resToggleReportBtn && dom.resTechnicalDetails) {
      dom.resToggleReportBtn.addEventListener("click", () => {
        const nextOpen = !dom.resTechnicalDetails.open;
        dom.resTechnicalDetails.open = nextOpen;
        const span = dom.resToggleReportBtn.querySelector("span");
        if (span) span.textContent = nextOpen ? "Hide Full Report" : "View Full Report";
        if (nextOpen) {
          dom.resTechnicalDetails.scrollIntoView({ behavior: "smooth", block: "nearest" });
        }
      });
      dom.resTechnicalDetails.addEventListener("toggle", () => {
        const span = dom.resToggleReportBtn.querySelector("span");
        if (span) span.textContent = dom.resTechnicalDetails.open ? "Hide Full Report" : "View Full Report";
      });
    }
    if (dom.resCopySummaryBtn) dom.resCopySummaryBtn.addEventListener("click", handleCopySummary);
    if (dom.resExportJsonBtn) dom.resExportJsonBtn.addEventListener("click", handleExportJson);

    // History filters & actions
    document.querySelectorAll(".vf-filter-item").forEach((btn) => {
      btn.addEventListener("click", () => {
        const typeFilter = btn.getAttribute("data-history-type") || "all";
        state.history.type = typeFilter;
        state.history.page = 1;
        document.querySelectorAll(".vf-filter-item").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        loadHistory();
      });
    });

    let searchDebounce = null;
    if (dom.historySearchInput) {
      dom.historySearchInput.addEventListener("input", () => {
        clearTimeout(searchDebounce);
        searchDebounce = setTimeout(() => {
          state.history.q = dom.historySearchInput.value.trim();
          state.history.page = 1;
          loadHistory();
        }, 250);
      });
    }

    if (dom.historyStatusSelect) {
      dom.historyStatusSelect.addEventListener("change", () => {
        state.history.status = dom.historyStatusSelect.value;
        state.history.page = 1;
        loadHistory();
      });
    }

    if (dom.clearHistoryBtn) dom.clearHistoryBtn.addEventListener("click", handleClearHistoryClick);

    if (dom.historyListContainer) {
      dom.historyListContainer.addEventListener("click", (e) => {
        const deleteBtn = e.target.closest(".history-delete-btn");
        if (deleteBtn) {
          e.stopPropagation();
          const delId = deleteBtn.getAttribute("data-delete-id");
          if (delId) handleDeleteSingleHistory(delId);
          return;
        }
        const row = e.target.closest(".history-row");
        if (row) {
          const openId = row.getAttribute("data-open-id");
          if (openId) openSavedReport(openId);
        }
      });
    }

    if (dom.historyPagination) {
      dom.historyPagination.addEventListener("click", (e) => {
        const pageBtn = e.target.closest(".history-page-btn");
        if (!pageBtn || pageBtn.disabled) return;
        const targetPage = Number(pageBtn.getAttribute("data-page"));
        if (targetPage >= 1 && targetPage <= state.history.totalPages) {
          state.history.page = targetPage;
          loadHistory();
        }
      });
    }

    window.addEventListener("popstate", handleHashNavigation);
  }

  function cacheDom() {
    [
      "navBrandLink", "navHomeBtn", "navHistoryBtn", "navAboutBtn",
      "navHealthBtn", "navHealthDot", "navHealthLabel", "themeToggleBtn",
      "viewHome", "viewResult", "viewHistory", "viewAbout",
      "tabBtnText", "tabBtnUrl", "tabBtnImage", "tabBtnVideo", "detectedLangText",
      "panelText", "panelUrl", "panelImage", "panelVideo",
      "textClaimInput", "textCharCounter", "pasteTextBtn", "clearTextBtn", "analyzeTextBtn",
      "urlInput", "pasteUrlBtn", "clearUrlBtn", "urlValidationMsg", "urlPreviewCard", "urlPreviewTitle", "urlPreviewMeta", "urlPreviewSummary", "previewUrlBtn", "analyzeUrlBtn",
      "imageDropzone", "imageFileInput", "pasteImageBtn", "imageClaimInput", "imagePreviewCard", "imagePreviewThumb", "imagePreviewName", "imagePreviewMeta",
      "replaceImageBtn", "removeImageBtn", "elaQualitySlider", "elaQualityValue", "analyzeImageBtn",
      "videoDropzone", "videoFileInput", "videoPreviewCard", "videoPreviewName", "videoPreviewMeta", "videoClaimInput", "removeVideoBtn", "analyzeVideoBtn",
      "homeLoadingBox", "homeLoadingTitle", "homeLoadingSub", "homeErrorBox", "homeErrorMsg", "dismissErrorBtn",
      "resultBackHomeBtn", "resTypeBadge", "resTimestamp", "resVerdictIconWrap", "resVerdictIconSvg", "resVerdictLabel", "resPredictedClassBadge", "resVerdictSubtitle",
      "resConfidenceValue", "resConfidenceNote", "resSubmittedContent", "resDetectedLanguage",
      "resEvidenceInsightsRow", "resSupportingCount", "resContradictingCount", "resUnverifiedCount", "resAiExplanation", "resKeyInsightsList",
      "resUrlSection", "resUrlExternalLink", "resUrlDomain", "resUrlDate", "resUrlWords", "resUrlTitle", "resUrlSummary",
      "resImageSection", "resForensicBadge", "resImageQualityBadge", "resOrigImageImg", "resElaImageImg",
      "resAiGenCard", "resAiGenBadge", "resAiGenScore", "resAiGenMode", "resAiGenNote",
      "resReverseImgCard", "resReverseImgBadge", "resReverseImgDate", "resReverseImgHash", "resReverseImgNote", "resReverseImgList",
      "resImgDimensions", "resImgFormat", "resImgElaMean", "resImgElaMax", "resImgAnomaliesList", "resImgIndicatorsList", "resImgMetadataList", "resImgAssessment",
      "resVideoSection", "resVideoMetaBadge", "resVideoFramesGrid",
      "resFactCheckSection", "resFactCheckCount", "resFactCheckList",
      "resSourceSection", "resSourceCountBadge", "resSourcesList", "resTechnicalDetails", "resTechnicalGrid",
      "resToggleReportBtn", "resCopySummaryBtn", "resExportJsonBtn", "resAnotherClaimBtn",
      "historySearchInput", "historyStatusSelect", "clearHistoryBtn", "clearHistoryLabel",
      "historyListContainer", "historyCountSummary", "historyPagination",
      "aboutVersionBadge", "aboutComponentsGrid", "aboutTechStack",
      "serverWakeupBanner", "serverWakeupIconWrap", "serverWakeupSpinner",
      "serverWakeupTitle", "serverWakeupElapsed", "serverWakeupSubtitle",
      "serverWakeupActions", "serverWakeupRetryBtn", "serverWakeupCloseBtn",
    ].forEach((id) => {
      dom[id] = $(id);
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    cacheDom();
    bindEvents();
    updateDetectedLanguageBadge();
    refreshHealthStatus();
    handleHashNavigation();
  });
})();
