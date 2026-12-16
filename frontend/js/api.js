/**
 * VERIFACT AI — Centralized Backend API Client
 * Separates transport, timeouts, asset URL resolution, and typed endpoint wrappers.
 */
(function (global) {
  "use strict";

  const DEV_STATIC_PORTS = new Set(["3000", "5173", "5500", "8080", "4173"]);

  function resolveApiBase() {
    if (global.location.protocol === "file:") {
      return "http://127.0.0.1:8000";
    }
    const host = global.location.hostname;
    const isLocalHost = host === "localhost" || host === "127.0.0.1";
    if (isLocalHost && DEV_STATIC_PORTS.has(global.location.port)) {
      return "http://127.0.0.1:8000";
    }
    if (isLocalHost) {
      return "";
    }
    const configured =
      global.VERIFACT_CONFIG && typeof global.VERIFACT_CONFIG.API_BASE === "string"
        ? global.VERIFACT_CONFIG.API_BASE.trim().replace(/\/+$/, "")
        : "";
    return configured;
  }

  const API_BASE = resolveApiBase();

  function resolveAssetUrl(assetPath) {
    if (!assetPath || typeof assetPath !== "string") return "";
    const trimmed = assetPath.trim();
    if (!trimmed) return "";
    if (/^(https?:|data:|blob:)/i.test(trimmed)) {
      return trimmed;
    }
    if (trimmed.startsWith("/")) {
      return `${API_BASE}${trimmed}`;
    }
    return `${API_BASE}/${trimmed}`;
  }

  async function requestJson(path, options = {}, timeoutMs = 30000) {
    const controller = new AbortController();
    const timer = global.setTimeout(() => controller.abort(), timeoutMs);

    try {
      const response = await global.fetch(`${API_BASE}${path}`, {
        ...options,
        signal: controller.signal,
      });

      let payload = null;
      const contentType = response.headers.get("content-type") || "";
      if (contentType.includes("application/json")) {
        payload = await response.json();
      } else {
        const rawText = await response.text();
        payload = rawText ? { detail: rawText } : null;
      }

      if (!response.ok) {
        const message =
          (payload && (payload.detail || payload.message || payload.error)) ||
          `Request failed with status ${response.status}`;
        const err = new Error(message);
        err.status = response.status;
        err.payload = payload;
        throw err;
      }

      return payload;
    } catch (error) {
      if (error && error.name === "AbortError") {
        const timeoutErr = new Error("The request timed out while waiting for the verification engine.");
        timeoutErr.status = 408;
        throw timeoutErr;
      }
      throw error;
    } finally {
      global.clearTimeout(timer);
    }
  }

  const VerifactApi = {
    getApiBase() {
      return API_BASE || global.location.origin;
    },

    resolveAssetUrl,

    getHealth(timeoutMs = 20000) {
      return requestJson("/api/v1/health", { method: "GET" }, timeoutMs);
    },

    getAboutInfo() {
      return requestJson("/api/system/about", { method: "GET" }, 35000);
    },

    verifyText(text, language = "auto") {
      return requestJson(
        "/api/verify/text",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text, language }),
        },
        60000
      );
    },

    previewUrl(url, language = "auto") {
      return requestJson(
        "/api/verify/url/preview",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ url, language }),
        },
        45000
      );
    },

    verifyUrl(url, language = "auto") {
      return requestJson(
        "/api/verify/url",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ url, language }),
        },
        65000
      );
    },

    verifyImage(file, quality = 90, claimText = "") {
      const formData = new FormData();
      formData.append("file", file);
      if (claimText && String(claimText).trim()) {
        formData.append("claim_text", String(claimText).trim());
      }
      const q = Math.max(50, Math.min(98, Number(quality) || 90));
      return requestJson(
        `/api/verify/image?quality=${q}`,
        {
          method: "POST",
          body: formData,
        },
        65000
      );
    },

    verifyVideo(file, claimText = "") {
      const formData = new FormData();
      formData.append("file", file);
      if (claimText && String(claimText).trim()) {
        formData.append("claim_text", String(claimText).trim());
      }
      return requestJson(
        "/api/verify/video",
        {
          method: "POST",
          body: formData,
        },
        60000
      );
    },

    listHistory({ type = "all", status = "", q = "", page = 1, page_size = 8 } = {}) {
      const params = new URLSearchParams();
      if (type && type !== "all") params.set("type", type);
      if (status) params.set("status", status);
      if (q) params.set("q", q);
      params.set("page", String(page || 1));
      params.set("page_size", String(page_size || 8));
      return requestJson(`/api/history?${params.toString()}`, { method: "GET" }, 12000);
    },

    getHistoryDetail(verificationId) {
      return requestJson(
        `/api/history/${encodeURIComponent(verificationId)}`,
        { method: "GET" },
        12000
      );
    },

    deleteHistoryItem(verificationId) {
      return requestJson(
        `/api/history/${encodeURIComponent(verificationId)}`,
        { method: "DELETE" },
        12000
      );
    },

    clearHistory() {
      return requestJson("/api/history", { method: "DELETE" }, 12000);
    },
  };

  global.VerifactApi = VerifactApi;
})(window);
