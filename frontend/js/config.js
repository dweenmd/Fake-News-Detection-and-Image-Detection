/**
 * Runtime deployment configuration for VeriFact AI frontend.
 * When hosting `frontend/` separately (e.g. on Vercel), set API_BASE to your
 * deployed backend URL without a trailing slash, e.g.:
 *   API_BASE: "https://yourname-verifact-ai.hf.space"
 * Leave empty ("") when served directly from the FastAPI backend (/ui) or locally.
 */
window.VERIFACT_CONFIG = window.VERIFACT_CONFIG || {
  API_BASE: "https://verifact-ai-backend-sl84.onrender.com",
};
