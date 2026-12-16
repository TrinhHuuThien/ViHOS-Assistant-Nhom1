let cachedHealth = {base: "", model: "", expiresAt: 0};

async function fetchJson(url, body, timeoutMs = 120000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(url, {
      method: body ? "POST" : "GET",
      signal: controller.signal,
      ...(body ? {headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)} : {})
    });
    if (!response.ok) {
      const errBody = await response.json().catch(() => null);
      throw new Error(errBody?.detail || `API trả mã ${response.status}.`);
    }
    return await response.json();
  } finally {
    clearTimeout(timer);
  }
}

async function pickModel(base) {
  const now = Date.now();
  if (cachedHealth.base === base && cachedHealth.model && now < cachedHealth.expiresAt) {
    return cachedHealth.model;
  }
  const health = await fetchJson(`${base}/api/health`, null, 10000);
  const names = Array.isArray(health.available_models) ? health.available_models : [];
  const model = names.includes("visobert_context_final")
    ? "visobert_context_final"
    : (names.includes("crf_bio") ? "crf_bio" : "");
  if (!model) throw new Error("Chưa có mô hình định vị (ViSoBERT hoặc CRF).");
  cachedHealth = {base, model, expiresAt: now + 15000};
  return model;
}

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (message?.type !== "VIHOS_PREDICT_BATCH") return false;
  (async () => {
    try {
      const texts = Array.isArray(message.texts) ? message.texts : [];
      if (!texts.length || texts.length > 32) {
        throw new Error("Số lượng bình luận mỗi lô phải từ 1 đến 32.");
      }
      const settings = await chrome.storage.local.get("api");
      const base = settings.api || "http://127.0.0.1:8000";
      const model = message.model && message.model !== "auto" ? message.model : await pickModel(base);
      const data = await fetchJson(`${base}/api/predict-batch`, {texts, model});
      sendResponse({ok: true, data});
    } catch (error) {
      cachedHealth.expiresAt = 0;
      const reason = error?.name === "AbortError"
        ? "Quá thời gian kết nối API ViHOS."
        : (error?.message || "Lỗi không xác định khi gọi API.");
      sendResponse({ok: false, error: reason});
    }
  })();
  return true;
});
