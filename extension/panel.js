const el = (id) => document.getElementById(id);

function currentMinScore() {
  return clampThreshold(el("ytMinScore").value, 0.7);
}

function updateSliderLabel() {
  const score = currentMinScore();
  el("ytMinScoreValue").textContent = `${score.toFixed(2)} (${Math.round(score * 100)}%)`;
}

async function checkHealth(base) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 15000);
  try {
    const response = await fetch(`${base}/api/health`, {signal: controller.signal});
    if (!response.ok) throw new Error(`API trả mã ${response.status}. Kiểm tra server và checkpoint.`);
    return await response.json();
  } catch (error) {
    if (error.name === "AbortError") throw new Error("Quá thời gian 15 giây khi kết nối API.");
    if (error instanceof TypeError) {
      throw new Error("Không kết nối được API. Hãy chạy backend FastAPI hoặc kiểm tra địa chỉ máy chủ.");
    }
    throw error;
  } finally {
    clearTimeout(timer);
  }
}

el("ytMinScore").addEventListener("input", updateSliderLabel);

el("ytMinScore").addEventListener("change", async () => {
  const score = currentMinScore();
  await chrome.storage.local.set({ytHighThreshold: score});
  el("status").textContent = `Đã đặt ngưỡng cảnh báo YouTube là ${score.toFixed(2)}.`;
});

el("ytAutoFilter").addEventListener("change", async (event) => {
  await chrome.storage.local.set({ytAutoFilter: event.target.checked});
  el("status").textContent = event.target.checked
    ? "Đã bật tự động phát hiện bình luận trên YouTube."
    : "Đã tắt tự động phát hiện bình luận trên YouTube.";
});

el("save").addEventListener("click", async () => {
  try {
    const base = apiBase(el("api").value);
    if (base.startsWith("https://") && !await chrome.permissions.request({origins: [base + "/*"]})) {
      throw new Error("Bạn chưa cấp quyền kết nối máy chủ này.");
    }
    await chrome.storage.local.set({api: base});
    el("api").value = base;
    el("status").textContent = "Đã lưu máy chủ. Bình luận YouTube sẽ được gửi đến địa chỉ này.";
  } catch (error) {
    el("status").textContent = error.message;
  }
});

el("health").addEventListener("click", async () => {
  try {
    const base = apiBase(el("api").value);
    const data = await checkHealth(base);
    el("status").textContent = data.available_models?.includes("visobert_context_final")
      ? "API kết nối được và tìm thấy checkpoint visobert_context_final."
      : "API kết nối được nhưng chưa có checkpoint visobert_context_final.";
  } catch (error) {
    el("status").textContent = error.message;
  }
});

(async () => {
  const settings = await chrome.storage.local.get({
    api: "http://127.0.0.1:8000",
    ytAutoFilter: true,
    ytHighThreshold: null,
    ytBlurThreshold: 0.7
  });
  el("api").value = settings.api || "http://127.0.0.1:8000";
  el("ytAutoFilter").checked = Boolean(settings.ytAutoFilter);
  el("ytMinScore").value = String(clampThreshold(settings.ytHighThreshold ?? settings.ytBlurThreshold, 0.7));
  updateSliderLabel();
})();
