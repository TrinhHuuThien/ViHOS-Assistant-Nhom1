const el = (id) => document.getElementById(id);
async function request(path, body) {
  const base = apiBase(el("api").value);
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 120000);
  try {
    const response = await fetch(base + path, {
      method: body ? "POST" : "GET", signal: controller.signal,
      ...(body ? {headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)} : {})
    });
    if (!response.ok) throw new Error(`API trả mã ${response.status}. Kiểm tra server và checkpoint.`);
    return await response.json();
  } catch (error) {
    if (error.name === "AbortError") throw new Error("Quá thời gian 120 giây. Thử lại sau khi mô hình tải xong.");
    if (error instanceof TypeError) throw new Error("Không kết nối được API. Chạy scripts/run_web.ps1 hoặc kiểm tra địa chỉ máy chủ và quyền kết nối.");
    throw error;
  } finally { clearTimeout(timer); }
}
async function analyze() {
  el("result").hidden = true;
  const text = el("text").value;
  if (!text.trim() || Array.from(text).length > 2000) {
    el("status").textContent = "Chọn từ 1 đến 2.000 ký tự, ưu tiên một bình luận đầy đủ."; return;
  }
  el("analyze").disabled = true;
  el("status").textContent = "Đang phân tích… Lần đầu có thể cần tải mô hình vào bộ nhớ.";
  try {
    const health = await request("/api/health");
    const names = health.available_models || [];
    const model = names.includes("visobert_context_final") ? "visobert_context_final" : "crf_bio";
    if (!names.includes(model)) throw new Error("Chưa có mô hình định vị. Cần CRF hoặc ViSoBERT.");
    const data = await request("/api/predict", {text, model});
    if (!["CLEAN", "HOS"].includes(data.sentence_label) || !Array.isArray(data.spans)) throw new Error("API trả kết quả sai định dạng.");
    el("label").textContent = data.sentence_label === "HOS" ? "Có dấu hiệu thù ghét / xúc phạm" : "Chưa phát hiện cụm từ thù ghét / xúc phạm";
    el("score").textContent = Number.isFinite(data.max_hos_score) ? `Điểm HOS cao nhất: ${(100 * data.max_hos_score).toFixed(1)}% — không phải xác suất đúng của kết luận.` : "";
    el("highlight").replaceChildren();
    for (const part of textSegments(text, data.spans)) {
      const node = document.createElement(part.hos ? "mark" : "span");
      node.textContent = part.text;
      el("highlight").append(node);
    }
    el("warning").textContent = data.truncated ? "Đoạn này vượt giới hạn token của mô hình: phần cuối CHƯA được phân tích. Hãy chọn đoạn ngắn hơn; không coi kết luận là đánh giá toàn đoạn." : "";
    el("meta").textContent = `Mô hình: ${data.model} · ${data.processing_time_ms} ms`;
    el("result").hidden = false;
    el("status").textContent = model === "crf_bio" ? "Đã phân tích bằng CRF vì chưa có ViSoBERT cuối." : "Đã phân tích.";
  } catch (error) { el("status").textContent = error.message; }
  finally { el("analyze").disabled = false; }
}
el("analyze").addEventListener("click", analyze);
el("save").addEventListener("click", async () => {
  try {
    const base = apiBase(el("api").value);
    if (base.startsWith("https://") && !await chrome.permissions.request({origins: [base + "/*"]})) throw new Error("Bạn chưa cấp quyền kết nối máy chủ này.");
    await chrome.storage.local.set({api: base});
    el("api").value = base;
    el("status").textContent = "Đã lưu máy chủ. Nội dung phân tích sẽ được gửi đến địa chỉ này.";
  } catch (error) { el("status").textContent = error.message; }
});
el("health").addEventListener("click", async () => {
  try {
    const data = await request("/api/health");
    el("status").textContent = data.available_models?.includes("visobert_context_final") ? "API kết nối được và tìm thấy checkpoint cuối. Mô hình sẽ tải khi phân tích lần đầu." : "API kết nối được nhưng chưa có checkpoint visobert_context_final.";
  } catch (error) { el("status").textContent = error.message; }
});
(async () => {
  const settings = await chrome.storage.local.get("api");
  el("api").value = settings.api || "http://127.0.0.1:8000";
  const id = new URLSearchParams(location.search).get("id");
  if (id) {
    const selection = await chrome.storage.session.get(id);
    el("text").value = selection[id] || "";
    await chrome.storage.session.remove(id);
    if (el("text").value) await analyze();
  }
})();
