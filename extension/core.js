function apiBase(value) {
  const url = new URL(value.trim());
  if (url.username || url.password || url.search || url.hash || url.pathname !== "/")
    throw new Error("Nhập địa chỉ gốc API, ví dụ http://127.0.0.1:8000");
  if (url.protocol !== "https:" && !(url.protocol === "http:" && ["localhost", "127.0.0.1"].includes(url.hostname)))
    throw new Error("API phải dùng HTTPS, hoặc HTTP trên localhost.");
  return url.origin;
}
// Python offsets count Unicode code points; JavaScript slice counts UTF-16 units.
function textSegments(text, spans) {
  const chars = Array.from(text), parts = [];
  let cursor = 0;
  for (const span of [...spans].sort((a, b) => a.start - b.start)) {
    const {start, end} = span;
    if (!Number.isInteger(start) || !Number.isInteger(end) || start < cursor || end <= start || end > chars.length)
      throw new Error("Vị trí cụm từ từ API không hợp lệ.");
    if (start > cursor) parts.push({text: chars.slice(cursor, start).join(""), hos: false});
    parts.push({text: chars.slice(start, end).join(""), hos: true});
    cursor = end;
  }
  parts.push({text: chars.slice(cursor).join(""), hos: false});
  return parts;
}
if (typeof module !== "undefined") module.exports = {apiBase, textSegments};
