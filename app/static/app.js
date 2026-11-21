const input = document.querySelector('#textInput');
const modelSelect = document.querySelector('#modelSelect');
const analyzeButton = document.querySelector('#analyzeButton');
const compareButton = document.querySelector('#compareButton');
const resultPanel = document.querySelector('#resultPanel');
const comparePanel = document.querySelector('#comparePanel');

const escapeHtml = (value) => value.replace(/[&<>'"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;',"'":'&#39;','"':'&quot;'}[c]));

function highlight(text, spans = []) {
  if (!spans.length) return escapeHtml(text);
  const characters = Array.from(text);
  const slice = (start, end) => characters.slice(start, end).join('');
  let html = '', cursor = 0;
  [...spans].sort((a, b) => a.start - b.start).forEach(span => {
    if (!Number.isInteger(span.start) || !Number.isInteger(span.end) || span.start < cursor || span.end <= span.start || span.end > characters.length) return;
    html += escapeHtml(slice(cursor, span.start));
    html += `<mark>${escapeHtml(slice(span.start, span.end))}</mark>`;
    cursor = span.end;
  });
  return html + escapeHtml(slice(cursor));
}

async function jsonFetch(url, options = {}) {
  const response = await fetch(url, {headers: {'Content-Type': 'application/json'}, ...options});
  const data = await response.json();
  if (!response.ok) {
    const detail = Array.isArray(data.detail) ? data.detail.map(item => item.msg).join(' · ') : data.detail;
    throw new Error(detail || 'Yêu cầu thất bại');
  }
  return data;
}

async function loadHealth() {
  try {
    const data = await jsonFetch('/api/health');
    modelSelect.innerHTML = data.available_models.map(name => `<option value="${name}">${name}</option>`).join('');
    const preferred = data.available_models.includes('visobert_context_final') ? 'visobert_context_final' : data.available_models.at(-1);
    if (preferred) modelSelect.value = preferred;
    document.querySelector('.status').classList.toggle('ready', data.ready);
    document.querySelector('#statusText').textContent = data.ready ? `${data.available_models.length} mô hình sẵn sàng` : 'Chưa có mô hình — xem README để huấn luyện';
    analyzeButton.disabled = !data.ready;
    compareButton.disabled = !data.ready;
  } catch (error) {
    document.querySelector('#statusText').textContent = error.message;
  }
}

function renderResult(data) {
  resultPanel.classList.remove('hidden');
  const verdict = document.querySelector('#verdict');
  verdict.textContent = data.sentence_label;
  verdict.className = `verdict ${data.sentence_label.toLowerCase()}`;
  document.querySelector('#highlightedText').innerHTML = highlight(data.text, data.spans);
  document.querySelector('#usedModel').textContent = data.model;
  document.querySelector('#spanCount').textContent = data.spans.length;
  document.querySelector('#latency').textContent = `${data.processing_time_ms} ms`;
  document.querySelector('#spanList').innerHTML = data.spans.length
    ? data.spans.map(span => `<span class="span-chip">${escapeHtml(span.text)} · [${span.start}, ${span.end})${span.confidence ? ` · ${Math.round(span.confidence * 100)}%` : ''}</span>`).join('')
    : '<span class="span-chip">' + (data.model.startsWith('tfidf_') ? 'TF-IDF chỉ dự đoán nhãn mức câu' : 'Chưa phát hiện cụm từ HOS') + '</span>';
  if (data.truncated) {
    const warning = document.createElement('p');
    warning.textContent = 'Chỉ phân tích phần đầu vì văn bản vượt giới hạn token.';
    document.querySelector('#spanList').append(warning);
  }
}

function checkInput() {
  if (!input.value.trim()) throw new Error('Nhập bình luận cần phân tích.');
  if (Array.from(input.value).length > 2000) throw new Error('Bình luận tối đa 2.000 ký tự.');
}

analyzeButton.addEventListener('click', async () => {
  analyzeButton.disabled = true;
  analyzeButton.textContent = 'Đang phân tích…';
  try {
    checkInput();
    const data = await jsonFetch('/api/predict', {method: 'POST', body: JSON.stringify({text: input.value, model: modelSelect.value})});
    renderResult(data);
  } catch (error) {
    resultPanel.classList.remove('hidden');
    document.querySelector('#verdict').textContent = 'Chưa có kết quả';
    for (const id of ['usedModel', 'spanCount', 'latency', 'spanList']) document.getElementById(id).textContent = '';
    document.querySelector('#highlightedText').innerHTML = `<span class="error">${escapeHtml(error.message)}</span>`;
  } finally {
    analyzeButton.disabled = false;
    analyzeButton.innerHTML = 'Phân tích <span>→</span>';
  }
});

compareButton.addEventListener('click', async () => {
  compareButton.disabled = true;
  comparePanel.classList.remove('hidden');
  try {
    checkInput();
    const data = await jsonFetch('/api/compare', {method: 'POST', body: JSON.stringify({text: input.value})});
    comparePanel.classList.remove('hidden');
    document.querySelector('#comparison').innerHTML = data.results.map(result => result.error
      ? `<div class="compare-row"><code>${result.model}</code><b>ERROR</b><span>${escapeHtml(result.error)}</span></div>`
      : `<div class="compare-row"><code>${result.model}</code><b>${result.sentence_label}</b><span>${result.spans?.length ? result.spans.map(s => escapeHtml(s.text)).join(', ') : result.model.startsWith('tfidf_') ? 'Chỉ phân loại mức câu' : 'Không phát hiện span'}${result.truncated ? ' · Chỉ phân tích phần đầu' : ''}</span></div>`
    ).join('');
  } catch (error) {
    document.querySelector('#comparison').innerHTML = `<div class="compare-row error">${escapeHtml(error.message)}</div>`;
  } finally {
    compareButton.disabled = false;
  }
});

input.addEventListener('input', () => document.querySelector('#counter').textContent = `${Array.from(input.value).length} / 2000`);
document.querySelectorAll('.example').forEach(button => button.addEventListener('click', () => {
  input.value = button.textContent.trim();
  input.dispatchEvent(new Event('input'));
  input.focus();
}));

input.dispatchEvent(new Event('input'));
loadHealth();

