(() => {
  if (window.__vihosYoutubeLoaded) return;
  window.__vihosYoutubeLoaded = true;

  const COMMENT_SELECTOR = [
    "ytd-comment-thread-renderer #content-text",
    "ytd-comment-view-model #content-text",
    "ytcp-comment-thread #content-text",
    "ytcp-comment #content-text",
    "#comment-text"
  ].join(", ");

  const MAX_BATCH_SIZE = 12;
  const BATCH_DELAY_MS = 250;

  let enabled = true;
  let highThreshold = 0.7;
  let flushTimer = null;
  let inFlight = false;
  const queue = [];
  const queuedSet = new WeakSet();
  const scoredStore = new Map();

  const intersectionObserver = typeof IntersectionObserver !== "undefined"
    ? new IntersectionObserver((entries) => {
        if (!enabled) return;
        for (const entry of entries) {
          if (!entry.isIntersecting) continue;
          intersectionObserver.unobserve(entry.target);
          enqueueNode(entry.target);
        }
      }, {rootMargin: "350px 0px"})
    : null;

  function pruneDisconnected() {
    for (const node of scoredStore.keys()) {
      if (!node.isConnected) scoredStore.delete(node);
    }
  }

  function enqueueNode(node) {
    if (!enabled || !node || !node.isConnected) return;
    const state = node.dataset.vihosState;
    if (state === "done" || state === "queued" || queuedSet.has(node)) return;
    const text = normalizeCommentText(node.innerText || node.textContent || "", 2000);
    if (!text) {
      node.dataset.vihosState = "empty";
      return;
    }
    node.dataset.vihosState = "queued";
    queuedSet.add(node);
    queue.push({node, text});
    scheduleFlush();
  }

  function scheduleFlush() {
    if (flushTimer !== null || !queue.length) return;
    flushTimer = setTimeout(() => {
      flushTimer = null;
      void flushQueue();
    }, BATCH_DELAY_MS);
  }

  async function flushQueue() {
    if (!enabled || inFlight || !queue.length) return;
    inFlight = true;
    const batch = queue.splice(0, MAX_BATCH_SIZE);
    try {
      const response = await chrome.runtime.sendMessage({
        type: "VIHOS_PREDICT_BATCH",
        texts: batch.map((item) => item.text),
        model: "auto"
      });
      if (!response?.ok) {
        for (const item of batch) {
          if (item.node.isConnected) item.node.dataset.vihosState = "error";
        }
        return;
      }
      const results = response.data?.results || [];
      batch.forEach((item, index) => {
        if (!item.node.isConnected) return;
        const result = results[index];
        item.node.dataset.vihosState = "done";
        if (result) {
          scoredStore.set(item.node, {text: item.text, result});
          applyResult(item.node, item.text, result);
        }
      });
    } catch (_err) {
      for (const item of batch) {
        if (item.node.isConnected) item.node.dataset.vihosState = "error";
      }
    } finally {
      inFlight = false;
      if (queue.length && enabled) scheduleFlush();
    }
  }

  function removeExistingUi(node) {
    const host = node.parentElement;
    if (!host) return;
    host.querySelectorAll(":scope > .vihos-yt-bar, :scope > .vihos-yt-preview").forEach((el) => el.remove());
  }

  function buildHighlightedBox(text, spans) {
    const box = document.createElement("div");
    box.className = "vihos-yt-preview";
    box.hidden = true;
    try {
      for (const part of textSegments(text, spans || [])) {
        if (part.hos) {
          const mark = document.createElement("mark");
          mark.textContent = part.text;
          box.append(mark);
        } else {
          box.append(document.createTextNode(part.text));
        }
      }
    } catch (_err) {
      box.textContent = text;
    }
    return box;
  }

  function applyResult(node, sentText, result) {
    removeExistingUi(node);
    const severity = classifyHosSeverity(result, {highThreshold, warnThreshold: 0.3});
    if (severity === "clean") return;

    const host = node.parentElement;
    if (!host) return;

    const bar = document.createElement("div");
    bar.className = `vihos-yt-bar vihos-yt-${severity}`;

    const badge = document.createElement("span");
    badge.className = "vihos-yt-badge";
    const pct = Number.isFinite(result.max_hos_score)
      ? ` · ${(100 * result.max_hos_score).toFixed(0)}%`
      : "";
    badge.textContent = severity === "high"
      ? `ViHOS: Nghi ngờ xúc phạm${pct}`
      : `ViHOS: Cảnh báo nhẹ${pct}`;
    bar.append(badge);

    if (result.truncated) {
      const note = document.createElement("span");
      note.className = "vihos-yt-note";
      note.textContent = "(đoạn cuối bị cắt theo giới hạn 96 token)";
      bar.append(note);
    }

    const previewBox = buildHighlightedBox(sentText, result.spans);

    if (Array.isArray(result.spans) && result.spans.length > 0) {
      const spanBtn = document.createElement("button");
      spanBtn.type = "button";
      spanBtn.className = "vihos-yt-btn";
      spanBtn.textContent = "Xem cụm từ";
      spanBtn.addEventListener("click", (event) => {
        event.stopPropagation();
        previewBox.hidden = !previewBox.hidden;
        spanBtn.textContent = previewBox.hidden ? "Xem cụm từ" : "Ẩn cụm từ";
      });
      bar.append(spanBtn);
    }

    node.insertAdjacentElement("afterend", previewBox);
    node.insertAdjacentElement("afterend", bar);
  }

  function reapplyAllStored() {
    pruneDisconnected();
    for (const [node, entry] of scoredStore.entries()) {
      applyResult(node, entry.text, entry.result);
    }
  }

  function observeNode(node) {
    if (!enabled || !node || !node.isConnected) return;
    if (node.dataset.vihosState) return;
    if (intersectionObserver) {
      intersectionObserver.observe(node);
    } else {
      enqueueNode(node);
    }
  }

  function scanRoot(root = document) {
    if (!enabled || !root?.querySelectorAll) return;
    if (root instanceof Element && root.matches(COMMENT_SELECTOR)) {
      observeNode(root);
    }
    root.querySelectorAll(COMMENT_SELECTOR).forEach(observeNode);
  }

  function clearAll() {
    queue.length = 0;
    scoredStore.clear();
    document.querySelectorAll(COMMENT_SELECTOR).forEach((node) => {
      delete node.dataset.vihosState;
      removeExistingUi(node);
    });
  }

  const mutationObserver = new MutationObserver((mutations) => {
    if (!enabled) return;
    for (const mutation of mutations) {
      for (const added of mutation.addedNodes) {
        if (added instanceof Element) {
          scanRoot(added);
        }
      }
    }
  });

  async function init() {
    const settings = await chrome.storage.local.get({
      ytAutoFilter: true,
      ytHighThreshold: null,
      ytBlurThreshold: 0.7
    });
    enabled = Boolean(settings.ytAutoFilter);
    highThreshold = clampThreshold(settings.ytHighThreshold ?? settings.ytBlurThreshold, 0.7);

    if (document.body) {
      mutationObserver.observe(document.body, {childList: true, subtree: true});
    }
    if (enabled) scanRoot(document);
  }

  window.addEventListener("yt-navigate-finish", () => {
    scoredStore.clear();
    if (enabled) setTimeout(() => scanRoot(document), 400);
  });

  chrome.storage.onChanged.addListener((changes, areaName) => {
    if (areaName !== "local") return;
    if ("ytAutoFilter" in changes) {
      enabled = Boolean(changes.ytAutoFilter.newValue);
      if (!enabled) {
        clearAll();
        return;
      }
      scanRoot(document);
    }
    if ("ytHighThreshold" in changes || "ytBlurThreshold" in changes) {
      const next = "ytHighThreshold" in changes
        ? changes.ytHighThreshold.newValue
        : changes.ytBlurThreshold.newValue;
      highThreshold = clampThreshold(next, 0.7);
      if (enabled) reapplyAllStored();
    }
  });

  void init();
})();
