chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.removeAll(() => {
    chrome.contextMenus.create({id: "vihos", title: "Phân tích bằng ViHOS", contexts: ["selection"]});
  });
});
chrome.contextMenus.onClicked.addListener(async (info) => {
  if (info.menuItemId !== "vihos") return;
  const id = crypto.randomUUID();
  await chrome.storage.session.set({[id]: info.selectionText || ""});
  await chrome.tabs.create({url: chrome.runtime.getURL(`panel.html?id=${id}`)});
});
