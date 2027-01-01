"use strict";
// Only encrypted records and non-exportable CryptoKeys cross the sandbox boundary.
async function record(action, value) {
  const db = await new Promise((resolve, reject) => {
    const request = indexedDB.open("NFLGamePredictorModel.refresh", 1);
    request.onupgradeneeded = () => request.result.createObjectStore("credentials");
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
  try {
    return await new Promise((resolve, reject) => {
      const tx = db.transaction("credentials", action === "get" ? "readonly" : "readwrite");
      const store = tx.objectStore("credentials");
      const request = action === "put" ? store.put(value, "dispatch") : store[action]("dispatch");
      tx.oncomplete = () => resolve(request.result);
      tx.onabort = () => reject(tx.error);
    });
  } finally {
    db.close();
  }
}

const modal = document.querySelector("#refresh");
const frame = modal.querySelector("iframe");
let ready = false, pending, generation = 0, writes = Promise.resolve();
function send(data) {
  frame.contentWindow.postMessage(data, "*");
}
async function openPanel() {
  const mode = pending;
  pending = null;
  if (mode === "forget") {
    generation++;
    try {
      await writes;
      await record("delete");
      send("forgotten");
    } catch { send("deleteFailed"); }
    return;
  }
  const current = generation;
  try {
    const saved = await record("get");
    if (modal.open && current === generation) send({action: "open", saved, generation});
  } catch { send("unavailable"); }
}
document.addEventListener("click", event => {
  const link = event.target.closest('a[href$="/NFLGamePredictorModel/refresh.html"], a[href$="/NFLGamePredictorModel/refresh.html#forget"]');
  if (!link || !event.isTrusted || window !== top) return;
  event.preventDefault();
  pending = link.hash === "#forget" ? "forget" : "open";
  modal.showModal();
  if (ready) openPanel();
  else frame.src = "./refresh.html?v=" + document.querySelector("#refresh-store").src.split("?v=")[1];
}, true);
modal.addEventListener("close", () => { pending = null; send("clear"); });
window.addEventListener("message", event => {
  if (event.source !== frame.contentWindow || event.origin !== "null") return;
  const data = event.data;
  if (data === "ready") {
    ready = true;
    if (pending) openPanel();
  }
  if (data === "close") modal.close();
  if (data === "reload") location.replace("./?updated=" + Date.now());
  if (data?.action === "save" && data.generation === generation) {
    writes = record("put", data.saved).then(() => send("saved"), () => send("saveFailed"));
  }
  if (data?.action === "invalid" && data.generation === generation) {
    writes = record("delete").catch(() => send("deleteFailed"));
  }
});
