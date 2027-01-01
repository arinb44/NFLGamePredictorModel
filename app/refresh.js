"use strict";
const api = "https://api.github.com/repos/arinb44/NFLGamePredictorModel/actions";
const get = id => document.getElementById(id);
const token = get("token");
const statusLine = get("status");
let runId, polls, busy = false, generation;
const storage = get("storage");
const remember = get("remember");
const host = "https://arinb44.github.io";

async function encrypt(value) {
  const key = await crypto.subtle.generateKey({name: "AES-GCM", length: 256}, false, ["encrypt", "decrypt"]);
  const iv = crypto.getRandomValues(new Uint8Array(12));
  const ciphertext = await crypto.subtle.encrypt({name: "AES-GCM", iv}, key, new TextEncoder().encode(value));
  return {key, iv, ciphertext};
}
function notify(action) {
  if (parent !== window) parent.postMessage(action, "https://arinb44.github.io");
  else location.replace("./?updated=" + Date.now());
}
get("close").onclick = () => { token.value = ""; notify("close"); };
get("reload").onclick = () => notify("reload");
window.addEventListener("message", async event => {
  if (event.source !== parent || event.origin !== host) return;
  const data = event.data;
  if (data === "clear") {
    token.value = "";
    remember.checked = false;
  }
  if (data === "forgotten") {
    token.value = "";
    remember.checked = false;
    storage.textContent = "Token removed from this browser. No new run started.";
    if (!busy) statusLine.textContent = "";
  }
  if (data === "saved") storage.textContent = "Token saved in this browser.";
  if (data === "saveFailed") storage.textContent = "Could not save this token. Enter it again next time.";
  if (data === "deleteFailed") storage.textContent = "Could not delete the token. Clear site data or revoke it on GitHub.";
  if (data === "unavailable") {
    remember.disabled = true;
    storage.textContent = "Browser storage is unavailable. Use a token for this run only.";
  }
  if (data?.action !== "open" || busy) return;
  generation = data.generation;
  storage.textContent = "";
  if (!data.saved) {
    token.focus();
    return;
  }
  busy = true;
  try {
    const {key, iv, ciphertext} = data.saved;
    const bytes = await crypto.subtle.decrypt({name: "AES-GCM", iv}, key, ciphertext);
    await dispatch(new TextDecoder().decode(bytes), true);
  } catch {
    busy = false;
    notify({action: "invalid", generation});
    storage.textContent = "Saved token unavailable. Enter it again.";
  }
});
window.addEventListener("keydown", event => {
  if (event.key === "Escape") get("close").click();
});

async function checkProgress() {
  get("check").hidden = true;
  try {
    const response = await fetch(api + "/runs/" + runId, {
      cache: "no-store", credentials: "omit", signal: AbortSignal.timeout(15000)
    });
    if (!response.ok) throw new Error();
    const run = await response.json();
    if (run.status === "completed") {
      if (run.conclusion === "success") {
        statusLine.textContent = "Both models finished and the dashboard was published.";
        get("reload").hidden = false;
      } else {
        statusLine.textContent = "Refresh ended with " + run.conclusion + ". Check the workflow logs before retrying.";
        busy = false;
        get("entry").hidden = false;
      }
      return;
    }
    statusLine.textContent = run.status === "in_progress"
      ? "Refresh in progress. Both models and the site deployment can take several minutes. You can close this panel and reopen it here."
      : "Your refresh is queued. Checking progress automatically…";
    if (++polls < 30) {
      setTimeout(checkProgress, 30000);
      return;
    }
  } catch {
    statusLine.textContent = "Refresh submitted. Status is temporarily unavailable.";
  }
  get("check").hidden = false;
}
get("check").onclick = checkProgress;
get("start").onclick = async () => {
  if (busy) return;
  if (!token.value.trim().startsWith("github_pat_")) {
    statusLine.textContent = "Enter a fine-grained token beginning with github_pat_.";
    token.focus();
    return;
  }
  busy = true;
  return dispatch(token.value.trim(), false);
};

async function dispatch(value, saved) {
  const persist = !saved && remember.checked && !remember.disabled;
  token.value = "";
  remember.checked = false;
  get("entry").hidden = true;
  statusLine.textContent = "Starting the refresh…";
  try {
    const request = fetch(api + "/workflows/refresh.yml/dispatches", {
      method: "POST", credentials: "omit", redirect: "error", signal: AbortSignal.timeout(20000),
      headers: {
        "Authorization": "Bearer " + value,
        "X-GitHub-Api-Version": "2026-03-10",
        "Accept": "application/vnd.github+json",
        "Content-Type": "application/json"
      },
      body: JSON.stringify({ref: "main"})
    });
    token.value = "";
    const response = await request;
    if (!response.ok) {
      if (saved && [401,403,404].includes(response.status)) notify({action: "invalid", generation});
      statusLine.textContent = [401,403,404].includes(response.status)
        ? "Check token expiry, repository access and Actions write permission."
        : "GitHub rejected the request (" + response.status + "). Try again later.";
      busy = false;
      get("entry").hidden = false;
      return;
    }
    if (persist) {
      try {
        notify({action: "save", saved: await encrypt(value), generation});
      } catch { storage.textContent = "Could not remember this token."; }
    }
    value = "";
    runId = (await response.json()).workflow_run_id;
    if (!Number.isSafeInteger(runId)) throw new Error();
    polls = 0;
    setTimeout(checkProgress, 5000);
    statusLine.textContent = "Refresh submitted. Checking progress…";
  } catch {
    statusLine.textContent = "Could not confirm the run. Check your connection and wait before retrying.";
    busy = false;
    get("entry").hidden = false;
  } finally {
    token.value = "";
  }
}

if (parent !== window) notify("ready");
else remember.disabled = true;
