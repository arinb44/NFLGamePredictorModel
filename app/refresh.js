"use strict";
const api = "https://api.github.com/repos/arinb44/NFLGamePredictorModel/actions";
const get = id => document.getElementById(id);
const token = get("token");
const statusLine = get("status");
let runId, polls, busy = false;
function notify(action) {
  if (parent !== window) parent.postMessage(action, "https://arinb44.github.io");
  else location.replace("./?updated=" + Date.now());
}
get("close").onclick = () => { token.value = ""; notify("close"); };
get("reload").onclick = () => notify("reload");
window.addEventListener("message", event => {
  if (event.source !== parent) return;
  if (event.data === "clear") token.value = "";
  if (event.data === "focus") token.focus();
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
  get("entry").hidden = true;
  statusLine.textContent = "Starting the refresh…";
  try {
    const request = fetch(api + "/workflows/refresh.yml/dispatches", {
      method: "POST", credentials: "omit", redirect: "error", signal: AbortSignal.timeout(20000),
      headers: {
        "Authorization": "Bearer " + token.value.trim(),
        "X-GitHub-Api-Version": "2026-03-10",
        "Accept": "application/vnd.github+json",
        "Content-Type": "application/json"
      },
      body: JSON.stringify({ref: "main"})
    });
    token.value = "";
    const response = await request;
    if (!response.ok) {
      statusLine.textContent = [401,403,404].includes(response.status)
        ? "Check token expiry, repository access and Actions write permission."
        : "GitHub rejected the request (" + response.status + "). Try again later.";
      busy = false;
      get("entry").hidden = false;
      return;
    }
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
};
