"use strict";
const statusLine = document.querySelector("[role=status]");
const form = document.querySelector("form");
const password = document.querySelector("#password");
const start = document.querySelector("#start");
const logout = document.querySelector("#logout");
let timer;
async function call(path, data = {}) {
  const res = await fetch(path, {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(data)});
  if (!res.ok) {
    const error = await res.json().catch(() => ({}));
    throw error.reason || res.status;
  }
  return res.json();
}
function failed(code) {
  if (code === 401) {
    form.hidden = false;
    start.hidden = logout.hidden = true;
    statusLine.textContent = "Sign in with your private owner password. This device stays signed in for 30 days.";
  } else {
    const messages = {
      credentials: "GitHub rejected the saved token. Replace REFRESH_TOKEN in Render and deploy the change.",
      token_access: "GitHub blocked this token. In its repository permissions, select NFLGamePredictorModel and set Actions to Read and write. If you replaced the token, update REFRESH_TOKEN in Render.",
      policy: "GitHub blocked this request under an access policy. Check the repository owner’s token restrictions.",
      permissions: "GitHub denied access. Check that the saved token includes NFLGamePredictorModel with Actions read and write permission.",
      repository: "GitHub could not find the workflow with this token. Check repository access and refresh.yml.",
      workflow: "GitHub rejected the workflow configuration. Check the main branch and workflow inputs.",
      rate_limit: "GitHub is rate limiting requests. Wait before trying again.",
      accepted: "GitHub accepted the request but did not return a run ID. Check Actions before retrying.",
      409: "A refresh is already starting. Wait a moment and check Actions.",
      403: "The browser blocked the owner request. Reopen the owner page and sign in again."
    };
    statusLine.textContent = messages[code] || "GitHub did not confirm the request. Check Actions before retrying.";
    start.hidden = false;
  }
}
function monitor(run) {
  if (run.status === "completed") {
    if (run.conclusion === "success") {
      const dashboard = document.querySelector("#dashboard");
      dashboard.search = "?run=" + run.id;
      statusLine.textContent = "Predictions published. Opening This Week…";
      location.replace(dashboard.href);
    } else {
      statusLine.textContent = "Refresh ended with " + run.conclusion + ". Check GitHub Actions for details.";
      start.hidden = false;
    }
    return;
  }
  statusLine.textContent = "Refresh " + (run.status === "queued" ? "queued." : "in progress.") +
    " Keep this tab open. This Week will load automatically after publication.";
  poll(run.id, 0);
}
function poll(id, failures) {
  timer = setTimeout(async () => {
    try {
      const result = await call("/status", {id});
      if (!logout.hidden) monitor(result);
    } catch (err) {
      if (logout.hidden) return;
      if (err === 401) return failed(err);
      if (failures >= 4 || typeof err === "string" && !["upstream", "unavailable"].includes(err)) {
        statusLine.textContent = "Run " + id + " started. Check GitHub Actions for its latest status.";
        return;
      }
      statusLine.textContent = "Run " + id + " started. Reconnecting to check progress…";
      poll(id, failures + 1);
    }
  }, failures ? 30000 : 15000);
}
async function run() {
  start.hidden = true;
  statusLine.textContent = "Starting both models…";
  try { monitor(await call("/run")); } catch (err) { failed(err); }
}
form.onsubmit = async event => {
  event.preventDefault();
  form.hidden = true;
  const pending = call("/login",{password:password.value});
  password.value = "";
  try { await pending; logout.hidden = false; await run(); }
  catch { form.hidden = false; statusLine.textContent = "Sign-in failed. Check the owner password."; }
};
logout.onclick = async () => {
  clearTimeout(timer);
  try { await call("/logout"); location.replace("/"); }
  catch { statusLine.textContent = "Sign-out failed. Please retry."; }
};
start.onclick = run;
call("/session").then(() => {
  logout.hidden = false;
  if (location.pathname === "/launch" && performance.getEntriesByType("navigation")[0]?.type === "navigate") return run();
  start.hidden = false;
  statusLine.textContent = "Signed in. Refresh the data and run both saved models.";
}).catch(failed);
