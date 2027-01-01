"use strict";
const statusLine = document.querySelector("[role=status]");
const form = document.querySelector("form");
const password = document.querySelector("#password");
const start = document.querySelector("#start");
const logout = document.querySelector("#logout");
let timer, ticker;
// Mean seconds from successful runs 53063210805 and 53074186456, including deployment queue.
const durations = [29, 40, 67, 18, 32];
const total = durations.reduce((a,b) => a+b);
const progress = document.querySelector("#progress");
const bar = document.querySelector("#bar");
const eta = document.querySelector("#eta");
const percent = document.querySelector("#percent");
const stages = Array.from(document.querySelectorAll("#progress li"));

function showProgress(run) {
  clearInterval(ticker);
  progress.hidden = false;
  const index = run.stage?.index ?? -1;
  stages.forEach((step, i) => {
    step.dataset.state = i < index ? "done" : i === index ? "current" : "pending";
    if (i === index) step.setAttribute("aria-current","step");
    else step.removeAttribute("aria-current");
  });
  if (index < 0) {
    bar.value = 0;
    percent.textContent = run.status === "queued" ? "Queued" : "Starting";
    eta.textContent = "About 3 min once started";
    return;
  }
  const before = durations.slice(0,index).reduce((a,b) => a+b,0);
  const duration = durations[index];
  const received = Date.now();
  function draw() {
    const seconds = run.stage.elapsed + (Date.now() - received)/1000;
    // Never advance to the next stage based on the clock alone.
    const estimated = before + Math.min(seconds, duration * 0.95);
    bar.value = Math.min(99, Math.floor(estimated * 100 / total));
    percent.textContent = "≈ " + bar.value + "%";
    const remaining = Math.ceil(total - before - Math.min(duration, seconds));
    const minutes = Math.floor(remaining / 60);
    const time = (minutes ? minutes + "m " : "") + remaining % 60 + "s";
    eta.textContent = seconds >= duration ? "Taking longer than usual" : "About " + time + " to reload";
  }
  draw();
  ticker = setInterval(draw,1000);
}
function stopProgress() {
  clearInterval(ticker);
  progress.hidden = true;
}
async function call(path, data = {}) {
  const res = await fetch(path, {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(data)});
  if (!res.ok) {
    const error = await res.json().catch(() => ({}));
    throw error.reason || res.status;
  }
  return res.json();
}
function failed(code) {
  stopProgress();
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
    stopProgress();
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
  showProgress(run);
  const current = stages[run.stage?.index];
  const message = current ? ["Preparing data and models", "Refreshing NFL data and running the win model",
    "Running the Monte Carlo drive simulator", "Uploading predictions", "Publishing the dashboard"][run.stage.index]
    : run.status === "queued" ? "Waiting for a runner" : "Checking the current step";
  statusLine.textContent = message + ". Keep this tab open for automatic reload.";
  poll(run.id, 0);
}
function poll(id, failures) {
  timer = setTimeout(async () => {
    try {
      const result = await call("/status", {id});
      if (!logout.hidden) monitor(result);
    } catch (err) {
      if (logout.hidden) return;
      stopProgress();
      if (err === 401) return failed(err);
      if (failures >= 4 || typeof err === "string" && !["upstream", "unavailable"].includes(err)) {
        statusLine.textContent = "Run " + id + " started. Check GitHub Actions for its latest status.";
        return;
      }
      statusLine.textContent = "Run " + id + " started. Reconnecting to check progress…";
      poll(id, failures + 1);
    }
  }, failures ? 15000 : 6000);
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
  stopProgress();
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
