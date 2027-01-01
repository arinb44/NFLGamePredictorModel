"use strict";
const statusLine = document.querySelector("[role=status]");
const form = document.querySelector("form");
const password = document.querySelector("#password");
const start = document.querySelector("#start");
const logout = document.querySelector("#logout");
let timer;
async function call(path, data = {}) {
  const res = await fetch(path, {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(data)});
  if (!res.ok) throw res.status;
  return res.json();
}
function failed(code) {
  if (code === 401) {
    form.hidden = false;
    start.hidden = logout.hidden = true;
    statusLine.textContent = "Sign in with your private owner password. This device stays signed in for 30 days.";
  } else {
    statusLine.textContent = "Could not confirm the refresh. Check your connection and workflow status before retrying.";
    start.hidden = false;
  }
}
function monitor(run) {
  if (run.status === "completed") {
    statusLine.textContent = run.conclusion === "success" ? "Both models finished and the dashboard is updated." : "Refresh ended with " + run.conclusion + ".";
    document.querySelector("a").href += "?run=" + run.id;
    start.hidden = false;
    return;
  }
  statusLine.textContent = "Refresh " + (run.status === "queued" ? "queued." : "in progress.") + " The two models and deployment take several minutes.";
  timer = setTimeout(() => call("/status",{id:run.id}).then(monitor).catch(failed), 15000);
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
