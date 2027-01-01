import {createServer} from "node:http";
import {createHmac, randomBytes, timingSafeEqual} from "node:crypto";
import {readFileSync} from "node:fs";
import {pathToFileURL} from "node:url";

const dashboard = "https://arinb44.github.io";
const api = "https://api.github.com/repos/arinb44/NFLGamePredictorModel/actions";
const lifetime = 30 * 86400;
const cookie = "__Host-fourth_owner";
const html = readFileSync(new URL("owner.html", import.meta.url));
const script = readFileSync(new URL("owner.js", import.meta.url));

// Step names come from refresh.yml. A completed refresh still has a Pages job to run.
export function refreshStage(jobs) {
  const refresh = jobs.find(job => job.name === "refresh");
  if (!refresh || refresh.status === "queued") return null;
  const steps = refresh.steps || [];
  const win = steps.find(step => step.name.includes("win model"));
  const sim = steps.find(step => step.name.includes("drive simulations"));
  const deploy = jobs.find(job => job.name.startsWith("deploy"));
  if (deploy?.started_at && deploy.status !== "queued" && refresh.conclusion === "success")
    return {index:4, since:deploy.started_at};
  if (sim?.completed_at && sim.conclusion === "success")
    return {index:3, since:sim.completed_at};
  if (sim?.started_at) return {index:2, since:sim.started_at};
  if (win?.started_at) return {index:1, since:win.started_at};
  return {index:0, since:refresh.started_at};
}

export function ownerService(env, request = fetch) {
  const password = env.OWNER_PASSWORD;
  const token = env.REFRESH_TOKEN?.trim();
  const origin = env.RENDER_EXTERNAL_URL?.replace(/\/$/, "");
  const issues = [];
  if (!(password?.length >= 32)) issues.push("OWNER_PASSWORD must contain at least 32 characters");
  if (!token?.startsWith("github_pat_")) issues.push("REFRESH_TOKEN must be a fine-grained GitHub token");
  if (!origin?.startsWith("https://")) issues.push("RENDER_EXTERNAL_URL must be an HTTPS origin");
  const configured = issues.length === 0;
  if (!configured) console.error("Owner configuration:", issues.join(", "));
  const sign = value => createHmac("sha256", password).update(value).digest("hex");
  const same = (a,b) => a.length === b.length && timingSafeEqual(Buffer.from(a),Buffer.from(b));
  function signedIn(req) {
    const raw = (req.headers.cookie || "").split(/; */).find(v => v.startsWith(cookie + "="));
    const match = raw?.slice(cookie.length + 1).match(/^(\d{13}:[a-f0-9]{32})\.([a-f0-9]{64})$/);
    return match && Number(match[1].split(":")[0]) > Date.now() && same(sign("session:"+match[1]),match[2]);
  }

  let active = null, starting = false;
  async function github(path, start=false) {
    const url = path === "/user" ? "https://api.github.com/user" : api + path;
    const response = await request(url, {
      method: start ? "POST" : "GET", redirect: "error", signal: AbortSignal.timeout(15000),
      headers: {"User-Agent":"Fourth-and-Why", Authorization: "Bearer " + token, "X-GitHub-Api-Version":"2026-03-10",
        Accept:"application/vnd.github+json", "Content-Type":"application/json"},
      body: start ? JSON.stringify({ref:"main"}) : undefined
    });
    if (!response.ok) {
      const limited = response.status === 429 || response.headers.get("x-ratelimit-remaining") === "0";
      // Map known responses to safe labels. Never forward or log GitHub response bodies.
      let denied = "permissions";
      if (response.status === 403 && !limited) {
        const {message} = await response.json().catch(() => ({}));
        if (/resource not accessible by (personal access token|integration)/i.test(message)) denied = "token_access";
        else if (/SAML|IP allow list|organization policy/i.test(message)) denied = "policy";
      }
      const code = limited ? "rate_limit" : ({
        401:"credentials", 403:denied, 404:"repository", 422:"workflow"
      }[response.status] || "upstream");
      throw Object.assign(new Error("GitHub request failed"), {reason:code, http:response.status});
    }
    if (response.status === 204) throw Object.assign(new Error("Missing run ID"),{reason:"accepted"});

    return response.json();
  }
  // Verify authentication and read access without dispatching a workflow or logging credentials.
  if (configured && env === process.env) {
    (async () => {
      for (const path of ["/user", "/workflows/refresh.yml"]) {
        try {
          await github(path);
          console.info("Refresh check", path, "OK");
        } catch (err) {
          console.error("Refresh check", path, err.http || "network", err.reason || "unavailable");
          break;
        }
      }
    })();
  }
  async function status(id) {
    const run = await github("/runs/" + id);
    if (run.status === "completed" && active === id) active = null;
    const result = {id, status:run.status, conclusion:run.conclusion};
    if (run.status === "in_progress") {
      // Missing step details must never interrupt completion polling.
      try {
        const {jobs} = await github("/runs/" + id + "/jobs");
        const stage = refreshStage(jobs);
        if (stage) result.stage = {index:stage.index,
          elapsed: Math.max(0, (Date.now() - Date.parse(stage.since)) / 1000) || 0};
      } catch { /* Retry on the next poll. */ }
    }
    return result;
  }

  return createServer(async (req,res) => {
    res.setHeader("Cache-Control","no-store");
    res.setHeader("X-Content-Type-Options","nosniff");
    res.setHeader("Referrer-Policy","same-origin");
    res.setHeader("Content-Security-Policy","default-src 'none'; script-src 'self'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'");
    const reply = (code, body, type="application/json") => {
      res.writeHead(code,{"Content-Type":type});
      res.end(typeof body === "string" || Buffer.isBuffer(body) ? body : JSON.stringify(body));
    };
    const page = () => reply(200,html,"text/html; charset=utf-8");
    if (req.url === "/health") return reply(200,{configured:!!configured});
    if (!configured) return reply(503,
      '<!doctype html><meta name="viewport" content="width=device-width,initial-scale=1">' +
      '<title>Refresh predictions</title><body style="background:#14110f;color:#f1e9dc;font:18px system-ui;margin:10%">' +
      '<h1>Refresh setup incomplete</h1><p>The private service is waiting for its Render settings.</p>' +
      '<a style="color:#e3a83c" href="https://github.com/arinb44/NFLGamePredictorModel/actions/workflows/refresh.yml">Run via GitHub Actions</a>',
      "text/html; charset=utf-8");
    const path = req.url.split("?")[0];
    if (req.method === "GET" && path === "/") return page();
    if (req.method === "GET" && path === "/owner.js") return reply(200,script,"text/javascript");
    // Only dashboard form submissions may reach the auto-start page.
    // Ordinary links and browsers that omit Origin get the manual owner page.
    if (path === "/launch" && req.method === "POST" && req.headers.origin === dashboard) return page();
    if (path === "/launch" || req.headers["sec-fetch-mode"] === "navigate") {
      res.writeHead(303, {Location:"/"});
      return res.end();
    }
    if (req.method !== "POST" || req.headers.origin !== origin || req.headers["content-type"] !== "application/json")
      return reply(403,{});
    try {
      let raw = "";
      req.setEncoding("utf8");
      for await (const chunk of req) {
        raw += chunk;
        if (raw.length > 2048) return reply(413,{});
      }
      let data;
      try { data = JSON.parse(raw); } catch { return reply(400,{}); }
      const set = (value,age) => res.setHeader("Set-Cookie",cookie+"="+value+"; Secure; HttpOnly; SameSite=Strict; Path=/; Max-Age="+age);
      if (req.url === "/login") {
        if (typeof data?.password !== "string" || !same(sign("login:"+data.password),sign("login:"+password)))
          return reply(401,{});
        const id = (Date.now()+lifetime*1000)+":"+randomBytes(16).toString("hex");
        set(id+"."+sign("session:"+id), lifetime);
        return reply(200,{});
      }
      if (req.url === "/logout") { set("",0); return reply(200,{}); }
      if (!signedIn(req)) return reply(401,{});
      if (req.url === "/session") return reply(200,{});
      if (req.url === "/status" && Number.isSafeInteger(data?.id)) return reply(200,await status(data.id));
      if (req.url !== "/run") return reply(404,{});
      if (starting) return reply(409,{});
      starting = true;
      try {
        if (active) {
          const running = await status(active);
          if (active) return reply(200,running);
        }
        const result = await github("/workflows/refresh.yml/dispatches",true);
        if (!Number.isSafeInteger(result.workflow_run_id)) throw Object.assign(new Error("No run ID"),{reason:"accepted"});
        active = result.workflow_run_id;
        return reply(200,{id:active,status:"queued"});
      } finally { starting = false; }
    } catch (err) {
      console.error("Refresh request", path === "/run" ? "dispatch" : "status", err.http || "unknown", err.reason || "unavailable");
      return reply(502,{reason:err.reason || "unavailable"});
    }
  });
}
if (import.meta.url === pathToFileURL(process.argv[1]).href)
  ownerService(process.env).listen(Number(process.env.PORT || 10000),"0.0.0.0");
