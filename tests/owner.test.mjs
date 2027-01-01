import test from "node:test";
import assert from "node:assert/strict";
import {ownerService} from "../backend/server.mjs";
const origin = "https://owner.example";
const password = "x".repeat(48);
const env = {OWNER_PASSWORD:password, REFRESH_TOKEN:"github_pat_dummy", RENDER_EXTERNAL_URL:origin};

test("only signed-in owner can start the fixed workflow, and sign-out clears the session", async t => {
  const calls = [];
  const server = ownerService(env, async (url,opts) => {
    calls.push({url,opts});
    return Response.json(opts.method === "POST" ? {workflow_run_id:123} : {status:"in_progress"});
  });
  await new Promise(resolve => server.listen(0,"127.0.0.1",resolve));
  t.after(() => server.close());
  const post = (path, body={}, cookie="", source=origin) => fetch("http://127.0.0.1:"+server.address().port+path,
    {method:"POST",headers:{origin:source,cookie,"content-type":"application/json"},body:JSON.stringify(body)});
  assert.equal((await post("/run")).status,401);
  assert.equal((await post("/login",{password:"incorrect"})).status,401);
  const login = await post("/login",{password});
  const header = login.headers.get("set-cookie");
  assert.match(header,/Secure; HttpOnly; SameSite=Strict/);
  assert(!header.includes(env.REFRESH_TOKEN));
  const cookie = header.split(";")[0];
  assert.equal((await post("/run",{},cookie,"https://arinb44.github.io")).status,403);
  assert.equal(calls.length,0);
  const run = await post("/run",{},cookie);
  assert.deepEqual(await run.json(),{id:123,status:"queued"});
  assert.match(calls[0].url,/workflows\/refresh.yml\/dispatches$/);
  assert.equal(calls[0].opts.body,'{"ref":"main"}');
  await post("/run",{},cookie);
  assert.equal(calls.filter(c=>c.opts.method==="POST").length,1);
  assert.match((await post("/logout",{},cookie)).headers.get("set-cookie"),/Max-Age=0/);
});

test("direct launch links open the manual page and dashboard submissions keep one-click mode", async t => {
  const server = ownerService(env, async () => assert.fail("Unexpected dispatch"));
  await new Promise(resolve => server.listen(0,"127.0.0.1",resolve));
  t.after(() => server.close());
  const base = "http://127.0.0.1:" + server.address().port;
  for (const options of [{}, {method:"POST"}, {method:"POST",headers:{origin:"null"}}]) {
    const page = await fetch(base + "/launch", options);
    assert.equal(page.url, base + "/");
    assert.equal(page.status, 200);
    assert.match(await page.text(), /Owner password/);
  }
  const launch = await fetch(base + "/launch", {method:"POST",headers:{origin:"https://arinb44.github.io"}});
  assert.equal(launch.redirected, false);
  assert.match(await launch.text(), /Owner password/);
});

test("reports actionable dispatch failures without forwarding upstream bodies", async t => {
  let code;
  const server = ownerService(env, async () => new Response(code === 204 ? null : "private upstream body", {status:code}));
  await new Promise(resolve => server.listen(0,"127.0.0.1",resolve));
  t.after(() => server.close());
  const headers = {origin,"content-type":"application/json"};
  const post = (path, body={}) => fetch("http://127.0.0.1:"+server.address().port+path,
    {method:"POST",headers,body:JSON.stringify(body)});
  headers.cookie = (await post("/login",{password})).headers.get("set-cookie").split(";")[0];
  for (const [status,reason] of [[401,"credentials"],[403,"permissions"],[404,"repository"],[204,"accepted"]]) {
    code = status;
    assert.deepEqual(await (await post("/run")).json(), {reason});
  }
});

test("maps actual workflow job steps to progress stages", async () => {
  const {refreshStage} = await import("../backend/server.mjs");
  const job = {name:"refresh",status:"in_progress",started_at:"setup",steps:[]};
  assert.equal(refreshStage([]),null);
  assert.equal(refreshStage([job]).index,0);
  job.steps.push({name:"Refresh nflverse data and run the win model",started_at:"win"});
  assert.equal(refreshStage([job]).index,1);
  const sim = {name:"Run 10,000 drive simulations per matchup",started_at:"sim"};
  job.steps.push(sim);
  assert.equal(refreshStage([job]).index,2);
  Object.assign(sim,{completed_at:"upload",conclusion:"success"});
  assert.equal(refreshStage([job]).index,3);
  job.conclusion = "success";
  assert.equal(refreshStage([job,{name:"deploy / deploy",started_at:"publish",status:"in_progress"}]).index,4);
});
