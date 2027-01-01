const test = require("node:test");
const assert = require("node:assert/strict");
const vm = require("node:vm");
const fs = require("node:fs");

function panel(fetch) {
  const fields = {}, timers = [], messages = [], handlers = {};
  const parent = {postMessage(data) { messages.push(structuredClone(data)); }};
  const open = saved => handlers.message({source: parent, origin: "https://arinb44.github.io",
    data: {action: "open", generation: 0, saved}});
  const document = {getElementById: id => fields[id] ??= {hidden: true, value: "", focus() {}}};
  vm.runInNewContext(fs.readFileSync("app/refresh.js", "utf8"), {
    document, window: {addEventListener(name, fn) { handlers[name] = fn; }}, fetch, AbortSignal,
    parent, crypto: require("node:crypto").webcrypto, TextDecoder, TextEncoder,
    setTimeout: callback => timers.push(callback)
  });
  fields.token.value = "github_pat_test";
  return {fields, timers, messages, open};
}

test("one dispatch, no credentials on polling, reload only after deployment", async () => {
  const calls = [];
  const results = [{workflow_run_id: 42}, {status: "in_progress"}, {status: "completed", conclusion: "success"}];
  const {fields, timers} = panel(async (url, options) => {
    calls.push({url, options});
    return {ok: true, json: async () => results.shift()};
  });
  const pending = fields.start.onclick();
  assert.equal(fields.token.value, "");
  await pending;
  await fields.start.onclick();
  assert.equal(calls.length, 1);
  assert.match(calls[0].url, /workflows\/refresh.yml\/dispatches$/);
  assert.deepEqual(JSON.parse(calls[0].options.body), {ref: "main"});
  await timers.shift()();
  assert.match(calls[1].url, /runs\/42$/);
  assert.equal(calls[1].options.headers, undefined);
  assert.equal(fields.reload.hidden, true);
  await timers.shift()();
  assert.equal(fields.reload.hidden, false);
});

test("rejected token clears and allows retry", async () => {
  const {fields} = panel(async () => ({ok: false, status: 403}));
  await fields.start.onclick();
  assert.equal(fields.token.value, "");
  assert.equal(fields.entry.hidden, false);
  assert.match(fields.status.textContent, /permission/);
});

test("opt-in persists encrypted credentials, auto-dispatches once, removes revoked token", async () => {
  let calls = 0;
  const accepted = async (url, opts) => {
    calls++;
    assert.equal(opts.headers.Authorization, "Bearer github_pat_test");
    return {ok: true, json: async () => ({workflow_run_id: 123})};
  };
  const first = panel(accepted);
  await first.open();
  first.fields.remember.checked = true;
  await first.fields.start.onclick();
  const saved = first.messages.find(x => x.action === "save").saved;
  assert.equal(saved.key.extractable, false);
  assert.equal(Buffer.from(saved.ciphertext).includes("github_pat_test"), false);
  const next = panel(accepted);
  next.fields.token.value = "";
  await next.open(saved);
  await next.open(saved);
  assert.equal(calls, 2);
  const revoked = panel(async () => ({ok: false, status: 401}));
  await revoked.open(saved);
  assert.equal(revoked.messages.at(-1).action, "invalid");
  assert.equal(revoked.fields.entry.hidden, false);
});

test("forget deletes storage without sending an open command", async () => {
  const sent = [], operations = [];
  const frame = {contentWindow: {postMessage: x => sent.push(x)}};
  const modal = {querySelector: () => frame, showModal() {}, addEventListener() {}};
  const context = {document: {querySelector: () => modal, addEventListener(_, fn) {context.click = fn;}},
    window: {addEventListener(_, fn) {context.message = fn;}}};
  context.top = context.window;
  vm.runInNewContext(fs.readFileSync("app/refresh-store.js", "utf8"), context);
  context.record = async op => operations.push(op);
  context.message({origin: "null", source: frame.contentWindow, data: "ready"});
  context.click({isTrusted:true, target:{closest:()=>({hash:"#forget"})}, preventDefault() {}});
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(operations, ["delete"]);
  assert.deepEqual(sent, ["forgotten"]);
});
