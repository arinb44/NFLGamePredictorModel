const test = require("node:test");
const assert = require("node:assert/strict");
const vm = require("node:vm");
const fs = require("node:fs");

function panel(fetch) {
  const fields = {}, timers = [];
  const document = {getElementById: id => fields[id] ??= {hidden: true, value: "", focus() {}}};
  vm.runInNewContext(fs.readFileSync("app/refresh.js", "utf8"), {
    document, window: {addEventListener() {}}, fetch, AbortSignal,
    setTimeout: callback => timers.push(callback)
  });
  fields.token.value = "github_pat_test";
  return {fields, timers};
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
