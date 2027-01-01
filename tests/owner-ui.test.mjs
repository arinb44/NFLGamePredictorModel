import test from "node:test";
import assert from "node:assert/strict";
import vm from "node:vm";
import {readFileSync} from "node:fs";

async function openOwner(results) {
  const fields = {"#dashboard": new URL("https://arinb44.github.io/NFLGamePredictorModel/")};
  const calls = [], timers = [], redirects = [];
  const context = {
    document:{querySelector: key => fields[key] ??= {}},
    location:{pathname:"/launch",replace:url => redirects.push(url)},
    performance:{getEntriesByType:()=>[{type:"navigate"}]},
    setTimeout: fn => timers.push(fn),
    fetch: async path => {
      calls.push(path);
      const result = path === "/session" ? {} : results.shift();
      if (result instanceof Error) throw result;
      return Response.json(result);
    }
  };
  vm.runInNewContext(readFileSync("backend/owner.js","utf8"), context);
  await new Promise(resolve => setImmediate(resolve));
  return {calls, redirects, fields, tick: () => timers.shift()()};
}

test("waits through deployment and retries only status before returning to fresh predictions", async () => {
  const ui = await openOwner([{id:77,status:"queued"}, new Error("offline"),
    {id:77,status:"in_progress"}, {id:77,status:"completed",conclusion:"success"}]);
  await ui.tick();
  await ui.tick();
  assert.deepEqual(ui.redirects, []);
  await ui.tick();
  assert.deepEqual(ui.calls, ["/session","/run","/status","/status","/status"]);
  assert.deepEqual(ui.redirects, ["https://arinb44.github.io/NFLGamePredictorModel/?run=77"]);
});

test("failed publication stays on the owner page", async () => {
  const ui = await openOwner([{id:77,status:"queued"}, {id:77,status:"completed",conclusion:"failure"}]);
  await ui.tick();
  assert.deepEqual(ui.redirects, []);
  assert.match(ui.fields["[role=status]"].textContent,/failure/);
  assert.equal(ui.fields["#start"].hidden,false);
});
