import test from "node:test";
import assert from "node:assert/strict";
import vm from "node:vm";
import {readFileSync} from "node:fs";

async function openOwner(results) {
  const fields = {"#dashboard": new URL("https://arinb44.github.io/NFLGamePredictorModel/")};
  const calls = [], timers = [], redirects = [];
  const steps = ["Setup","Win model","Drive simulator","Upload","Publish"].map(textContent =>
    ({textContent,dataset:{},setAttribute(){},removeAttribute(){}}));
  const context = {
    setInterval() {}, clearInterval() {},
    document:{querySelectorAll:()=>steps, querySelector: key => fields[key] ??= {}},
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
  return {calls, redirects, fields, steps, tick: () => timers.shift()()};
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

test("shows live model, estimated time and capped progress during a slow deployment", async () => {
  const stage = (index, elapsed) => ({id:77,status:"in_progress",stage:{index,elapsed}});
  const ui = await openOwner([stage(1,15),stage(2,20),stage(4,120),{id:77,status:"completed",conclusion:"success"}]);
  assert.equal(ui.steps[1].dataset.state,"current");
  assert.match(ui.fields["#eta"].textContent,/to reload/);
  const win = ui.fields["#bar"].value;
  await ui.tick();
  assert.equal(ui.steps[1].dataset.state,"done");
  assert.equal(ui.steps[2].dataset.state,"current");
  assert.ok(ui.fields["#bar"].value > win);
  await ui.tick();
  assert.ok(ui.fields["#bar"].value < 100);
  assert.match(ui.fields["#eta"].textContent,/longer/);
  assert.deepEqual(ui.redirects,[]);
  await ui.tick();
  assert.equal(ui.redirects.length,1);
});
