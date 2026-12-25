import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import vm from "node:vm";

const memory = new Map();
const window = { LK: {} };
const context = vm.createContext({ window, document: { getElementById: () => null }, localStorage: {
  getItem: k => memory.get(k) ?? null,
  setItem: (k, v) => memory.set(k, v),
}});
function run(path) {
  vm.runInContext(readFileSync(new URL("../" + path, import.meta.url), "utf8"), context, { filename: path });
}
run("data/data.js");
context.LK_DATA = window.LK_DATA;
run("assets/model.js");
run("assets/progress.js");
const { model, progress } = window.LK;
const { anatomy, courseStats } = window.LK_DATA;
const preset = anatomy.presets.find(p => p.id === "qwen30b");
const gpu = { vram: 80, bf16: 100, bandwidth: 1000 };
const result = model.estimate(preset, gpu, 32768, 4, 8, .5);
assert.equal(result.kvBytesPerToken, 49152);
assert.equal(result.kvBytes, 6 * 2 ** 30);
assert.equal(result.totalBytes, preset.math.total + 7.5 * 2 ** 30);
assert.equal(result.usableBytes, 80e9);
assert.ok(Math.abs(result.decodeTok - 1e12 / (preset.math.active + result.kvBytes)) < 1e-9);
assert.equal(model.transfer(25e9, 50), .5);
assert.equal(model.transfer(1, 0), Infinity);
assert.equal(result.prefillSec, (2 * preset.math.active * 32768 + 4 * preset.layers *
  preset.q_heads * preset.head_dim * 32768 ** 2) / 1e14);
const key = "whykvc.progress.v1";
memory.set(key, JSON.stringify({ lessons: { kv: { summaryText: "保留", quizSubmitted: true, quizScore: 2 } } }));
const migrated = progress.load();
assert.equal(migrated.version, 2);
assert.equal(migrated.lessons.kv.quizScore, 2);
const stale = JSON.parse(memory.get(key));
stale.bankVersions["kv.quiz"] = "old";
memory.set(key, JSON.stringify(stale));
assert.equal(progress.lesson("kv").quizSubmitted, false);
assert.equal(progress.lesson("kv").summaryText, "保留");
assert.equal(courseStats.chapters, window.LK.chapters.order.length);
console.log("PASS model, units, migration and quiz revisions");

context.URLSearchParams = URLSearchParams;
for (const name of ["ui", "deepseek", "calc", "math", "library", "cases", "backup", "experiments"]) run("assets/" + name + ".js");
const { library, calc, backup, cases } = window.LK;
const mathEntries = window.LK_DATA.math.flatMap(g => g.items);
const related = new Set(mathEntries.map(item => library.byId.get(item.section).view));
assert.deepEqual(related, new Set(window.LK.chapters.order));
const sample = window.LK.math.distribution;
assert.equal(sample(1, 0.6)[0].prob, 1);
assert.ok(sample(2, 0.6)[1].prob > 0);
for (const t of [0.2, 1, 2]) {
  const rows = sample(t, 1);
  assert.ok(Math.abs(rows.reduce((sum, r) => sum + r.prob, 0) - 1) < 1e-12);
  assert.ok(Math.abs(rows[0].prob / rows[1].prob - Math.exp(1 / t)) < 1e-9);
}
const totalSteps = courseStats.steps + window.LK.chapters.algorithms.reduce((s, ch) => s + ch.sections.length, 0);
assert.equal(library.byHash.size, totalSteps);
assert.equal(library.byId.size, totalSteps);
for (const { view: chapter } of window.LK.chapters.all) {
  const prompts = new Set();
  for (let quizRound = 0; quizRound < 4; quizRound++) {
    const qs = progress.questions(chapter, { quizRound });
    assert.equal(new Set(qs.map(q => q.reviewStep)).size, 3);
    for (const q of qs) {
      assert.ok(library.byHash.has("#" + chapter + "/" + q.reviewStep));
      prompts.add(q.q);
    }
  }
  assert.equal(prompts.size, 4);
}
for (const f of library.formulas) assert.ok(library.byHash.has(f.href));
for (const c of cases.cases) {
  assert.ok(library.byHash.has(c.link));
  let inputs = [[]];
  for (const [, ...choices] of c.controls) inputs = inputs.flatMap(row => choices.map(v => [...row, v]));
  for (const params of inputs) {
    const [result, unit, reason] = c.run(...params);
    assert.ok(Number.isFinite(result) && unit && reason, c.name);
  }
}
assert.equal(cases.cases[4].run(400, 25, 1)[0], 25);
assert.equal(cases.cases[11].run(1, 500)[0], 50);
assert.equal(cases.cases[11].run(2, 500)[0], 550);
const bad = calc.normalize({ quant: "constructor", hostGb: "-1", batch: 9, ctx: 2234, gpu: "unknown" });
assert.equal(bad.batch, 1);
assert.equal(bad.quant, "fp8");
assert.equal(bad.ctx, 32768);
assert.equal(bad.gpu, "rtx4090");
assert.equal(bad.hostGb, 128);
assert.equal(calc.compare({ config: bad, price: 9 }).cost, null);
{
  const { deepseek: ds } = window.LK;
  const cfg = x => calc.normalize({ presetId: ds.id, ...x });
  const runDS = x => calc.compare({ config: cfg(x), price: 9 });
  assert.equal(ds.cache(8192).global, 8192 * 890);
  assert.equal(ds.cache(8192).local, 2703360);
  assert.equal(ds.cache(129).bytes - ds.cache(128).bytes, 356);
  assert.equal(ds.cache(1).local, 40 * 528);
  assert.equal(cfg({ prompt: 1048575, output: 4 }).output, 1);
  assert.equal(cfg({ mode: "pd", nodes: 1 }).nodes, 2);
  assert.equal(cfg({ mode: "other", notes: "x" }).notes, undefined);
  const base = runDS({});
  assert.equal(base.weightsBytes, 510.3e9 / 8);
  assert.equal(base.scratchBytes, 4096 * (32768 + 2048) * 2);
  assert.equal(base.required, 0);
  assert.equal(base.cost, null);
  assert.equal(base.fits, true);
  assert.equal(runDS({ cards: 4 }).fits, false);
  assert.equal(runDS({ nodes: 8 }).totalBytes, base.totalBytes);
  assert.equal(runDS({ layout: "dp", batch: 9 }).kvBytes, 2 * base.perRequest.bytes);
  assert.equal(runDS({ batch: base.capacity }).fits, true);
  assert.equal(runDS({ batch: base.capacity + 1 }).fits, false);
  const cpu = runDS({ engram: "cpu" });
  assert.equal(cpu.hostBytes, 196613849600);
  assert.equal(cpu.weightsBytes + cpu.hostBytes / 8, base.weightsBytes);
  const pd = runDS({ mode: "pd", speed: 400, ports: 2, nodes: 4 });
  assert.equal(pd.available, 80);
  assert.equal(pd.required, ds.cache(32768).bytes * 25 / 1e9);
  assert.equal(pd.weightsBytes, base.weightsBytes);
  const ep = runDS({ mode: "ep" });
  assert.equal(ep.required, 24.576);
  assert.equal(ep.weightsBytes, base.weightsBytes - 40 * 384 * 3 * 5120 * 2304 / 2 / 2 / 8);
  console.log("PASS Flash-1017 KV, Engram, GPU capacity, replicas, PD and EP");
}
{
  const config = calc.normalize({ ctx: 32832, hit: 50, turn: 64, gpu: "a100" });
  calc.restore(calc.hash(config).split("?")[1]);
  assert.deepEqual(calc.config(), config);
  const run = hit => calc.compare({ config: { ...config, hit }, price: 9 });
  const full = run(100), partial = run(50), miss = run(0);
  assert.equal(full.chat.tokens, 64);
  assert.equal(partial.chat.tokens, 16448);
  assert.equal(miss.chat.sec, miss.prefillSec);
  assert.equal(full.chat.flops, 64 * (2 * preset.math.active +
    4 * preset.layers * preset.q_heads * preset.head_dim * config.ctx));
  assert.equal(full.kvBytes, miss.kvBytes);
  assert.equal(full.decodeTok, miss.decodeTok);
  assert.equal(calc.normalize({ hit: 101, turn: 123 }).turn, 512);
  assert.equal(calc.normalize({ hit: -1 }).hit, 100);
  const legacy = JSON.parse(backup.snapshot());
  const { turn, hit, ...previous } = bad;
  legacy.progress.experiments = { A: { config: previous, price: 1 } };
  assert.deepEqual(backup.parse(JSON.stringify(legacy)).progress.experiments.A.config, bad);
  legacy.progress.experiments.A.config = { ...config, hit: 150 };
  assert.throws(() => backup.parse(JSON.stringify(legacy)));
  console.log("PASS cached prefill, share replay and legacy experiment backups");
}
const valid = backup.snapshot();
assert.ok(backup.parse(valid));
const original = JSON.parse(valid);
for (const key of Object.keys(original.progress.bankVersions)) {
  if (key.startsWith("algo-")) delete original.progress.bankVersions[key];
}
assert.equal(backup.parse(JSON.stringify(original)).progress.lessons.kv.summaryText, "保留");
const invalid = JSON.parse(valid);
invalid.progress.lessons["algo-dot"] = { thinkAnswers: { 0: 5 } };
assert.throws(() => backup.parse(JSON.stringify(invalid)));
console.log("PASS algorithm catalog, rotating questions and backup compatibility");
for (const patch of [{ version: 3 }, { pre: { score: 10, answers: {} } },
  { notebook: { bogus: "x" } }, { cases: { 1: { values: [] } } },
  { lessons: { kv: { quizSubmitted: true, quizAnswers: { 0: 99 } } } },
  { reader: { focus: true, width: 1, size: 16 } }]) {
  const parsed = JSON.parse(valid);
  Object.assign(parsed.progress, patch);
  assert.throws(() => backup.restore(JSON.stringify(parsed)));
}
assert.throws(() => backup.restore(valid.replace('{"format"', '{"__proto__":{},"format"')));
assert.equal(backup.snapshot(), valid);
const set = context.localStorage.setItem;
context.localStorage.setItem = (k, v) => {
  if (k === "whykvc.reflect.v1") throw new Error("quota");
  set(k, v);
};
assert.throws(() => backup.restore(valid.replace("保留", "替换")));
context.localStorage.setItem = set;
assert.equal(backup.snapshot(), valid);
console.log("PASS rotating quizzes, case parameter grids, share bounds, import validation and rollback");

run("assets/lab-model.js");
run("assets/lab.js");
const { labModel: lab } = window.LK;
const config = lab.defaults;
for (const patch of [{ tp: 8 }, { model: "qwen32b", ep: 2 }, { dp: 1, mode: "Mooncake PD" },
  { pp: 3 }, { input: 262144 }, { qps: -1 }, { weights: "x" }]) {
  assert.throws(() => lab.simulate({ ...config, ...patch }));
}
const base = lab.simulate(config);
assert.equal(base.cards, 2);
assert.equal(base.weights, preset.math.total);
assert.equal(base.kvBytes, 8 * (8192 + 512) * 98304);
assert.equal(base.total, base.weights + base.activations + base.runtime + base.reserved + base.kvBytes);
assert.ok(base.fits && base.throughput > 0 && base.capacity < config.qps);
assert.equal(base.cost, base.tco * 1e6 / (config.hours * 3600 * base.throughput));
assert.ok(lab.simulate({ ...config, mode: "同置" }).cache.hit < base.cache.hit);
assert.equal(lab.simulate({ ...config, device: "rtx4090" }).cost, null);
assert.equal(lab.simulate({ ...config, kv: "INT8" }).kvBytes, base.kvBytes / 2);
assert.ok(lab.simulate({ ...config, spread: 100 }).ttft > base.ttft);
assert.equal(lab.simulate({ ...config, tp: 2, ep: 2, pp: 2 }).cards, 16);
for (const device of lab.devices) for (const mode of lab.fields.mode[2]) for (const weights of lab.fields.weights[2]) {
  const r = lab.simulate({ ...config, mode, device: device.id, weights });
  for (const value of [r.ttft, r.tpot, r.capacity, r.total, r.tco]) assert.ok(Number.isFinite(value) && value >= 0);
}
console.log("PASS lab constraints, memory, throughput, cost, tiers and deployment matrix");
