import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { pathToFileURL } from "node:url";
function pooled(d) {
  const sum = (k) => d.reduce((s, r) => s + r[k], 0);
  const xx = sum("xx"),
    yy = sum("yy");
  assert(xx > 0 && yy > 0);
  const error = Math.sqrt(sum("diff") / xx),
    corr = sum("xy") / Math.sqrt(xx * yy);
  return {
    error,
    corr,
    db: 10 * Math.log10(xx / yy),
    peak: Math.max(...d.map((r) => r.peak)),
    changed: d.filter((r) => r.peak > 1e-6).length,
  };
}
export function summarize({ rows, cadence, threads, meta }) {
  assert.equal(threads, 4);
  assert.equal(cadence.length, meta.smoke ? 2 : 24);
  const ms = cadence.map((r) => r.roundTripMs).sort((a, b) => a - b);
  const sum = ms.reduce((a, b) => a + b, 0);
  const q = (p) => ms[Math.ceil(ms.length * p) - 1];
  const out = {
    timing: {
      n: ms.length,
      mean: sum / ms.length,
      p50: q(0.5),
      p95: q(0.95),
      sum,
      rtf: sum / (ms.length * 8),
      reencoded50: cadence.filter((r) => r.frames === 50).length,
    },
  };
  for (const [i, c] of cadence.entries()) {
    assert.equal(c.sourceStart, cadence[0].sourceStart + 128 * i);
    assert.equal(c.sourceStart, c.base + 32000 - 1920 - 128);
    assert(c.energy > 0 && c.roundTripMs > 0);
  }
  for (const mode of ["original", "noTime", "left", "both", "perBin"]) {
    const cases = rows.filter((r) => r.mode === mode);
    assert.equal(cases.length, meta.smoke ? 2 : 24);
    for (const [i, c] of cases.entries()) {
      assert.equal(c.second, 12 + 2 * Math.floor(i / 2));
      assert.equal(c.id, i % 2);
      assert.equal(
        Boolean(c.video),
        !meta.control && ["original", "both", "perBin"].includes(mode),
      );
    }
    assert.equal(cases[0].repeat.peak, 0);
    const s = (out[mode] = {});
    for (const type of ["audio", "video"]) {
      if (!cases[0][type]) continue;
      s[type] = {};
      for (const g of [16, 80, 120, 400, 800]) {
        const entry = (s[type][g] = {});
        for (const width of ["hop", "block"])
          entry[width] = pooled(cases.map((r) => r[type][g][width]));
      }
    }
    for (const id of [0, 1]) {
      const subset = cases.filter((r) => r.id === id);
      s[id] = Object.fromEntries(
        ["ref", "mix", "interferer", "original"].map((k) => [
          k,
          pooled(subset.map((r) => r[k])),
        ]),
      );
    }
  }
  return out;
}
if (
  process.argv[1] &&
  import.meta.url === pathToFileURL(process.argv[1]).href
) {
  const files = process.argv.slice(2);
  if (!files.length)
    files.push(
      ...["m5", "m5-control"].map(
        (f) => new URL("./" + f + ".json", import.meta.url),
      ),
    );
  let first;
  for (const f of files) {
    const data = JSON.parse(await readFile(f));
    const out = summarize(data);
    assert.deepEqual(out, data.summary);
    const { control, ...meta } = data.meta;
    first ??= meta;
    assert.deepEqual(meta, first);
    console.log(String(f), out.timing);
    const report = [];
    for (const [mode, s] of Object.entries(out)) {
      if (!s.audio) continue;
      const row = {
        mode,
        changed: s.audio[120].hop.changed,
        relative: s.audio[120].hop.error,
        video: s.video?.[120].hop.changed ?? "—",
        left: s[0].ref.corr,
        right: s[1].ref.corr,
      };
      if (control)
        for (const id of [0, 1]) {
          const { zero, corr, samples } = data.lagScan[mode + id];
          assert(Math.abs(zero - s[id].ref.corr) < 1e-8);
          assert(Number.isInteger(samples) && Math.abs(samples) <= 3840);
          assert(
            Math.abs(corr) >= Math.abs(zero) && Math.abs(corr) <= 1.000001,
          );
          row["lag" + id] = samples;
        }
      report.push(row);
    }
    console.table(report);
  }
}
