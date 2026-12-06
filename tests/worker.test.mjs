import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createHandler } from '../worker/src/handler.mjs';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');

function loadFixture(variant) {
  const wasmBytes = readFileSync(resolve(ROOT, `worker/generated/engine-kumo-${variant}.wasm`));
  const wasmModule = new WebAssembly.Module(wasmBytes);
  const artifactMeta = JSON.parse(
    readFileSync(resolve(ROOT, `worker/generated/artifact-kumo-${variant}.json`), 'utf8')
  );
  const binBytes = readFileSync(resolve(ROOT, `.cache/artifacts/${artifactMeta.key}`));
  return { wasmModule, artifactMeta, binBytes };
}

function makeMockEnv(artifactMeta, binBytes) {
  return {
    LOCAL_DIAGNOSTICS: '1',
    ARTIFACTS: {
      async get(key) {
        if (key !== artifactMeta.key) return null;
        return {
          body: new ReadableStream({
            start(controller) {
              const chunk = 128 * 1024;
              for (let off = 0; off < binBytes.byteLength; off += chunk) {
                controller.enqueue(binBytes.subarray(off, Math.min(off + chunk, binBytes.byteLength)));
              }
              controller.close();
            },
          }),
        };
      },
    },
  };
}

test('health probe allocates 0 B WASM and missing weights return 503 with zero fallback', async () => {
  const { wasmModule, artifactMeta } = loadFixture('clf');
  const handler = createHandler({ wasmModule, artifactMeta });

  const hRes = await handler.fetch(new Request('http://local/health'), {});
  assert.equal(hRes.status, 200);
  const hJson = await hRes.json();
  assert.equal(hJson.ok, true);
  assert.equal(hJson.ready, false);

  const pRes = await handler.fetch(
    new Request('http://local/predict', {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({
        task: 'classification',
        columns: [{ name: 'x', type: 'numerical' }],
        context_x: [[1.0], [2.0]],
        context_y: [0, 1],
        query_x: [[1.5]],
      }),
    }),
    {}
  );
  assert.equal(pRes.status, 503);
  const pJson = await pRes.json();
  assert.equal(pJson.error, 'weights_unavailable');
});

test('clf /predict, /predict:batch, validation 400s, and flat memory', async () => {
  const { wasmModule, artifactMeta, binBytes } = loadFixture('clf');
  const handler = createHandler({ wasmModule, artifactMeta });
  const env = makeMockEnv(artifactMeta, binBytes);

  const validPayload = {
    task: 'classification',
    columns: [
      { name: 'files_changed', type: 'numerical' },
      { name: 'actor_kind', type: 'categorical' },
    ],
    context_x: [
      [12, 'agent'],
      [3, 'human'],
      [45, 'agent'],
      [2, 'human'],
      [30, 'agent'],
      [5, 'human'],
    ],
    context_y: [0, 1, 0, 1, 0, 1],
    query_x: [
      [48, 'agent'],
      [1, 'unseen_actor'],
    ],
    mode: 'fast',
  };

  const r1 = await handler.fetch(
    new Request('http://local/predict', {
      method: 'POST',
      body: JSON.stringify(validPayload),
    }),
    env
  );
  assert.equal(r1.status, 200);
  const j1 = await r1.json();
  assert.deepEqual(j1.classes, [0, 1]);
  assert.equal(j1.probabilities.length, 2);
  for (const row of j1.probabilities) {
    assert.equal(row.length, 2);
    const sum = row[0] + row[1];
    assert.ok(Math.abs(sum - 1.0) < 1e-4, `probs must sum to 1, got ${sum}`);
  }
  const mem1 = j1.peak_linear_bytes;
  assert.ok(mem1 > 0 && mem1 <= 80 * 1024 * 1024, `peak RAM ${mem1} out of bounds`);

  // Batch endpoint
  const rb = await handler.fetch(
    new Request('http://local/predict:batch', {
      method: 'POST',
      body: JSON.stringify({ requests: [validPayload, validPayload] }),
    }),
    env
  );
  assert.equal(rb.status, 200);
  const jb = await rb.json();
  assert.equal(jb.results.length, 2);
  assert.deepEqual(jb.results[0].probabilities, j1.probabilities);
  assert.equal(jb.results[1].peak_linear_bytes, mem1);

  // Unknown field -> 400
  const bad = await handler.fetch(
    new Request('http://local/predict', {
      method: 'POST',
      body: JSON.stringify({ ...validPayload, extra_field: true }),
    }),
    env
  );
  assert.equal(bad.status, 400);
});

test('reg /predict returns non-crossing quantiles and rejects invalid quantiles', async () => {
  const { wasmModule, artifactMeta, binBytes } = loadFixture('reg');
  const handler = createHandler({ wasmModule, artifactMeta });
  const env = makeMockEnv(artifactMeta, binBytes);

  const payload = {
    task: 'regression',
    columns: [
      { name: 'lines', type: 'numerical' },
      { name: 'repo', type: 'categorical' },
    ],
    context_x: [
      [10, 'a'],
      [20, 'b'],
      [40, 'a'],
      [80, 'b'],
      [160, 'a'],
      [320, 'b'],
    ],
    context_y: [12.0, 25.0, 48.0, 95.0, 180.0, 350.0],
    query_x: [[100, 'a']],
    quantiles: [0.1, 0.5, 0.9],
  };

  const r = await handler.fetch(
    new Request('http://local/predict', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
    env
  );
  assert.equal(r.status, 200);
  const j = await r.json();
  assert.deepEqual(j.quantiles, [0.1, 0.5, 0.9]);
  assert.equal(j.values.length, 1);
  const [q10, q50, q90] = j.values[0];
  assert.ok(Number.isFinite(q10) && Number.isFinite(q50) && Number.isFinite(q90));
  assert.ok(q10 <= q50 && q50 <= q90, `quantiles crossed: ${j.values[0]}`);

  const badQ = await handler.fetch(
    new Request('http://local/predict', {
      method: 'POST',
      body: JSON.stringify({ ...payload, quantiles: [0.0, 0.5] }),
    }),
    env
  );
  assert.equal(badQ.status, 400);
});
