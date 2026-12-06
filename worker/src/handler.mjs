const MAX_BODY = 2 * 1024 * 1024;
const MAX_CTX_ROWS = 512;
const MAX_QRY_ROWS = 64;
const MAX_COLS = 64;
const MAX_BATCH = 16;
const DEFAULT_QUANTILES = [0.1, 0.5, 0.9];

const ALLOWED_KEYS = new Set([
  'task',
  'columns',
  'context_x',
  'context_y',
  'query_x',
  'quantiles',
  'mode',
]);

class HttpError extends Error {
  constructor(status, code, message) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

function toHex(buf) {
  return Array.from(new Uint8Array(buf), b => b.toString(16).padStart(2, '0')).join('');
}

function jsonResponse(obj, status = 200) {
  return new Response(JSON.stringify(obj), {
    status,
    headers: { 'content-type': 'application/json; charset=utf-8' },
  });
}

async function readBodyText(request) {
  const cl = request.headers.get('content-length');
  if (cl !== null && Number(cl) > MAX_BODY) {
    throw new HttpError(413, 'payload_too_large', `Body exceeds ${MAX_BODY} bytes`);
  }
  const buf = await request.arrayBuffer();
  if (buf.byteLength > MAX_BODY) {
    throw new HttpError(413, 'payload_too_large', `Body exceeds ${MAX_BODY} bytes`);
  }
  return new TextDecoder().decode(buf);
}

async function openArtifactStream(env, key) {
  if (env.ARTIFACTS && typeof env.ARTIFACTS.get === 'function') {
    const obj = await env.ARTIFACTS.get(key);
    if (!obj || !obj.body) {
      throw new HttpError(503, 'weights_unavailable', `R2 artifact missing: ${key}`);
    }
    return obj.body;
  }
  if (env.ARTIFACT_DISK && typeof env.ARTIFACT_DISK.fetch === 'function') {
    const resp = await env.ARTIFACT_DISK.fetch(`http://artifact/${key}`);
    if (!resp.ok || !resp.body) {
      throw new HttpError(503, 'weights_unavailable', `Disk artifact missing: ${key} (${resp.status})`);
    }
    return resp.body;
  }
  throw new HttpError(503, 'weights_unavailable', 'No ARTIFACTS or ARTIFACT_DISK binding configured');
}

export function createHandler({ wasmModule, artifactMeta }) {
  let instance = null;
  let readyPromise = null;

  async function ensureReady(env) {
    if (instance) return instance;
    if (!readyPromise) {
      readyPromise = (async () => {
        const t0 = performance.now();
        const inst = new WebAssembly.Instance(wasmModule, {});
        const exp = inst.exports;
        const expectedBytes = Number(exp.artifact_bytes());
        if (expectedBytes !== artifactMeta.bytes) {
          throw new HttpError(
            503,
            'weights_mismatch',
            `WASM expects ${expectedBytes} B, metadata says ${artifactMeta.bytes} B`
          );
        }
        const ptr = Number(exp.alloc_weights());
        const stream = await openArtifactStream(env, artifactMeta.key);
        const reader = stream.getReader();
        const dst = new Uint8Array(exp.memory.buffer, ptr, expectedBytes);
        let offset = 0;

        // Incremental SHA-256 via WebCrypto DigestStream when available, else subtle.digest
        let digestPromise = null;
        let digestWriter = null;
        if (typeof crypto.DigestStream === 'function') {
          const ds = new crypto.DigestStream('SHA-256');
          digestPromise = ds.digest;
          digestWriter = ds.getWriter();
        }

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          const chunk = value instanceof Uint8Array ? value : new Uint8Array(value);
          if (offset + chunk.byteLength > expectedBytes) {
            throw new HttpError(503, 'weights_corrupt', 'Artifact stream exceeds expected byte length');
          }
          // Re-acquire view in case memory grew (it won't during weight stream, but safe)
          new Uint8Array(exp.memory.buffer, ptr + offset, chunk.byteLength).set(chunk);
          if (digestWriter) {
            await digestWriter.write(chunk);
          }
          offset += chunk.byteLength;
        }
        if (offset !== expectedBytes) {
          throw new HttpError(
            503,
            'weights_corrupt',
            `Artifact truncated: got ${offset} B, expected ${expectedBytes} B`
          );
        }
        let actualHex;
        if (digestWriter) {
          await digestWriter.close();
          actualHex = toHex(await digestPromise);
        } else {
          const buf = new Uint8Array(exp.memory.buffer, ptr, expectedBytes);
          actualHex = toHex(await crypto.subtle.digest('SHA-256', buf));
        }
        if (actualHex !== artifactMeta.sha256) {
          throw new HttpError(
            503,
            'weights_corrupt',
            `Artifact SHA-256 mismatch: ${actualHex} != ${artifactMeta.sha256}`
          );
        }

        const rc = Number(exp.finish_weights());
        if (rc !== 0) {
          throw new HttpError(503, 'weights_invalid', `finish_weights() failed with code ${rc}`);
        }
        inst._coldLoadMs = performance.now() - t0;
        instance = inst;
        return inst;
      })().catch(err => {
        readyPromise = null;
        throw err;
      });
    }
    return readyPromise;
  }

  function runSinglePrediction(inst, payload, includeDiag) {
    if (!payload || typeof payload !== 'object' || Array.isArray(payload)) {
      throw new HttpError(400, 'invalid_argument', 'Request body must be a JSON object');
    }
    for (const k of Object.keys(payload)) {
      if (!ALLOWED_KEYS.has(k)) {
        throw new HttpError(400, 'invalid_argument', `Unknown field: ${k}`);
      }
    }
    const task = payload.task ?? artifactMeta.task;
    if (task !== artifactMeta.task) {
      throw new HttpError(
        400,
        'task_mismatch',
        `Worker serves task="${artifactMeta.task}", got "${task}"`
      );
    }
    const mode = payload.mode ?? 'fast';
    if (mode !== 'fast') {
      throw new HttpError(400, 'invalid_argument', `Unsupported mode="${mode}" (expected "fast")`);
    }

    const columns = payload.columns;
    const contextX = payload.context_x;
    const contextY = payload.context_y;
    const queryX = payload.query_x;

    if (!Array.isArray(columns) || columns.length < 1 || columns.length > MAX_COLS) {
      throw new HttpError(400, 'invalid_argument', `columns must have length 1..${MAX_COLS}`);
    }
    if (!Array.isArray(contextX) || contextX.length < 1 || contextX.length > MAX_CTX_ROWS) {
      throw new HttpError(400, 'invalid_argument', `context_x must have 1..${MAX_CTX_ROWS} rows`);
    }
    if (!Array.isArray(contextY) || contextY.length !== contextX.length) {
      throw new HttpError(400, 'invalid_argument', 'context_y length must match context_x');
    }
    if (!Array.isArray(queryX) || queryX.length < 1 || queryX.length > MAX_QRY_ROWS) {
      throw new HttpError(400, 'invalid_argument', `query_x must have 1..${MAX_QRY_ROWS} rows`);
    }

    const nCols = columns.length;
    const rTrain = contextX.length;
    const rQuery = queryX.length;
    const rTotal = rTrain + rQuery;

    const isCat = new Uint8Array(nCols);
    for (let c = 0; c < nCols; c++) {
      const col = columns[c];
      if (!col || typeof col !== 'object' || (col.type !== 'numerical' && col.type !== 'categorical')) {
        throw new HttpError(400, 'invalid_argument', `columns[${c}].type must be "numerical" or "categorical"`);
      }
      isCat[c] = col.type === 'categorical' ? 1 : 0;
    }

    // Build deterministic sorted category maps per categorical column (context rows only)
    const catMaps = new Array(nCols);
    for (let c = 0; c < nCols; c++) {
      if (isCat[c]) {
        const uniq = new Set();
        for (let r = 0; r < rTrain; r++) {
          const row = contextX[r];
          if (!Array.isArray(row) || row.length !== nCols) {
            throw new HttpError(400, 'invalid_argument', `context_x[${r}] length != ${nCols}`);
          }
          const v = row[c];
          if (v !== null && v !== undefined) {
            uniq.add(String(v));
          }
        }
        const sorted = Array.from(uniq).sort();
        const m = new Map();
        for (let i = 0; i < sorted.length; i++) m.set(sorted[i], i);
        catMaps[c] = m;
      }
    }

    const exp = inst.exports;
    const t0 = performance.now();

    const xPtr = Number(exp.x_buf_ptr());
    const cmPtr = Number(exp.cat_mask_ptr());
    const yPtr = Number(exp.y_buf_ptr());

    const xView = new Float64Array(exp.memory.buffer, xPtr, rTotal * nCols);
    const cmView = new Uint8Array(exp.memory.buffer, cmPtr, nCols);
    const yView = new Float64Array(exp.memory.buffer, yPtr, rTrain);
    cmView.set(isCat);

    const writeRows = (rows, rowOffset, label) => {
      for (let r = 0; r < rows.length; r++) {
        const row = rows[r];
        if (!Array.isArray(row) || row.length !== nCols) {
          throw new HttpError(400, 'invalid_argument', `${label}[${r}] length != ${nCols}`);
        }
        const base = (rowOffset + r) * nCols;
        for (let c = 0; c < nCols; c++) {
          const v = row[c];
          if (isCat[c]) {
            if (v === null || v === undefined) {
              xView[base + c] = -1.0;
            } else {
              const code = catMaps[c].get(String(v));
              xView[base + c] = code === undefined ? -1.0 : code;
            }
          } else if (v === null || v === undefined) {
            xView[base + c] = NaN;
          } else if (typeof v === 'number') {
            xView[base + c] = Number.isFinite(v) ? v : NaN;
          } else {
            throw new HttpError(400, 'invalid_argument', `Non-numeric value in numerical column ${c}`);
          }
        }
      }
    };
    writeRows(contextX, 0, 'context_x');
    writeRows(queryX, rTrain, 'query_x');

    if (artifactMeta.task === 'classification') {
      // Sort distinct context labels lexicographically (matching sdm AlignCategories)
      const labelSet = new Set();
      for (let r = 0; r < rTrain; r++) {
        const v = contextY[r];
        if (v === null || v === undefined || (typeof v === 'number' && !Number.isFinite(v))) {
          throw new HttpError(400, 'invalid_argument', `Invalid context_y[${r}]`);
        }
        labelSet.add(String(v));
      }
      const sortedStr = Array.from(labelSet).sort();
      const nClasses = sortedStr.length;
      if (nClasses < 2 || nClasses > 10) {
        throw new HttpError(400, 'invalid_argument', `Classification requires 2..10 classes, got ${nClasses}`);
      }
      const labelToIdx = new Map();
      for (let i = 0; i < nClasses; i++) labelToIdx.set(sortedStr[i], i);
      for (let r = 0; r < rTrain; r++) {
        yView[r] = labelToIdx.get(String(contextY[r]));
      }
      const rc = Number(exp.predict(rTrain, rQuery, nCols, nClasses));
      if (rc !== 0) {
        throw new HttpError(rc <= -10 ? 400 : 500, 'inference_failed', `predict() failed with code ${rc}`);
      }
      const outPtr = Number(exp.out_buf_ptr());
      const outView = new Float32Array(exp.memory.buffer, outPtr, rQuery * nClasses);
      const probabilities = new Array(rQuery);
      for (let q = 0; q < rQuery; q++) {
        const row = new Array(nClasses);
        for (let c = 0; c < nClasses; c++) {
          row[c] = outView[q * nClasses + c];
        }
        probabilities[q] = row;
      }
      // Preserve numeric class labels when all inputs were integers
      const allInts = contextY.every(v => typeof v === 'number' && Number.isInteger(v));
      const classes = allInts ? sortedStr.map(Number) : sortedStr;
      const res = {
        classes,
        probabilities,
        timing_ms: Number((performance.now() - t0).toFixed(3)),
      };
      if (includeDiag) {
        res.peak_linear_bytes = Number(exp.peak_linear_bytes());
        res.cold_load_ms = Number((inst._coldLoadMs ?? 0).toFixed(2));
      }
      return res;
    } else {
      const quantiles = payload.quantiles ?? DEFAULT_QUANTILES;
      if (!Array.isArray(quantiles) || quantiles.length < 1 || quantiles.length > 999) {
        throw new HttpError(400, 'invalid_argument', 'quantiles must be an array of 1..999 numbers in (0, 1)');
      }
      const qIndices = new Int32Array(quantiles.length);
      for (let i = 0; i < quantiles.length; i++) {
        const q = quantiles[i];
        if (typeof q !== 'number' || !Number.isFinite(q) || q <= 0 || q >= 1) {
          throw new HttpError(400, 'invalid_argument', `Invalid quantile: ${q}`);
        }
        const idx = Math.min(998, Math.max(0, Math.round(q * 1000) - 1));
        qIndices[i] = idx;
      }
      for (let r = 0; r < rTrain; r++) {
        const v = contextY[r];
        if (typeof v !== 'number' || !Number.isFinite(v)) {
          throw new HttpError(400, 'invalid_argument', `context_y[${r}] must be a finite number`);
        }
        yView[r] = v;
      }
      const rc = Number(exp.predict(rTrain, rQuery, nCols, 0));
      if (rc !== 0) {
        throw new HttpError(rc <= -10 ? 400 : 500, 'inference_failed', `predict() failed with code ${rc}`);
      }
      const outPtr = Number(exp.out_buf_ptr());
      const outView = new Float32Array(exp.memory.buffer, outPtr, rQuery * 999);
      const values = new Array(rQuery);
      for (let q = 0; q < rQuery; q++) {
        const row = new Array(quantiles.length);
        for (let k = 0; k < quantiles.length; k++) {
          row[k] = outView[q * 999 + qIndices[k]];
        }
        values[q] = row;
      }
      const res = {
        quantiles,
        values,
        timing_ms: Number((performance.now() - t0).toFixed(3)),
      };
      if (includeDiag) {
        res.peak_linear_bytes = Number(exp.peak_linear_bytes());
        res.cold_load_ms = Number((inst._coldLoadMs ?? 0).toFixed(2));
      }
      return res;
    }
  }

  return {
    async fetch(request, env) {
      try {
        const url = new URL(request.url);
        if (request.method === 'GET' && (url.pathname === '/health' || url.pathname === '/healthz')) {
          // 0 B WASM allocated on /health
          return jsonResponse({
            ok: true,
            format: artifactMeta.format,
            variant: artifactMeta.variant,
            task: artifactMeta.task,
            ready: instance !== null,
          });
        }
        if (request.method === 'POST' && url.pathname === '/predict') {
          const text = await readBodyText(request);
          let payload;
          try {
            payload = JSON.parse(text);
          } catch {
            throw new HttpError(400, 'invalid_json', 'Malformed JSON body');
          }
          const inst = await ensureReady(env);
          const diag = env.LOCAL_DIAGNOSTICS === '1';
          return jsonResponse(runSinglePrediction(inst, payload, diag));
        }
        if (request.method === 'POST' && url.pathname === '/predict:batch') {
          const text = await readBodyText(request);
          let body;
          try {
            body = JSON.parse(text);
          } catch {
            throw new HttpError(400, 'invalid_json', 'Malformed JSON body');
          }
          if (!body || !Array.isArray(body.requests) || body.requests.length < 1 || body.requests.length > MAX_BATCH) {
            throw new HttpError(400, 'invalid_argument', `requests must be an array of 1..${MAX_BATCH} items`);
          }
          const inst = await ensureReady(env);
          const diag = env.LOCAL_DIAGNOSTICS === '1';
          const results = body.requests.map(req => runSinglePrediction(inst, req, diag));
          return jsonResponse({ results });
        }
        return jsonResponse({ error: 'not_found', message: `${request.method} ${url.pathname}` }, 404);
      } catch (err) {
        if (err instanceof HttpError) {
          return jsonResponse({ error: err.code, message: err.message }, err.status);
        }
        return jsonResponse({ error: 'internal_error', message: String(err?.message ?? err) }, 500);
      }
    },
  };
}
