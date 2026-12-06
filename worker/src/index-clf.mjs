import wasmModule from './generated/engine-kumo-clf.wasm';
import artifactMeta from './generated/artifact-kumo-clf.json' with { type: 'json' };
import { createHandler } from './handler.mjs';

export default createHandler({ wasmModule, artifactMeta });
