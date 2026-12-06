import wasmModule from './generated/engine-kumo-reg.wasm';
import artifactMeta from './generated/artifact-kumo-reg.json' with { type: 'json' };
import { createHandler } from './handler.mjs';

export default createHandler({ wasmModule, artifactMeta });
