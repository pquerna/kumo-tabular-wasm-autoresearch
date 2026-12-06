using Workerd = import "/workerd/workerd.capnp";

const config :Workerd.Config = (
  services = [
    (name = "kumo-tabular-reg", worker = (
      compatibilityDate = "2026-12-01",
      modules = [
        (name = "index-reg.mjs", esModule = embed "worker/src/index-reg.mjs"),
        (name = "handler.mjs", esModule = embed "worker/src/handler.mjs"),
        (name = "generated/engine-kumo-reg.wasm", wasm = embed "worker/generated/engine-kumo-reg.wasm"),
        (name = "generated/artifact-kumo-reg.json", json = embed "worker/generated/artifact-kumo-reg.json"),
      ],
      bindings = [
        (name = "ARTIFACT_DISK", service = "artifact"),
        (name = "LOCAL_DIAGNOSTICS", text = "1"),
      ],
    )),
    (name = "artifact", disk = (path = ".cache/artifacts", writable = false)),
  ],
  sockets = [(name = "http", address = "127.0.0.1:8788", http = (), service = "kumo-tabular-reg")],
);
