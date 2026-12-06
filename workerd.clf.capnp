using Workerd = import "/workerd/workerd.capnp";

const config :Workerd.Config = (
  services = [
    (name = "kumo-tabular-clf", worker = (
      compatibilityDate = "2026-12-01",
      modules = [
        (name = "index-clf.mjs", esModule = embed "worker/src/index-clf.mjs"),
        (name = "handler.mjs", esModule = embed "worker/src/handler.mjs"),
        (name = "generated/engine-kumo-clf.wasm", wasm = embed "worker/generated/engine-kumo-clf.wasm"),
        (name = "generated/artifact-kumo-clf.json", json = embed "worker/generated/artifact-kumo-clf.json"),
      ],
      bindings = [
        (name = "ARTIFACT_DISK", service = "artifact"),
        (name = "LOCAL_DIAGNOSTICS", text = "1"),
      ],
    )),
    (name = "artifact", disk = (path = ".cache/artifacts", writable = false)),
  ],
  sockets = [(name = "http", address = "127.0.0.1:8787", http = (), service = "kumo-tabular-clf")],
);
