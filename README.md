# `ns-nesting-wasm` — Nadeem Sons CNC Laser Nesting Engine

Standalone Rust WebAssembly (`wasm32-unknown-unknown`) fixed-point integer 2D true-shape nesting kernel, multi-engine solver (`grid`, `lshape`, `nfp`), cooperative time-sliced metaheuristic optimizer (`optimizer`), and independent geometry verifier matching the frozen `NestRequestV1` / `NestResponseV1` contract in `src/workers/nesting/nestingContract.ts`.

## Local 3-Step Build

Prerequisites: [Rust](https://rustup.rs/) (`stable`) and [`wasm-pack`](https://rustwasm.github.io/wasm-pack/installer/).

```bash
# 1. Add the WebAssembly compilation target (one-time)
rustup target add wasm32-unknown-unknown

# 2. Run the full native unit test suite (exact grid, L-shape, hole-in-part, optimizer)
cargo test --release

# 3. Compile the release WebAssembly bundle into pkg/
wasm-pack build --target web --release --out-dir pkg
```

*(Optional size optimization if Binaryen is installed: `wasm-opt -Oz -o pkg/ns_nesting_wasm_bg.wasm pkg/ns_nesting_wasm_bg.wasm`.)*

## Installing `pkg/` Into the ERP Repository

Copy the generated files from `pkg/` (`ns_nesting_wasm.js`, `ns_nesting_wasm_bg.wasm`, `ns_nesting_wasm.d.ts`, `package.json`) into:

```text
src/wasm/nesting_pkg/
```

## Automated GitHub Actions Build

When `rust-nesting-engine/` is pushed to its own GitHub repository, `.github/workflows/build-wasm.yml` automatically:

1. Installs Rust `stable`, `wasm32-unknown-unknown`, and `wasm-pack`.
2. Runs `cargo test --release`.
3. Builds `pkg/` via `wasm-pack build --target web --release --out-dir pkg` (and runs `wasm-opt -Oz` when available).
4. Uploads `pkg/` as a downloadable workflow artifact named **`ns-nesting-wasm-pkg`**.

Download and unzip `ns-nesting-wasm-pkg` directly into `src/wasm/nesting_pkg/` inside the ERP repository.

## Cooperative WASM API (`NestSession`)

```ts
import init, { NestSession, verify_layout_json } from '@/wasm/nesting_pkg/ns_nesting_wasm';

await init();

// Runs Stage 1 deterministic baselines immediately & caches NFP geometry in WASM memory
const session = new NestSession(JSON.stringify(requestV1));

let response = JSON.parse(session.get_best());
while (!response.done) {
  // Cooperatively optimize in 35 ms slices without blocking the worker loop
  response = JSON.parse(session.step(35));
}

session.free();
```
