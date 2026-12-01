# Thomas AI

Thomas AI is a Rust gateway and browser interface for local MLX inference and configured hosted model endpoints on Apple Silicon. It exposes OpenAI-compatible chat and model routes and optional local file and shell tools.

## Requirements

- macOS on Apple Silicon
- Rust toolchain
- Python 3.10+ and MLX-LM for local inference
- NVIDIA API key only when using the configured NVIDIA endpoint

## Quick start

```sh
cargo run --release -- serve
open http://127.0.0.1:8788
```

The gateway binds to loopback by default. Check `/health` and `/api/status` for service and backend status. The API key is read from the macOS Keychain or `NVIDIA_API_KEY`; do not commit credentials.

## Architecture and limitations

The Rust process serves the web UI and OpenAI-compatible API, routes requests to configured backends, and can invoke local tools. Hosted model availability and free-tier terms are controlled by the provider and may change. Local MLX inference requires a working MLX-LM environment. The optional EXO/RDMA path is an integration point and requires a separately configured cluster. Local tools run with the permissions of the current user; keep the gateway on trusted loopback access.

## Development and validation

```sh
cargo fmt --all -- --check
cargo check --all-targets
cargo test
```

## License

MIT. See [LICENSE](LICENSE).
