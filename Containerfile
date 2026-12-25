# syntax=docker/dockerfile:1.7

# =============================================================================
# Stage 1: Builder — compile the Rust binary for the target architecture
# =============================================================================
# Docker Hub has not yet published rust:1.101.0-slim-trixie (Rust 1.101.0 was
# released 2026-12-24; official image tags lag the rustup release by a few
# days). Base on the latest published slim-trixie image and install the exact
# toolchain via rustup (rustup is present in the official rust image). Once
# rust:1.101.0-slim-trixie appears on Docker Hub, switch back to it and drop
# the rustup lines below.
FROM rust:1.100.1-slim-trixie AS builder

RUN rustup toolchain install 1.101.0 --profile minimal \
    && rustup default 1.101.0

# Build dependencies:
#   build-essential  → cc/ld for openssl-sys and the `cc` crate
#   pkg-config       → openssl-sys discovery
#   libssl-dev       → native-tls / openssl-sys
#   curl             → download vec0.so for the target arch
# Note: no libsqlite3-dev — `rusqlite` is built with `features = ["bundled"]`,
# which compiles SQLite from source and statically links it.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        pkg-config \
        libssl-dev \
        curl \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# -----------------------------------------------------------------------------
# Dependency cache layer
# -----------------------------------------------------------------------------
# Compile a dummy binary first so the dependency graph is built and cached
# in a layer that only invalidates when Cargo.{toml,lock} change.
COPY Cargo.toml Cargo.lock ./
RUN mkdir -p src \
    && echo 'fn main() {}' > src/main.rs \
    && cargo build --release --locked

# Real source. .dockerignore keeps target/, .git/, env, and *.db out of the
# build context, so this layer is small.
COPY . .

# -----------------------------------------------------------------------------
# Real build — CRITICAL: cargo clean -p first
# -----------------------------------------------------------------------------
# Do NOT just run `cargo build` here. The `COPY . .` above preserves the
# source files' mtimes from actions/checkout (~T+0s). The dummy binary
# built in the previous layer has an mtime from a few minutes into the
# build (~T+11min). Cargo's freshness check sees the source as *older*
# than the binary and skips rebuild — this layer would `cp
# target/release/rag-server-mcp` and ship the dummy `fn main() {}`
# binary, which silently ignores `--help` and `--version` (exit 0, no
# output).
#
# `cargo clean -p rag-server-mcp` removes only the local crate's binary
# and fingerprint, leaving the dependency cache (`target/release/deps/`,
# `target/release/build/`) intact. The subsequent `cargo build` recompiles
# just the local crate: ~30s native, ~2min under QEMU for arm64.
#
# Regression guard: if the binary at target/release/rag-server-mcp is
# suspiciously small (~300 KB), the fix didn't apply and the dummy
# shipped. The real binary with all deps linked is ~8–10 MB.
# Force cargo to rebuild the local crate.
#
# The `COPY . .` above preserves source mtimes from actions/checkout
# (~T+0s). The dummy binary built in the previous layer has mtime from
# ~T+11min. Cargo's freshness check sees source as older than the binary
# and skips rebuild — without forcing, this layer just cp'd the dummy
# `fn main() {}` binary.
#
# Two independent mechanisms, both needed:
#
#   1. `cargo clean --release -p` — the `--release` flag is CRITICAL.
#      Plain `cargo clean -p <pkg>` cleans the *dev* profile only. Our
#      build is release, so a plain clean is a no-op that leaves the
#      dummy binary and release fingerprint untouched.
#
#   2. `find src -name '*.rs' -exec touch {} +` — updates all source
#      mtimes to "now", making source strictly newer than the dummy
#      binary. Cargo invalidates the fingerprint and rebuilds regardless
#      of any profile-clean quirk.
#
# Belt-and-braces: if (1) somehow fails, (2) still forces the rebuild.
RUN cargo clean --release -p rag-server-mcp \
    && find src -name '*.rs' -exec touch {} + \
    && cargo build --release --locked \
    && cp target/release/rag-server-mcp /usr/local/bin/rag-server-mcp \
    && ls -lh /usr/local/bin/rag-server-mcp

# -----------------------------------------------------------------------------
# Download sqlite-vec loadable extension for the target architecture
# -----------------------------------------------------------------------------
# Since v2.6.0 the extension comes from the photostructure/sqlite-vec fork
# (v2.1.1), not upstream asg017. The fork publishes a single npm tarball
# containing every platform's vec0.so under package/dist/<platform>/.
#
# TARGETARCH is injected by BuildKit (amd64 / arm64) and maps to the fork's
# platform subdirectory names (linux-x64 / linux-arm64). Runtime base is
# Debian Trixie (glibc), so the non-musl variants are correct.
#
# Keep SQLITE_VEC_VERSION in sync with the CI preflight step in
# .github/workflows/ci-cd.yml.
ARG SQLITE_VEC_VERSION=2.1.1
ARG TARGETARCH
RUN set -eux; \
    case "${TARGETARCH}" in \
        amd64) vec_subdir="linux-x64"   ;; \
        arm64) vec_subdir="linux-arm64" ;; \
        *) echo "Unsupported TARGETARCH: ${TARGETARCH}" >&2; exit 1 ;; \
    esac; \
    mkdir -p /tmp/vec0 /out/resources/extensions; \
    curl -fsSL -o /tmp/sqlite-vec.tgz \
        "https://registry.npmjs.org/@photostructure/sqlite-vec/-/sqlite-vec-${SQLITE_VEC_VERSION}.tgz"; \
    tar -xzf /tmp/sqlite-vec.tgz -C /tmp/vec0; \
    cp "/tmp/vec0/package/dist/${vec_subdir}/vec0.so" /out/resources/extensions/vec0.so; \
    test -f /out/resources/extensions/vec0.so; \
    rm -rf /tmp/vec0 /tmp/sqlite-vec.tgz; \
    cp /usr/local/bin/rag-server-mcp /out/rag-server-mcp

# =============================================================================
# Stage 2: Runtime — minimal Debian Trixie image
# =============================================================================
FROM debian:trixie-slim AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        libssl3t64 \
    && rm -rf /var/lib/apt/lists/*

# Non-root user via `useradd` (from `passwd`, Priority: required — always
# present). `adduser` is NOT in debian:trixie-slim: Debian dropped it from
# the slim base in the Bookworm→Trixie transition.
RUN useradd --create-home --home-dir /home/raguser \
        --shell /usr/sbin/nologin --comment "" raguser

# Layout:
#   /usr/local/bin/rag-server-mcp
#   /usr/local/share/rag-server/resources/tokenizer.json
#   /usr/local/share/rag-server/resources/extensions/vec0.so
COPY --from=builder /out/rag-server-mcp                  /usr/local/bin/rag-server-mcp
COPY resources/tokenizer.json                             /usr/local/share/rag-server/resources/tokenizer.json
COPY --from=builder /out/resources/extensions/vec0.so     /usr/local/share/rag-server/resources/extensions/vec0.so

RUN chmod +x /usr/local/bin/rag-server-mcp \
    && chown -R raguser:raguser /usr/local/share/rag-server

# Since v2.4.2 the binary resolves resources from $RAG_RESOURCES_DIR first.
# Same code path as an installed binary — no special-casing.
ENV RAG_RESOURCES_DIR=/usr/local/share/rag-server/resources

USER raguser
WORKDIR /home/raguser

STOPSIGNAL SIGTERM

ENTRYPOINT ["/usr/local/bin/rag-server-mcp"]
CMD ["--help"]
