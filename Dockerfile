# Development, build, and runtime images for audiff:
#   docker build --target dev -t audiff:dev .   (isolated dev/test toolchain)
#   docker build -t audiff .                    (minimal runtime image)

FROM rust:1-bookworm AS dev

RUN rustup component add rustfmt clippy

RUN apt-get update && apt-get install -y --no-install-recommends \
    make \
    && rm -rf /var/lib/apt/lists/*

ENV CARGO_HOME=/usr/local/cargo \
    CARGO_TARGET_DIR=/target \
    HOME=/tmp

WORKDIR /src/audiff

COPY Cargo.toml Cargo.lock ./
RUN mkdir -p src \
    && touch src/lib.rs \
    && echo "fn main() {}" > src/cli.rs \
    && cargo fetch --locked \
    && rm -rf src \
    && mkdir -p /target \
    && chmod 1777 /target /tmp \
    && chmod -R a+rwX /usr/local/cargo

CMD ["make", "TEST"]


FROM dev AS builder

COPY . .
RUN cargo build --release --offline


FROM debian:bookworm-slim AS runtime

RUN mkdir -p /out && chmod 1777 /out

COPY --from=builder /target/release/audiff /usr/local/bin/audiff

USER nobody
WORKDIR /out
ENTRYPOINT ["/usr/local/bin/audiff"]
