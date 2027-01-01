# Multi-stage build for Rust + YOLO11n ONNX Runtime (Fly.io)
FROM rust:1.92-bookworm AS builder

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    pkg-config \
    libssl-dev \
    ca-certificates \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Download pre-exported YOLO11n ONNX model (expected input [1,3,640,640], output [1,84,8400])
RUN mkdir -p /app/models \
    && curl -fsSL -o /app/models/yolo11n.onnx \
       "https://huggingface.co/aaurelions/yolo11n.onnx/resolve/main/yolo11n.onnx" \
    && test "$(stat -c%s /app/models/yolo11n.onnx)" -gt 5000000 \
    && ls -lh /app/models/yolo11n.onnx

# Cache Cargo dependencies first
COPY Cargo.toml ./
RUN mkdir -p src && printf 'fn main() {}\n' > src/main.rs
RUN cargo build --release && rm -rf src

# Build actual service
COPY src ./src
RUN touch src/main.rs && cargo build --release

# Collect any dynamically linked libonnxruntime shared libraries (if present)
RUN mkdir -p /app/lib \
    && find /app/target/release -maxdepth 2 -name 'libonnxruntime*.so*' -exec cp -a {} /app/lib/ \; || true

FROM debian:bookworm-slim AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    libstdc++6 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=builder /app/target/release/fly-cam-ai /app/fly-cam-ai
COPY --from=builder /app/lib /app/lib
COPY --from=builder /app/models/yolo11n.onnx /app/models/yolo11n.onnx

ENV LD_LIBRARY_PATH=/app/lib \
    PORT=8080 \
    MODEL_PATH=/app/models/yolo11n.onnx \
    RUST_LOG=info

EXPOSE 8080

CMD ["/app/fly-cam-ai"]
