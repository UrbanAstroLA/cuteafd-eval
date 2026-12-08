#!/usr/bin/env bash
# Build and test the harness offline in the CuteAFD dev image (cargo 1.98.1, no network).
# Usage: ./run.sh test | ./run.sh replay < in.jsonl > out.jsonl
H=$(cd "$(dirname "$0")" && pwd)
case "$1" in
  test) docker run --rm --network none -v "$H:/w" -w /w -e CARGO_TARGET_DIR=/w/target --user "$(id -u):$(id -g)" -e HOME=<tmp> --entrypoint cargo cuteafd-coordinator-dev:latest test --release --offline ;;
  replay) docker run --rm -i --network none -v "$H:/w" -w /w -e CARGO_TARGET_DIR=/w/target --user "$(id -u):$(id -g)" -e HOME=<tmp> --entrypoint /w/target/release/replay cuteafd-coordinator-dev:latest ;;
  build) docker run --rm --network none -v "$H:/w" -w /w -e CARGO_TARGET_DIR=/w/target --user "$(id -u):$(id -g)" -e HOME=<tmp> --entrypoint cargo cuteafd-coordinator-dev:latest build --release --offline ;;
  *) echo "usage: run.sh test|build|replay" >&2; exit 2 ;;
esac
