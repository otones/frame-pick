#!/bin/sh
set -eu

# 允许两种用法：
#   docker run ... frame-pick                 -> 启动 Web UI（选视频 → 生成封面）
#   docker run ... frame-pick one --video ..  -> 命令行生成一张封面
case "${1:-serve}" in
  serve|one|list|doctor)
    exec python -m app.cli "$@"
    ;;
  -*)
    exec python -m app.cli serve "$@"
    ;;
  *)
    exec "$@"
    ;;
esac
