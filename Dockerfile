FROM python:3.12-slim

# 国内构建可加 --build-arg APT_MIRROR=mirrors.aliyun.com
ARG APT_MIRROR=deb.debian.org
ARG PIP_INDEX_URL=

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OPENCV_VIDEOIO_PRIORITY_FFMPEG=1 \
    TZ=Asia/Shanghai

# ffmpeg: 抽帧解码；libglib2.0-0/libgl1: OpenCV 运行时依赖
# libegl1 + libgles2: MediaPipe 的 libmediapipe.so 链接了 EGL/GLESv2（即便只跑 CPU
# 也要加载，缺任一 FaceLandmarker.create_from_options 直接 OSError）
RUN if [ "$APT_MIRROR" != "deb.debian.org" ]; then \
      sed -i "s|deb.debian.org|${APT_MIRROR}|g" /etc/apt/sources.list.d/debian.sources 2>/dev/null || \
      sed -i "s|deb.debian.org|${APT_MIRROR}|g" /etc/apt/sources.list; \
    fi \
 && apt-get update \
 && apt-get install -y --no-install-recommends \
      ffmpeg libglib2.0-0 libgl1 libegl1 libgles2 tzdata \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir ${PIP_INDEX_URL:+-i $PIP_INDEX_URL} -r requirements.txt

# 打分依赖的三个推理后端必须在构建期就能起来，别等跑视频才发现缺库
RUN python -c "import onnxruntime, mediapipe, cv2; \
print('onnxruntime', onnxruntime.__version__, '| mediapipe', mediapipe.__version__, '| opencv', cv2.__version__)"

COPY app ./app
COPY config ./config
COPY models ./models
COPY scripts ./scripts
# 去掉可能的 CRLF：Windows 上 checkout 的脚本带 \r 会让 shebang 失效（exec: no such file）
RUN sed -i 's/\r$//' scripts/entrypoint.sh \
 && chmod +x scripts/entrypoint.sh \
 && useradd -u 1000 -m -s /usr/sbin/nologin appuser \
 && mkdir -p /data/in /data/out /config \
 && chown -R appuser:appuser /app /data /config

USER appuser
EXPOSE 8080
VOLUME ["/data", "/config"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=3).status==200 else 1)"

ENTRYPOINT ["/app/scripts/entrypoint.sh"]
CMD ["serve"]
