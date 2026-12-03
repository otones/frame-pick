# 帧选 · Frame Pick

> 一个视频 → 九张候选 → 一张封面

给演出录像挑封面，人眼要来回拖时间轴看几十遍：糊的、眨眼的、话筒挡住嘴的、脸转到一边的都得排掉。
帧选把这件事交给服务端——抽帧、人脸检测、画质打分——一次摆出 9 张能用的候选，按「能不能做封面」排序，
点哪张就是哪张，直接写回视频旁边。

界面是冷白底 + 蓝灰线条，玫粉色只留给「选中」「第一名」和主操作三处。

## 功能

- **九张候选，按可用程度排序**：人脸项占 0.92 权重（不糊 / 不遮挡 / 正对 / 睁眼 / 有笑），帧级指标只做同分排序
- **出一张显示一张**：第一张 3~5 秒摆上来，不用等整批；卡片按分数插队，已有卡片平移让位
- **轮次**：不满意点「重新生成」换一批没看过的画面，历史批次能点回去；后台预跑让换批降到 0.1~0.3 秒
- **不丢状态**：A 视频挑几张 → 切到 B → 再切回 A，候选、轮次、已选全在（问后端要，不靠前端记）
- **换目录也不丢**：切到别的目录再回来，自动接回本目录上次挑的那支；列表上标「挑 N」告诉你哪支挑过，切进没有记录的目录时右栏回到空态而不是挂着上一支
- **尺寸跟原片**：横屏出横版、竖屏出竖版、4:3 出 4:3；长边 1920，原片更小时保持原像素不放大
- **保存到视频目录**：勾选的封面按顺序写成 `视频名-1.jpg`、`视频名-2.jpg`，幂等覆盖，从不改源视频
- **设置页**：预跑开关、每轮最多看多少个时刻（9/15/24）、每个时刻取几帧（1/3/5），以及缓存记录（按目录清空 / 全部清空）
- **模型随镜像**：YuNet 人脸检测 + 遮挡二分类 ONNX + MediaPipe FaceLandmarker，`docker compose up` 后即就位

## 部署（Docker）

### 前置

- Docker Engine 24+ / Compose v2
- 可用内存 ≥ 2 GB（MediaPipe 与 ONNX Runtime 都是 CPU 推理）
- 一个存放视频的目录，**容器要能写**

### 1. 取代码

```bash
git clone https://github.com/otones/frame-pick.git
cd frame-pick
```

### 2. 写 `.env`

```bash
cp .env.example .env
```

```dotenv
# 宿主机上视频所在目录，挂到容器 /data/in
MEDIA_ROOT=/mnt/media
# 封面输出目录；设置文件、粗采样缓存也写这里
OUTPUT_DIR=/srv/frame-pick/out
TZ=Asia/Shanghai
# 宿主机端口，默认 61192；不想用这个号段就写 PORT=8080
# PORT=8080
```

### 3. 起容器

```bash
docker compose up -d --build
docker compose logs -f frame-pick     # 首次构建要装 ffmpeg 与依赖，约 3~6 分钟
```

打开 `http://<宿主机IP>:61192`（或你设的 `PORT`）。首次**必须**带 `--build`：镜像里要装 ffmpeg、OpenCV 运行时和三个模型文件。

### 挂载与端口

| compose 键 | 宿主机 | 容器 | 用途 | 权限 |
|---|---|---|---|---|
| `${MEDIA_ROOT}` | 你的素材目录 | `/data/in` | 视频浏览起点；保存封面写回视频旁边 | **读写** |
| `${OUTPUT_DIR}` | 输出目录 | `/data/out` | 封面输出默认目录、设置文件、粗采样缓存 | 读写 |
| `./config` | 仓库的 `config/` | `/config` | 可选覆盖配置，读 `/config/config.yaml` | 只读 |
| `${PORT:-61192}` | 宿主机端口 | `8080` | Web UI 与 API | — |

`/data/in` 必须可写：「保存到视频目录」会把勾选的封面写成 `视频名-1.jpg` 放到视频旁边
（代码只新增 jpg，从不改、不删源视频）。素材只能只读时就没法保存封面——这是本工具唯一的落盘方式。

容器以 **uid 1000** 运行（镜像里 `useradd -u 1000`），宿主目录要让它可写：

```bash
sudo mkdir -p /srv/frame-pick/out
sudo chown -R 1000:1000 /srv/frame-pick/out
```

### 自检

```bash
curl -s localhost:61192/healthz
# {"ok":true,"detector":"yunet","occlusion":"onnx","attrs":"mediapipe"}

docker compose exec frame-pick python -m app.cli doctor
docker compose exec frame-pick python -m app.cli list --dir /data/in
```

`healthz` 里三个字段是三个推理后端的真实装载状态。`attrs` 不是 `mediapipe` 说明 MediaPipe 没起来——
睁眼/笑容会退回关键点几何（不判闭眼，也不扣分），分数参考价值会下降。

### 素材在 NAS / SMB 上

宿主机先挂共享，再把挂载点当 `MEDIA_ROOT`：

```bash
sudo mkdir -p /mnt/media
sudo mount -t cifs //nas/Record /mnt/media \
     -o rw,username=<user>,password=<pass>,vers=3.0,iocharset=utf8,uid=1000,gid=1000
```

写进 `/etc/fstab` 可开机自动挂载。三个坑：

1. **必须 `rw`**：`ro` 挂进去点保存直接 500（`Read-only file system`）。
2. **`uid=1000,gid=1000`**：否则容器里的 appuser 写不进去。
3. **宿主机从 ro 改成 rw 后要重建容器**：bind mount 的读写标志是容器启动时带进去的，
   `docker compose up -d --force-recreate` 才会刷新。

### 国内网络构建

默认 apt / pip 源会卡十几分钟，加构建参数：

```bash
docker compose build \
  --build-arg APT_MIRROR=mirrors.aliyun.com \
  --build-arg PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/
docker compose up -d
```

### 换了挂载点之后

素材挂到 `/data` 以外（比如 `/media`），要同时放宽 `app.allow_roots`，否则网页浏览不到：

```yaml
# config/config.yaml —— 只写要改的字段，与默认值深合并
app:
  allow_roots: ["/data", "/media"]
  media_root: /media
  default_output: /media/out
```

`./config` 目录以只读方式挂到 `/config`，改完 `docker compose restart frame-pick` 即可，不用重建。

设置项落盘在 `<输出目录>/.sc-settings.json`，在 `OUTPUT_DIR` 里，容器重建不丢。

### 排错

| 现象 | 原因 | 处理 |
|---|---|---|
| 保存封面 500 `Read-only file system` | 素材是 ro 挂载，或宿主机改 rw 后没重建容器 | `docker compose up -d --force-recreate` |
| 500 `Permission denied` | 目录属主不是 uid 1000 | `chown -R 1000:1000 <目录>`；CIFS 加 `uid=1000` |
| 网页里视频列表是空的 | `MEDIA_ROOT` 挂错，或路径不在 `allow_roots` 内 | `docker compose exec frame-pick ls /data/in`，再改 `allow_roots` |
| `/healthz` 里 `attrs` 报错、属性全是 `-1` | 缺 `libegl1` / `libgles2`（自建镜像常见） | 用仓库 Dockerfile，或自行装这两个包 |
| 中文文件名读不出 | 挂载没带 `iocharset=utf8` | SMB 挂载加 `iocharset=utf8` |
| 端口冲突 | 61192 被占 | `.env` 写 `PORT=8080` 后 `up -d` |
| 出图很慢 | 4K 竖版 HEVC 解码是瓶颈 | `runtime.inner` 从 6 降到 3~4 |
| 容器被 OOM kill | 并发偏高 | 降 `inner`、降 `output.candidates`，或加内存 |
| 时间不对 | 容器时区 | `.env` 的 `TZ` |

### 升级与回滚

```bash
git pull
docker compose up -d --build
```

compose 里镜像是固定 tag（`frame-pick:3.8.1`），回滚就把 tag 改回上一个再 `up -d`。
**重建容器会清掉候选图临时目录（`/tmp`）和进程内的轮次记录**，已保存到视频目录的封面不受影响。

### 不用 Docker

```bash
python -m venv .venv
./.venv/Scripts/python.exe -m pip install -r requirements.txt    # Windows
./.venv/bin/pip install -r requirements.txt                      # macOS / Linux
python -m app.cli doctor
python -m app.cli serve --port 8080
```

本机需要 `ffmpeg` / `ffprobe` 在 `PATH` 里。素材根目录默认 `/data/in`，本机联调改 `config/default.yaml` 的
`app.media_root`，或写一份只含差异的配置用 `--config` 加载。

## 配置

三层覆盖，后者盖前者：

1. `config/default.yaml`——完整默认值，随镜像内置
2. `SC_CONFIG` 指向的文件——compose 里是 `/config/config.yaml`，只写要改的字段，深合并
3. 环境变量 `SC__SECTION__KEY`——如 `SC__RUNTIME__INNER=4`、`SC__OUTPUT__WIDTH=1280`

常改的几项：

| 键 | 默认 | 说明 |
|---|---|---|
| `app.media_root` | `/data/in` | 网页里视频浏览的起点 |
| `app.default_output` | `/data/out` | 封面输出默认目录 |
| `app.allow_roots` | `["/data"]` | 网页只允许访问这些目录下的路径 |
| `app.auth_token` | 空 | 预留项，当前版本未校验；对外暴露请用反向代理加认证 |
| `output.width` / `height` | 1920×1080 | 只当**长边基准**：两者取大者，短边按原片比例算 |
| `output.match_source` | `true` | 按原片比例出图；关掉退回固定 `width × height` |
| `output.candidates` | 9 | 一次生成几张候选（1–16） |
| `output.naming` | `{clip}.jpg` | 可用 `{clip} {event} {date} {index} {score} {width} {height} {ext}` |
| `output.zoom` | `1.0` | >1 时围绕人脸收紧构图，`1.2` 更近 |
| `sample.seed_top` | 15 | 一轮**最多看多少个时刻**（设置页可调 9/15/24），凑满张数就停 |
| `sample.refine_per_pick` | 3 | 每个时刻取几帧（设置页可调 1/3/5） |
| `sample.prefetch` | `true` | 后台预跑下一批（设置页可关） |
| `sample.cache` | `true` | 按「时刻 → 簇冠军」缓存，同一时刻第二次看零解码 |
| `runtime.inner` | 6 | 单视频内部并发解码数；6 是实测拐点（3→6 约 −10%，9 无收益） |
| `scoring.occlusion_reject` | 0.85 | 遮挡概率 ≥ 此值直接 0 分；整场握麦、话筒贴嘴的素材可放宽到 0.95 |
| `scoring.eyes_closed_reject` | 0.45 | `eyeBlink` blendshape ≥ 此值视为闭眼 |

## 使用

1. 点视频 → 主按钮变「生成 9 张」。挑过的视频在列表行末标「挑 N」，进目录时会自动接回上次那支（切到别的目录再回来也一样）
2. 生成中九格占位原地等，每看完一个时刻出一张，新卡片按分数插队；顶部细进度条给「已出 3/9 张 · 24% · 还需 00:29」
3. 点卡片 → 选为封面（可多选、可跨轮），左上角名次变成选中序号
4. 「保存到视频目录」→ 按选中顺序写回 `视频名-1.jpg`、`视频名-2.jpg`
5. 「重新生成」/ `R` → 换一批没看过的时刻；轮次胶囊（第 1 轮 / 第 2 轮…）可点回历史批次
6. `⤢` 或 `Enter` → 全屏看这张，`←` `→` 翻，`空格` 选中，`S` 保存，`Esc` 关
7. 顶栏「工单」看处理中 / 最近完成的单；「设置」进独立页面改生成参数、清缓存
8. `\` 收起左栏，给卡片让宽度

## 工作原理

### 选帧：用到哪个时刻才解哪个

| 步 | 做法 | 为什么 |
|---|---|---|
| 网格 | 只在内存里算等距时间点（纯算术，不解码） | 有网格才有「均匀铺开」和「还剩哪些没看过」 |
| 挑时刻 | 从网格均匀取 `seed_top` 个，每个加 ±17% 格宽随机偏移 | 均匀保证 9 张散在全片；偏移保证每次打开不是同一秒 |
| 单簇 | 每个时刻解**前 0.6s / 时刻本身 / 后 0.6s** 共 3 帧，1600px | 同一秒里挑最好那一瞬，眨眼/半糊会被邻帧顶掉 |
| 判废 | 整帧糊/暗/过曝直接丢；脸糊、遮挡、闭眼判 0 分 | 不让黑场和运动模糊混进候选 |
| 出图 | 簇内取最高的一张，算完一簇就回调一张 | 首屏不用等整批；以簇为单位，卡片永远不会「变脸」 |
| 补足 | 凑不满 9 张时，从没看过的时刻里均匀填隙 | 纯随机会扎堆，均匀填隙才散得开 |
| 重新生成 | 已展示时刻 ±1.8s 整段跳过 | 新一批每一帧都离已看画面 ≥ 1.2s |
| 预跑 | 第一批出满后后台把下一批解好 | 「重新生成」从 20~30 秒降到 0.1~0.3 秒 |

### 打分：五条封面标准

| # | 标准 | 实现 | 硬规则 | 权重 |
|---|---|---|---|---|
| 1 | 脸不能糊 | 按解码原尺寸算 `q = Laplacian 方差 / 灰度方差`（对比度归一化，不缩放） | `q < 0.13` → 0 分 | 0.14 |
| 2 | 遮挡越少越好 | CNN 遮挡概率 `p`，项 = `1 − p` | `p ≥ 0.85` → 0 分 | 0.24 |
| 3 | 越正对越好 | 5 点关键点：眼距 / 眼线水平 / 鼻尖偏移 / 嘴角偏移加权 | — | 0.15 |
| 4 | 眼睛要睁着 | FaceLandmarker `eyeBlinkLeft/Right` 取大者 | `≥ 0.45`（且正对度 ≥ 0.35）→ 0 分 | 0.18 |
| 5 | 有笑容得分高 | `mouthSmileLeft/Right` 均值 ÷ 0.55 | — | 0.13 |

人脸大小、构图、曝光三项只做同分排序。判 0 分的帧不会被抹平：分级仍记在 `detail.graded`，
选帧用 `(score, graded)` 两级排序，所以整场握麦的素材里「最不遮的那张」仍会排在前面。

模型或依赖缺失时**不会把帧判死**：遮挡分类器缺失则该项不惩罚；MediaPipe 缺失则笑容退回关键点几何、
不套用闭眼硬规则，并在 `/healthz` 里报出来。

## 项目结构

```
app/
  cli.py          # serve / one / list / doctor
  config.py       # YAML + 环境变量 + 命令行覆盖，权重归一化
  ffmpeg_io.py    # ffprobe、单帧定位解码、采样时间点计算
  imgio.py        # Unicode 安全读写（cv2 在中文路径下会失败）
  detector.py     # YuNet 人脸检测 + 5 关键点，两脸框 IoU 的几何遮挡判据
  occlusion.py    # 遮挡二分类 ONNX → 概率
  attrs.py        # MediaPipe FaceLandmarker → 睁眼 / 笑容
  scoring.py      # 五条标准加权评分
  dedup.py        # dHash 感知去重
  render.py       # 人脸感知裁切、缩放、锐化、JPEG 编码
  pipeline.py     # CoverMaker：列目录 + 一次渲染 N 张候选 + 落盘选中那张
  web.py          # FastAPI：目录浏览、候选生成、选中落盘、单页工作台
config/default.yaml
models/           # YuNet / 遮挡分类 / FaceLandmarker
scripts/entrypoint.sh
tests/            # 124 个单元测试
Dockerfile · docker-compose.yml
```

## 开发与测试

```bash
pytest -q                                  # 124 项：配置 / 命名 / 去重 / 评分 / 尺寸 / 挑时刻 / 缓存 / 设置 / 工单
```

命令行给单个视频出封面（不开网页）：

```bash
python -m app.cli one --video /data/in/clip.mp4 --output /data/out
python -m app.cli one --video /data/in/clip.mp4 --output /data/out --count 3 --pick 2
python -m app.cli one --video /data/in/clip.mp4 --output /data/out --exclude 12.5,31.0   # 跳过用过的时间点
```
