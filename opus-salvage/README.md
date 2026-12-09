# Ogg Opus 录音抢救服务（opus-salvage）

面向口述史工作流：把拷出后**可能损坏的单逻辑流、单声道 Ogg Opus 录音**上传到 FastAPI 服务。
服务会：

1. 逐页解析 Ogg 容器，对**坏魔数、CRC 错误、页号跳号、截断**等缺陷给出**文件字节偏移和原因**；
2. 头部（OpusHead）损坏时**拒收整个上传且不留任何作业状态**，后续上传不受影响；
3. 只保留两侧都能完整定位的音频包；**任何跨缺口的包整包舍弃**，绝不拼接半个包；
4. 以原录音**首个可播放样本为 0**，按 **48 kHz** 采样坐标输出每段的采样起止位置；
5. 每段可单独下载为 **16 位 PCM WAV**，WAV 采样数严格等于清单区间长度；
6. 记录**清单生成耗时、首次取段耗时，以及扣除原件之外的占盘峰值**。

> 解码与 PCM 量化统一走容器内的 `ffmpeg`。完好录音直接解码原件，其 WAV 的 PCM 与
> `ffmpeg -i 原件.ogg -c:a pcm_s16le` **逐样本完全一致**（实测 maxdiff = 0）。

---

## 目录结构

```
opus-salvage/
├── app/
│   ├── ogg.py        # Ogg 页解析、CRC、包重组、合规 Ogg 流重建
│   ├── opus.py       # OpusHead 校验、TOC 标称时长、结构检查
│   ├── salvage.py    # 抢救引擎：缺陷分类、包取舍、采样锚定、分段、ffmpeg 解码
│   ├── storage.py    # 作业落盘、WAV 缓存、占盘峰值计量
│   └── main.py       # FastAPI 路由
├── scripts/
│   ├── make_samples.py   # 生成完好样件、跨页切包样件与“第二音频页 CRC”样件
│   └── verify_engine.py  # 引擎端到端核对脚本
├── samples/
│   ├── good/interview_good.ogg
│   └── corrupted/
│       ├── interview_cross_page_cut.ogg
│       └── interview_second_audio_page_crc.ogg
├── tests/            # 38 个 pytest（容器/引擎/HTTP/第二音频页 CRC/旧作业迁移）
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── requirements-dev.txt
```

---

## 用 Docker Compose 启动

```bash
docker compose up --build
# 服务监听 http://localhost:8000 ，交互式文档在 /docs
```

数据写入命名卷 `salvage_data`（容器内 `/data`），原件、清单、缓存 WAV 都在其中。
停止并保留数据：`docker compose stop`；清空：`docker compose down -v`。

可用环境变量：

| 变量 | 默认 | 含义 |
| --- | --- | --- |
| `SALVAGE_DATA_DIR` | `/data` | 作业根目录 |
| `SALVAGE_FFMPEG` | `ffmpeg` | ffmpeg 可执行文件 |
| `SALVAGE_MAX_BYTES` | `209715200` | 上传大小上限（200 MB） |

---

## API 示例

### 1) 上传录音，拿到清单

```bash
curl -X POST http://localhost:8000/upload \
  -F "file=@samples/corrupted/interview_cross_page_cut.ogg;type=audio/ogg"
```

返回（节选）：

```json
{
  "accepted": true,
  "job_id": "6249996f454b47108146bdc56e7b7d52",
  "manifest": "/jobs/6249996f454b47108146bdc56e7b7d52/manifest",
  "report": {
    "discarded_packet_count": 1,
    "segments": [
      {"index": 0, "start_sample": 0,    "end_sample": 1608,   "sample_count": 1608,   "packet_count": 2},
      {"index": 1, "start_sample": 2568,  "end_sample": 144000, "sample_count": 141432, "packet_count": 148}
    ],
    "defects": [
      {"type": "bad_crc", "offset": 1426,
       "reason": "stored CRC 0x9214093c does not match computed CRC 0x74fe3459; page payload is corrupt",
       "page_sequence": 3}
    ]
  },
  "metrics": {
    "manifest_generation_ms": 26.938,
    "first_segment_fetch_ms": null,
    "extra_disk_peak_bytes": 0,
    "extra_disk_current_bytes": 0
  }
}
```

> 上面是跨页切包样件 `interview_cross_page_cut.ogg` 的结果。坐标换算见下文
> [坐标与 pre-skip](#坐标与-pre-skip)：首段只保留区间内的可播放样本，
> 因此原来混入首段 WAV 的 312 个编码预留样本已被扣除，末段终点严格收在
> 原录音播放终点 144000。

坐标约定写在清单的 `coordinate_origin` 字段：**样本 0 = 原录音首个可播放样本**
（编码器 pre-skip 已扣除），所有位置都是 48 kHz PCM 采样下标。

### 2) 查看完整清单

```bash
curl http://localhost:8000/jobs/<job_id>/manifest
```

### 3) 下载某一段为 16 位 PCM WAV

```bash
curl -OJ http://localhost:8000/jobs/<job_id>/segments/0/wav
# 单声道、48 kHz、16-bit；data 区字节数 == sample_count * 2
```

首次下载会渲染并缓存，耗时记入 `first_segment_fetch_ms`；之后命中缓存。

### 4) 查看指标

```bash
curl http://localhost:8000/jobs/<job_id>/metrics
```

```json
{"metrics": {
  "manifest_generation_ms": 26.938,
  "first_segment_fetch_ms": 29.842,
  "extra_disk_peak_bytes": 290565,
  "extra_disk_current_bytes": 290565
}}
```

`extra_disk_*` 只统计**原件 `source.ogg` 之外**的文件（清单、各段 WAV），即题目要求的
“扣除原件的占盘峰值/当前值”。

### 5) 头部损坏 → 拒收（422），且不留作业

```bash
curl -X POST http://localhost:8000/upload -F "file=@bad_head.ogg;type=audio/ogg"
# HTTP 422
# {"accepted": false, "reason": "Opus identification header is damaged (...)", "defects": [...]}

curl http://localhost:8000/jobs        # 拒收不会产生任何 job，下一次上传照常工作
```

其它端点：`GET /health`、`GET /jobs`。

### 6) 升级后旧作业自动修正（无需重传）

清单带 `manifest_version`（当前为 `2`）。升级前处理的录音仍保留在数据卷
`jobs/<job_id>/source.ogg` 中，因此**不需要重新上传**：

- `GET /jobs/<job_id>/manifest` 会用当前引擎重新分析 `source.ogg`；若清单是旧版本或
  分段/缺陷模型与当前结果不一致，就**原地原子重写** `manifest.json`，`job_id`、文件名、
  原有计时指标（如已记录的 `first_segment_fetch_ms`）与占盘峰值口径都保留。
- `GET /jobs/<job_id>/segments/<i>/wav` 同样先做清单对账；WAV 缓存除文件大小外还校验
  `segments/<i>.render.json` 中的渲染键（区间、解码窗口、重建 Ogg 的哈希）。旧版下载过的
  错误 WAV（带预留样本/长度越界）会在**原下载地址**被重新渲染并替换，随后命中缓存。
- 因此升级前后使用同一个作业号与同一个 URL，拿到的清单区间与 WAV 采样数/内容始终相互一致。

---

## 缺陷如何判定与处置

| 缺陷类型 `type` | 触发条件 | 处置 |
| --- | --- | --- |
| `bad_magic` | 页边界不是 `OggS` | 报偏移，向后搜索下一个魔数重新同步 |
| `bad_crc` | 按 RFC 3533 重算 CRC 与页内不符 | 报偏移；该页及它触碰的包全部染污 |
| `sequence_gap` | 页序号不连续 | 报偏移；缺口期间打开的包染污 |
| `truncation` | 页头/段表/载荷在 EOF 处不完整 | 报偏移；未终止的末包整包舍弃 |
| `bad_version` | Ogg 结构版本非 0 | 报偏移，页判坏 |
| `stranded_continuation` | 续页找不到来源包 | 来源不可信，相关包染污 |
| `foreign_logical_stream` | 页 serial 与 OpusHead 不同 | 忽略该逻辑流 |
| `invalid_opus_packet` | 保留包未过 Opus 结构检查 | 整包舍弃 |

**跨缺口包整包舍弃**的实现要点：重组器先把每页拆成物理片段并按“跨页打开”关系聚合成包，
再把任何触碰坏页/缺口/EOF 的包标记为 `tainted`；只有 `complete` 且未染污的包才进入分段。
这样坏页两侧那些自身完整、可独立定位的包都能保留，而被坏页切断的那个包不会被拼回去。

### 坐标与 pre-skip

Ogg Opus 页的 granule position 位于**原始解码器时间线**上：从第一个音频包的第一个解码样本
开始计数，其中包含 OpusHead `pre_skip` 声明的编码器预留样本（本仓样件为 312，48 kHz 下
6.5 ms）。清单采用另一套坐标：**样本 0 = 原录音首个可播放样本**，即
`playable = raw_granule - pre_skip`（流首段再把起点钳到 0），所有位置都是 48 kHz PCM
采样下标。

分段区间直接由完好页的 granule 锚定（段首取该段首个包所在页 granule 按标称帧长反推，
段尾取末页 granule），**不再用 ffmpeg 解码出的样本数反推区间终点**——解码器刷新尾部可能
多出若干填充样本，旧实现因此让末段超出录音终点。渲染每段时把重建 Ogg（`pre_skip=0`）的
解码 PCM 按锚定窗口切片：流首段跳过开头的 312 个编码预留样本，各段丢弃超出锚定终点的
解码器尾部。于是每段 WAV 的采样数严格等于清单区间长度，且首段 WAV 与
`ffmpeg -i 原件.ogg -c:a pcm_s16le` 直接解码结果的对应区间**逐样本一致**。坏页对应的
granule 跨度原样保留为两段之间的缺口。

---

## 样件说明

两个样件由 `scripts/make_samples.py` 用 numpy 合成 3 秒 48 kHz 单声道信号后编码生成，
第三个样件由完好件翻转一个载荷字节得到：

- `samples/good/interview_good.ogg`：完好件。引擎导出**恰好一段** `[0, 144000)`，
  其 PCM 与 ffmpeg 直接解码原件逐样本一致。页面布局为 seq0=OpusHead、seq1=OpusTags、
  seq2/3/4/5 为四个音频页，granule 依次为 47040 / 95040 / 121920 / 144312，
  OpusHead pre-skip = 312，故播放终点为 144312 − 312 = 144000。
- `samples/corrupted/interview_cross_page_cut.ogg`：把中间一页的**一个 Opus 包切成跨页**，
  再翻转其续页的一个载荷字节使 CRC 失败。结果**恰好 1 个跨页包被整包舍弃**，
  两侧完整包分别成为两段。坐标基于原录音 granule，因此两段之间保留被丢弃包造成的真实空档
  （修正后实测第一段 `[0, 1608)`、第二段 `[2568, 144000)`，中间缺 960 个样本；
  两段 WAV 采样数分别为 1608 与 141432，首段已扣除 312 个编码预留样本）。
- `samples/corrupted/interview_second_audio_page_crc.ogg`：**第二个音频页（Ogg seq 3）
  一个载荷字节被翻转、CRC 失败**；单逻辑流、单声道，所有音频包都不跨页，坏页之后的
  seq4 与末页 seq5 均完好。坏页整页 50 个包染污舍弃，前后保留两段：

  | 段 | 原始 granule 跨度 | 清单区间（48 kHz 原录音坐标） | WAV 采样数 | 包数 |
  | --- | --- | --- | --- | --- |
  | 0（seq2，坏页之前） | `[0, 47040)` | `[0, 46728)` | 46728 | 49 |
  | 缺口（seq3，坏页） | `[47040, 95040)` | `[46728, 94728)` | — | 0（50 包舍弃） |
  | 1（seq4+seq5，坏页之后） | `[95040, 144312)` | `[94728, 144000)` | 49272 | 52 |

  缺口长度 48000 样本被原样保留；首段 WAV 与完好件直接解码的 `[0, 46728)` 逐样本相同，
  末段恰好收在播放终点 144000，不再越界。

重新生成：

```bash
python scripts/make_samples.py
```

> 运行生成脚本会重新编码完好件；若只想复现第三个 CRC 样件，对现有
> `samples/good/interview_good.ogg` 的 seq 3 页载荷第三个字节异或 `0xFF` 即可
> （与 `tests/conftest.py` 的 `flip_payload_byte(good, 3)` 完全等价）。

---

## 本地开发与测试（不使用 Docker）

需要本机有 `ffmpeg`。

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
# 让样件/测试能找到 ffmpeg（按实际路径）
export SALVAGE_FFMPEG=/usr/bin/ffmpeg

python scripts/make_samples.py
pytest -q                      # 38 passed
python scripts/verify_engine.py
```

---

## 设计边界（余项）

- 仅接收**单逻辑流、单声道** Ogg Opus；多声道在 OpusHead 校验阶段拒收（422）。
- 段区间以完好页 granule（结合 OpusHead pre-skip）锚定，WAV 按锚定窗口切片，
  保证采样数 == 区间长度；仅当重建流的解码器输出短于锚定窗口等极端情况
  （例如末页自身即唯一幸存段且末帧被编码器裁短）时，区间才回退为实际可解码长度。
- 坏页之后的段由其保留包**独立重建解码**：Opus 解码器跨帧状态无法越过被整页舍弃的
  坏页恢复，因此段内音频是这些完整包自身的解码结果，不与完好原件做逐样本拼接；
  坏页对应的时间缺口在清单坐标中原样保留。
- 占盘峰值是进程内对作业目录的高水位采样；服务重启后从当前文件重新建立基线，
  旧作业迁移重渲染产生的新文件仍计入同一作业目录的计量。
