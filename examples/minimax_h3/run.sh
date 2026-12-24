#!/usr/bin/env bash
# MiniMax-H3 FL2VA · 已安装优化 wheel 的 SGLang 1.0.0 容器
# 在 8 卡空闲时执行 bash run.sh。Ctrl+C 结束本次服务。
set -euo pipefail

export H3_MODEL=${H3_MODEL:-/models/MiniMax-H3}
export H3_PORT=${H3_PORT:-30217}
export H3_OUT=${H3_OUT:-$PWD/h3-wheel-results}
export H3_LOAD_TIMEOUT=${H3_LOAD_TIMEOUT:-7200}

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
unset LD_PRELOAD PYTHONPATH
export ROCBLAS_TENSILE_LIBPATH="${H3_ROCBLAS_DIR:-$ROOT/optimization_configs/new/config/library_gpu6}"
# 只链接当前 DTK 的原生索引和代码对象，保留独立包内全部 Gemm 配置。
for file in "${DTK_HOME:-/opt/dtk}"/lib/rocblas/library_gpu6/{Tensile*,Kernels*}; do
    [[ -e "$ROCBLAS_TENSILE_LIBPATH/${file##*/}" ]] || ln -s "$file" "$ROCBLAS_TENSILE_LIBPATH/"
done
export HCU_ADAPTER_HOST=sglang SGLANG_PLUGINS=hcu_diffusion
export SGLANG_DIFFUSION_PLATFORM_OVERRIDE=rocm HCU_AITER_AR=0
export HCU_FA_IMPL=vendor FLASH_ATTENTION_FAST_SOFTMAX=1
export OMP_NUM_THREADS=32 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export AllTOAll_STREAM_WITH_COMPUTE=1
export MINIMAX_H3_TORCH_SDPA_BACKEND=flash
export MINIMAX_H3_VAE_DECODER_STREAM_TEMPORAL_CAT=1
export SGLANG_HCU_H3_VIDEO=qk,sparge

exec python -S -u - <<'PY'
import csv, json, os, shutil, signal, subprocess, tempfile, threading, time
from pathlib import Path
from statistics import mean
from urllib.request import Request, ProxyHandler, build_opener
from urllib.error import URLError, HTTPError

port = os.environ["H3_PORT"]
url = "http://127.0.0.1:" + port
prompt = "一只橘猫坐在窗台上，阳光透过玻璃洒在毛发上，它缓缓转头看向镜头，尾巴轻轻摆动，写实电影风格，柔和自然光，镜头固定，画面稳定，不出现文字或水印。"
seeds = (20261211, 20261212, 20261213)
cache = dict(Fn_compute_blocks=1, Bn_compute_blocks=0, max_warmup_steps=4,
             residual_diff_threshold=0.04, max_continuous_cached_steps=1,
             enable_taylorseer=False)
cmd = [
    "sglang", "serve", "--model-type", "diffusion",
    "--model-path", os.environ["H3_MODEL"], "--model-variant", "fl2va",
    "--num-gpus", "8", "--tp-size", "1", "--sp-degree", "8",
    "--ulysses-degree", "8", "--ring-degree", "1", "--encoder-parallel", "auto",
    "--attention-backend", "fa", "--component-attention-backends", "text_encoder=torch_sdpa",
    "--performance-mode", "manual", "--dit-cpu-offload", "false",
    "--dit-layerwise-offload", "false", "--text-encoder-cpu-offload", "false",
    "--image-encoder-cpu-offload", "false", "--vae-cpu-offload", "false",
    "--pin-cpu-memory", "false", "--use-fsdp-inference", "false",
    "--trust-remote-code", "--warmup-mode", "server",
    "--port", port, "--host", "127.0.0.1", "--output-path", "./outputs/minimax-h3"
]
root = Path(os.environ["H3_OUT"]).resolve()
root.mkdir(parents=True, exist_ok=True)
out = Path(tempfile.mkdtemp(prefix="run-", dir=root))
(out/"audit").mkdir()
os.environ["SGLANG_HCU_H3_AUDIT_DIR"] = str(out/"audit")
print("结果目录", out)
print("服务日志", out/"server.log")
clock = time.monotonic
terminal = {"completed", "failed", "cancelled", "deleted"}

def call(path, payload=None):
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode()
    req = Request(url + path, data, {"Content-Type":"application/json"})
    try:
        return build_opener(ProxyHandler({})).open(req, timeout=5 if path=="/health" else 120)
    except HTTPError as e:
        if path != "/health":
            print(e.read().decode(errors="replace"))
        raise

def ask(path, data=None):
    with call(path, data) as response:
        return json.load(response)

def save(path, item):
    path.write_text(json.dumps(item, ensure_ascii=False, indent=2), encoding="utf-8")

def run_case(case, seconds, seed):
    folder = out/"videos"/case
    folder.mkdir(parents=True)
    body = dict(task="t2va", prompt=prompt, conditions=[], seed=seed,
                target=dict(short_edge=768, aspect_ratio="16:9", duration_seconds=seconds),
                output_path=str(folder/"server_output"), enable_cache_dit=True,
                cache_dit_params=cache, num_inference_steps=50)
    save(folder/"request.json", body)
    print(f"开始 {case}  seed={seed}")
    start = clock()
    path = "/v1/videos/" + ask("/v1/videos", body)["id"]
    # 保留原有 6 秒轮询口径，同时记录高频观测值。下载不计时。
    done = threading.Event()
    fine = []
    def observe():
        if done.wait(48 if seconds == 5 else 122):
            return
        while not done.is_set():
            try:
                if ask(path)["status"] in terminal:
                    fine.append(clock()-start)
                    return
            except (OSError, ValueError):
                return
            done.wait(0.05)
    reader = threading.Thread(target=observe, daemon=True)
    reader.start()
    try:
        while True:
            job = ask(path)
            elapsed = clock()-start
            if job["status"] in terminal:
                break
            if elapsed > 5400:
                raise TimeoutError(case)
            time.sleep(6)
    finally:
        done.set()
        reader.join(1)
    save(folder/"result.json", job)
    if job["status"] != "completed":
        raise RuntimeError(job)
    server = job["completed_at"] - job["created_at"]
    row = dict(case=case, seconds=seconds, seed=seed, server_s=server, client_s=elapsed,
               inference_s=job.get("inference_time_s"), fine_s=fine[0] if fine else None,
               server_s_per_video_s=server/seconds)
    save(folder/"timing.json", row)
    print(f"{case}  服务端 {server:.2f} s  客户端 {elapsed:.2f} s")
    with call(path+"/content") as response, (folder/"video.mp4").open("wb") as f:
        shutil.copyfileobj(response, f)
    return row

def stop(*_):
    raise SystemExit(130)

signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)
with (out/"server.log").open("wb") as log:
    proc = subprocess.Popen(cmd, cwd=out, stdin=subprocess.DEVNULL, stdout=log,
                            stderr=subprocess.STDOUT, start_new_session=True)
try:
    deadline = clock()+int(os.environ["H3_LOAD_TIMEOUT"])
    with (out/"server.log").open(errors="replace") as log:
        ready = False
        while True:
            if proc.poll() is not None or clock() > deadline:
                raise RuntimeError(f"服务已退出或启动超时，请查看 {out/'server.log'}")
            ready = ready or "ready to roll" in log.read()
            if ready:
                try:
                    with call("/health"):
                        break
                except (URLError, OSError):
                    pass
            time.sleep(3)
    run_case("warmup", 5, 20261210)
    lines = ["# MiniMax-H3 FL2VA 三轮均值", "",
             "|请求|服务端 s|客户端 s|框架推理 s|服务端 s/视频秒|串行条/小时|",
             "|---|---:|---:|---:|---:|---:|"]
    with (out/"results.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = None
        for seconds in (5,10):
            rows = []
            for i, seed in enumerate(seeds,1):
                r = run_case(f"768p-{seconds}s-{i}", seconds, seed)
                rows.append(r)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(r))
                    writer.writeheader()
                writer.writerow(r)
                f.flush()
            s = mean(r["server_s"] for r in rows)
            c = mean(r["client_s"] for r in rows)
            inf = [r["inference_s"] for r in rows if r["inference_s"] is not None]
            model = f"{mean(inf):.2f}" if len(inf)==len(rows) else "—"
            lines.append(f"|{seconds} 秒|{s:.2f}|{c:.2f}|{model}|{s/seconds:.2f}|{3600/s:.2f}|")
            (out/"summary.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print("\n".join(lines))
    print("结果目录", out)
finally:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        except ProcessLookupError:
            pass
PY
