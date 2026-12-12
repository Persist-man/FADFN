#!/usr/bin/env python
"""
YOLO 检测模型 FPS 基准测试（论文 / 最终报告级）.

为什么不用单次 200 次循环的写法：
  1. GPU 空闲时 SM 时钟可能只有 200~300 MHz，短 warmup 会把"升频过程"算进结果；
  2. 单次长循环只得到 1 个数字，无法给出标准差 / 变异系数，无法判断是否可信；
  3. `net(x)` 在 PyTorch eager 下受 Python / kernel launch 开销支配，
     小模型测到的"FPS"可能只有 GPU 真实计算能力的 1/3；
  4. 端到端 `model.predict()` 还包含 letterbox、NMS、Results 封装等开销，
     必须与"纯前向"分开报告，并且用真实图片而不是随机噪声。

本脚本同时输出三种指标：
  - pure  : `net(x)` PyTorch eager 前向（框架级，含 Python/launch 开销）
  - graph : CUDA Graph 重放 `net(x)`（剔除 Python/launch 开销，反映 GPU 计算上限）
  - e2e   : `model.predict()` 全流程（前处理 + 前向 + NMS + Results 封装）

测量协议：
  - 时间型 warmup（默认 >= 2 s），并检查 SM 时钟，未升频则自动延长；
  - 多轮重复（默认 5 轮），报告 中位数 / 标准差 / 变异系数 / min-max；
  - 纯前向用 CUDA Event 记录 GPU 流时间，wall clock 记录框架时间；
  - 端到端逐次计时，并统计平均检测框数量；
  - 记录 GPU 时钟、功耗、温度、降频原因，以及后台 GPU 进程；
  - 结果写 CSV + JSON + Markdown，环境信息完整，可复现。

用法：
    python benchmark_fps.py                     # 默认 pure + e2e，全部模型
    python benchmark_fps.py --quick             # 快速冒烟
    python benchmark_fps.py --models 基线,FADFN --batch-sizes 1,8 --repeats 7
    python benchmark_fps.py --modes pure,e2e,graph --precision fp16
    python benchmark_fps.py --list-models

注意：为获得论文级稳定结果，建议：
    1. 关闭浏览器 / QQ / 视频等占用 GPU 的程序；
    2. Windows 电源方案切换为"高性能"或"卓越性能"；
    3. 如允许，管理员执行 nvidia-smi -pm 1 && nvidia-smi -lgc 2500,2500 锁频；
    4. 同一配置独立运行 3 次，取 3 次中位数的中位数写入论文。
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import platform
import random
import re
import subprocess
import sys
import time
import traceback
import unicodedata
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

BASE_DIR = Path(__file__).resolve().parent

try:
    import cv2

    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import get_flops
except Exception as exc:  # pragma: no cover
    print(f"[FATAL] 无法导入 ultralytics / cv2：{exc}")
    raise

try:
    import pynvml

    NVML_AVAILABLE = True
except Exception:  # pragma: no cover
    pynvml = None
    NVML_AVAILABLE = False

try:
    import psutil

    PSUTIL_AVAILABLE = True
except Exception:  # pragma: no cover
    psutil = None
    PSUTIL_AVAILABLE = False


# =============================================================================
# 用户配置：按自己的实验修改这里
# =============================================================================
DEFAULT_MODELS: dict[str, str] = {
    # "基线 YOLOv8n": "runs/detect/tt100k_improved/exp-yolov8/weights/best.pt",
    # "仅压缩通道": "runs/detect/tt100k_improved/exp-yolov8-compressed-only/weights/best.pt",
    # "FADFN（P3）": "runs/detect/tt100k_improved/exp-fadfn-only-p3/weights/best.pt",
    # "FADFN(P3+P4)": "runs/detect/tt100k_improved/exp-fadfn-only-p3-p4/weights/best.pt",
    # "FADFN+P2": "runs/detect/tt100k_improved/exp-yolov8-p3-p2det/weights/best.pt",
    # "FADFN(全部)": "runs/detect/tt100k_improved/exp-harr-replace/weights/best.pt",
    # 'YOLOv5n': 'runs/detect/tt100k_improved/exp-yolov5n/weights/best.pt',
    # 'YOLO11n': 'runs/detect/tt100k_improved/exp-yolo11n/weights/best.pt',
    "仅压缩通道+P2": "runs/detect/tt100k_improved/exp-yolov8n-p2-only/weights/best.pt",
}

DEFAULT_IMGSZ = 640
DEFAULT_BATCH_SIZES = "1,8"
DEFAULT_RUNS = 200  # 纯前向每轮迭代数
DEFAULT_E2E_RUNS = 100  # 端到端每轮迭代数
DEFAULT_REPEATS = 5  # 独立重复轮数
DEFAULT_WARMUP_SECONDS = 2.0
DEFAULT_DIST_RUNS = 100  # 逐次分布统计的采样次数（纯前向）
DEFAULT_DIST_RUNS_E2E = 50
DEFAULT_CONF, DEFAULT_IOU, DEFAULT_MAX_DET = 0.25, 0.7, 300

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMAGE_DIR_CANDIDATES = [
    BASE_DIR / "TT100K/images/test",
    BASE_DIR / "TT100K/images/val",
    BASE_DIR / "datasets/tt100k/images",
]

MODE_LABELS = {
    "pure": "Eager前向",
    "graph": "CUDA Graph",
    "e2e": "端到端",
}


# =============================================================================
# 数据结构
# =============================================================================
@dataclass
class Measurement:
    model: str
    weights: str
    mode: str
    batch: int
    fps: float
    fps_std: float
    fps_cv_pct: float
    latency_ms: float
    latency_std: float
    latency_cv_pct: float
    per_image_ms: float
    gpu_ms: float | None
    gpu_share_pct: float | None
    iter_p50_ms: float | None
    iter_p95_ms: float | None
    iter_p99_ms: float | None
    avg_det: float | None
    peak_mem_mb: float | None
    sm_clock_before: int | None
    sm_clock_after: int | None
    power_w: float | None
    temp_c: int | None
    throttle: str | None
    drift_pct: float | None
    stability: str
    warmup_iters: int
    repeats_fps: list[float] = field(default_factory=list)
    repeats_latency_ms: list[float] = field(default_factory=list)
    warmup_seconds: float = 0.0
    error: str | None = None


@dataclass
class ModelResult:
    name: str
    weights: str
    params_m: float | None = None
    gflops: float | None = None
    measurements: list[Measurement] = field(default_factory=list)
    error: str | None = None


# =============================================================================
# 基础工具
# =============================================================================
def is_cuda(device: str | torch.device) -> bool:
    return str(device).startswith("cuda") and torch.cuda.is_available()


def sync(device: str | torch.device) -> None:
    if is_cuda(device):
        torch.cuda.synchronize()


def gpu_index(device: str | torch.device) -> int:
    match = re.match(r"cuda:(\d+)", str(device))
    return int(match.group(1)) if match else 0


def display_width(text: object) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in str(text))


def pad(text: object, width: int, align: str = "<") -> str:
    text = str(text)
    gap = max(0, width - display_width(text))
    return text + " " * gap if align == "<" else " " * gap + text


def fmt(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "—"
    if isinstance(value, int):
        return str(value)
    return f"{value:.{digits}f}"


def summarize(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if n > 1 else 0.0
    return {
        "n": n,
        "median": float(np.median(arr)),
        "mean": mean,
        "std": std,
        "min": float(arr.min()),
        "max": float(arr.max()),
        "p5": float(np.percentile(arr, 5)),
        "p95": float(np.percentile(arr, 95)),
        "cv_pct": 100.0 * std / mean if mean else 0.0,
    }


def stability_grade(cv_pct: float) -> str:
    if cv_pct < 1.0:
        return "优秀"
    if cv_pct < 3.0:
        return "良好"
    if cv_pct < 5.0:
        return "可接受"
    return "不稳定"


def set_high_priority() -> tuple[bool, str | None]:
    if not PSUTIL_AVAILABLE:
        return False, "psutil 未安装"
    try:
        proc = psutil.Process()
        if sys.platform == "win32":
            proc.nice(psutil.HIGH_PRIORITY_CLASS)
        else:
            proc.nice(-10)
        return True, None
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def resolve_weights(weight_path: str | Path) -> Path:
    path = Path(weight_path)
    return path if path.is_absolute() else (BASE_DIR / path)


def warmup(
    call,
    device: str,
    seconds: float,
    min_iters: int = 30,
    max_iters: int = 5000,
    inference: bool = False,
) -> tuple[int, float]:
    """时间型 warmup：至少 min_iters 次且至少 seconds 秒。."""
    n = 0
    start = time.perf_counter()
    context = torch.inference_mode() if inference else nullcontext()
    with context:
        while n < min_iters or (time.perf_counter() - start) < seconds:
            call()
            n += 1
            if n >= max_iters:
                break
    sync(device)
    return n, time.perf_counter() - start


# =============================================================================
# GPU 监控（NVML）
# =============================================================================
_THROTTLE_BITS = [
    (0x1, "GPU空闲"),
    (0x2, "应用时钟设置"),
    (0x4, "SW功耗上限"),
    (0x8, "HW慢速"),
    (0x10, "同步加速"),
    (0x20, "SW热降频"),
    (0x40, "HW热降频"),
    (0x80, "HW功耗制动"),
    (0x100, "显示时钟设置"),
]


def decode_throttle(mask: int) -> str:
    names = [name for bit, name in _THROTTLE_BITS if mask & bit and name != "GPU空闲"]
    return "、".join(names) if names else "无"


class GpuMonitor:
    def __init__(self, index: int = 0):
        self.ok = False
        self.error: str | None = None
        self.handle = None
        self.name: str | None = None
        self.max_sm_clock: int | None = None
        self.power_limit_w: float | None = None
        self.driver: str | None = None
        if index < 0:
            self.error = "未启用"
            return
        if not NVML_AVAILABLE:
            self.error = "pynvml 未安装"
            return
        try:
            pynvml.nvmlInit()
            self.handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            name = pynvml.nvmlDeviceGetName(self.handle)
            self.name = name.decode() if isinstance(name, bytes) else str(name)
            self.max_sm_clock = int(pynvml.nvmlDeviceGetMaxClockInfo(self.handle, pynvml.NVML_CLOCK_SM))
            try:
                self.power_limit_w = round(pynvml.nvmlDeviceGetPowerManagementLimit(self.handle) / 1000.0, 1)
            except Exception:
                self.power_limit_w = None
            driver = pynvml.nvmlSystemGetDriverVersion()
            self.driver = driver.decode() if isinstance(driver, bytes) else str(driver)
            self.ok = True
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"

    def snapshot(self) -> dict:
        if not self.ok:
            return {}
        try:
            util = pynvml.nvmlDeviceGetUtilizationRates(self.handle)
            try:
                mem_clock = int(pynvml.nvmlDeviceGetClockInfo(self.handle, pynvml.NVML_CLOCK_MEM))
            except Exception:
                mem_clock = None
            return {
                "sm_clock_mhz": int(pynvml.nvmlDeviceGetClockInfo(self.handle, pynvml.NVML_CLOCK_SM)),
                "mem_clock_mhz": mem_clock,
                "power_w": round(pynvml.nvmlDeviceGetPowerUsage(self.handle) / 1000.0, 1),
                "temp_c": int(pynvml.nvmlDeviceGetTemperature(self.handle, pynvml.NVML_TEMPERATURE_GPU)),
                "gpu_util_pct": int(util.gpu),
                "throttle": decode_throttle(pynvml.nvmlDeviceGetCurrentClocksThrottleReasons(self.handle)),
            }
        except Exception:
            return {}

    def close(self) -> None:
        if self.ok:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass


def gpu_compute_apps() -> list[str]:
    """返回当前占用 GPU 的其他进程（排除本进程）。."""
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        ).stdout
    except Exception:
        return []
    apps = []
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        pid = parts[0]
        if pid == str(os.getpid()):
            continue
        apps.append(f"{Path(parts[1]).name}(pid={pid})")
    return apps


def active_power_scheme() -> str | None:
    if sys.platform != "win32":
        return None
    try:
        out = subprocess.run(
            ["powercfg", "/getactivescheme"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        ).stdout.strip()
        return out or None
    except Exception:
        return None


def is_high_performance_scheme(scheme: str | None) -> bool | None:
    """True=高性能/卓越性能，False=其他已知方案，None=无法判断。."""
    if not scheme:
        return None
    match = re.search(r"([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})", scheme)
    if not match:
        return None
    guid = match.group(1).lower()
    if guid in {
        "8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c",  # 高性能
        "e9a42b02-d5df-448d-aa00-03f14749eb61",  # 卓越性能
    }:
        return True
    if guid in {
        "381b4222-f694-41f0-9685-ff5bb260df2e",  # 平衡
        "a1841308-3541-4fab-bc81-f71556f20b4a",  # 节能
    }:
        return False
    return None


def friendly_power_scheme(scheme: str | None) -> str | None:
    if not scheme:
        return None
    match = re.search(r"([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})", scheme)
    if not match:
        return scheme
    guid = match.group(1).lower()
    names = {
        "8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c": "高性能",
        "e9a42b02-d5df-448d-aa00-03f14749eb61": "卓越性能",
        "381b4222-f694-41f0-9685-ff5bb260df2e": "平衡",
        "a1841308-3541-4fab-bc81-f71556f20b4a": "节能",
    }
    return f"{names.get(guid, '未知方案')} ({guid})"


def system_cpu_load(interval: float = 0.3) -> float | None:
    """测量前系统 CPU 占用百分比（用于提示后台程序对 eager 前向的干扰）。."""
    if not PSUTIL_AVAILABLE:
        return None
    try:
        return float(psutil.cpu_percent(interval=interval))
    except Exception:
        return None


# =============================================================================
# 环境信息
# =============================================================================
def collect_env(device: str, monitor: GpuMonitor, priority_set: bool, priority_error: str | None = None) -> dict:
    cuda = is_cuda(device)
    env: dict = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "ultralytics": __import__("ultralytics").__version__,
        "device": device,
        "cpu": platform.processor() or "unknown",
        "cpu_count": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "process_high_priority": priority_set,
        "process_priority_error": priority_error,
        "power_scheme": friendly_power_scheme(active_power_scheme()),
    }
    if cuda:
        idx = gpu_index(device)
        props = torch.cuda.get_device_properties(idx)
        env.update(
            {
                "gpu": props.name,
                "gpu_vram_gb": round(props.total_memory / 1024**3, 1),
                "gpu_sm_count": props.multi_processor_count,
                "gpu_compute_capability": f"{props.major}.{props.minor}",
                "gpu_driver": monitor.driver,
                "gpu_max_sm_clock_mhz": monitor.max_sm_clock,
                "gpu_power_limit_w": monitor.power_limit_w,
                "cudnn": torch.backends.cudnn.version(),
                "cudnn_benchmark": torch.backends.cudnn.benchmark,
                "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
                "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            }
        )
    else:
        env.update({"gpu": "CPU", "cudnn": None, "cudnn_benchmark": None})
    return env


# =============================================================================
# 输入构造
# =============================================================================
def make_pure_input(batch: int, imgsz: int, device: str, half: bool, seed: int) -> torch.Tensor:
    """固定随机张量。卷积计算量与像素内容无关，固定输入保证可复现。."""
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(batch, 3, imgsz, imgsz, generator=generator)
    return x.to(device=device, dtype=torch.float16 if half else torch.float32)


def find_images(max_images: int, resize_mode: str = "square", imgsz: int = 640) -> tuple[list[np.ndarray], Path | None]:
    """加载真实图片；resize_mode: none / short / square。.

    - square: 直接缩放到 imgsz×imgsz，适合论文里"输入 640×640"的协议；
    - short : 短边缩放到 imgsz，保留长宽比，再交给 predict 做 letterbox；
    - none  : 保持原图（TT100K 为 2048×2048），端到端会包含大图缩放开销。
    """
    for folder in IMAGE_DIR_CANDIDATES:
        if not folder.exists():
            continue
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS)
        if not files:
            continue
        images: list[np.ndarray] = []
        for path in files:
            image = cv2.imread(str(path))
            if image is None:
                continue
            if resize_mode == "square":
                image = cv2.resize(image, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
            elif resize_mode == "short":
                height, width = image.shape[:2]
                scale = imgsz / min(height, width)
                image = cv2.resize(
                    image,
                    (max(1, round(width * scale)), max(1, round(height * scale))),
                    interpolation=cv2.INTER_LINEAR,
                )
            images.append(image)
            if len(images) >= max_images:
                break
        if images:
            return images, folder
    return [], None


# =============================================================================
# 测量核心
# =============================================================================
def warmup_with_clock_check(
    call,
    device: str,
    seconds: float,
    monitor: GpuMonitor,
    max_iters: int,
    inference: bool = False,
) -> tuple[int, float, dict]:
    """Warmup；若 SM 时钟仍低于最大值的 70%，再补一轮 warmup。."""
    n, duration = warmup(call, device, seconds, max_iters=max_iters, inference=inference)
    snap = monitor.snapshot()
    max_clock = monitor.max_sm_clock
    if monitor.ok and max_clock:
        clock = snap.get("sm_clock_mhz", 0)
        if clock < 0.70 * max_clock:
            n2, duration2 = warmup(call, device, seconds, min_iters=0, max_iters=max_iters, inference=inference)
            n += n2
            duration += duration2
            snap = monitor.snapshot()
    return n, duration, snap


def pure_distribution(net, x: torch.Tensor, runs: int, cuda: bool) -> list[float]:
    """逐次前向时间。CUDA：每轮一对 Event；CPU：perf_counter。."""
    if runs <= 0:
        return []
    if cuda:
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(runs)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(runs)]
        with torch.inference_mode():
            for i in range(runs):
                starts[i].record()
                net(x)
                ends[i].record()
        torch.cuda.synchronize()
        return [start.elapsed_time(end) for start, end in zip(starts, ends)]
    times = []
    with torch.inference_mode():
        for _ in range(runs):
            t0 = time.perf_counter()
            net(x)
            times.append((time.perf_counter() - t0) * 1000.0)
    return times


def build_measurement(
    *,
    model_name: str,
    weights: str,
    mode: str,
    batch: int,
    latency_repeats: list[float],
    fps_repeats: list[float],
    warmup_iters: int,
    warmup_seconds: float,
    snap_before: dict,
    snap_after: dict,
    gpu_repeats: list[float] | None = None,
    iter_times: list[float] | None = None,
    avg_det: float | None = None,
    peak_mem_mb: float | None = None,
) -> Measurement:
    latency_stats = summarize(latency_repeats)
    fps_stats = summarize(fps_repeats)
    latency_ms = latency_stats["median"]
    fps = batch * 1000.0 / latency_ms if latency_ms > 0 else 0.0
    gpu_median = float(np.median(gpu_repeats)) if gpu_repeats else None
    drift_pct = None
    if len(latency_repeats) > 1 and latency_repeats[0] > 0:
        drift_pct = 100.0 * (latency_repeats[-1] - latency_repeats[0]) / latency_repeats[0]
    iter_stats = summarize(iter_times) if iter_times else None
    return Measurement(
        model=model_name,
        weights=str(weights),
        mode=mode,
        batch=batch,
        fps=round(fps, 3),
        fps_std=round(fps_stats["std"], 3),
        fps_cv_pct=round(fps_stats["cv_pct"], 3),
        latency_ms=round(latency_ms, 4),
        latency_std=round(latency_stats["std"], 4),
        latency_cv_pct=round(latency_stats["cv_pct"], 3),
        per_image_ms=round(latency_ms / batch, 4),
        gpu_ms=round(gpu_median, 4) if gpu_median is not None else None,
        gpu_share_pct=round(100.0 * gpu_median / latency_ms, 2) if gpu_median is not None and latency_ms else None,
        iter_p50_ms=round(iter_stats["median"], 4) if iter_stats else None,
        iter_p95_ms=round(iter_stats["p95"], 4) if iter_stats else None,
        iter_p99_ms=round(float(np.percentile(iter_times, 99)), 4) if iter_times else None,
        avg_det=round(avg_det, 3) if avg_det is not None else None,
        peak_mem_mb=round(peak_mem_mb, 1) if peak_mem_mb is not None else None,
        sm_clock_before=snap_before.get("sm_clock_mhz"),
        sm_clock_after=snap_after.get("sm_clock_mhz"),
        power_w=snap_after.get("power_w"),
        temp_c=snap_after.get("temp_c"),
        throttle=snap_after.get("throttle"),
        drift_pct=round(drift_pct, 3) if drift_pct is not None else None,
        stability=stability_grade(latency_stats["cv_pct"]),
        warmup_iters=warmup_iters,
        repeats_fps=[round(v, 3) for v in fps_repeats],
        repeats_latency_ms=[round(v, 4) for v in latency_repeats],
        warmup_seconds=round(warmup_seconds, 2),
    )


def measure_pure(
    net,
    x: torch.Tensor,
    device: str,
    *,
    model_name: str,
    weights: str,
    runs: int,
    repeats: int,
    dist_runs: int,
    warmup_seconds: float,
    monitor: GpuMonitor,
) -> Measurement:
    net.eval()
    batch = x.shape[0]
    cuda = x.is_cuda
    call = lambda: net(x)
    warm_iters, warm_seconds, snap_before = warmup_with_clock_check(
        call, device, warmup_seconds, monitor, max_iters=5000, inference=True
    )
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)

    latency_repeats, fps_repeats, gpu_repeats = [], [], []
    with torch.inference_mode():
        for _ in range(repeats):
            sync(device)
            if cuda:
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record()
            t0 = time.perf_counter()
            for _ in range(runs):
                net(x)
            if cuda:
                ev1.record()
                sync(device)
            wall_ms = (time.perf_counter() - t0) * 1000.0 / runs
            latency_repeats.append(wall_ms)
            fps_repeats.append(batch * 1000.0 / wall_ms)
            if cuda:
                gpu_repeats.append(ev0.elapsed_time(ev1) / runs)

    snap_after = monitor.snapshot()
    iter_times = pure_distribution(net, x, dist_runs, cuda)
    peak = torch.cuda.max_memory_allocated(device) / 1024**2 if cuda else None
    result = build_measurement(
        model_name=model_name,
        weights=weights,
        mode="pure",
        batch=batch,
        latency_repeats=latency_repeats,
        fps_repeats=fps_repeats,
        warmup_iters=warm_iters,
        warmup_seconds=warm_seconds,
        snap_before=snap_before,
        snap_after=snap_after,
        gpu_repeats=gpu_repeats,
        iter_times=iter_times,
        peak_mem_mb=peak,
    )
    if iter_times:
        result.iter_p99_ms = round(float(np.percentile(iter_times, 99)), 4)
    return result


def measure_graph(
    net,
    x: torch.Tensor,
    device: str,
    *,
    model_name: str,
    weights: str,
    runs: int,
    repeats: int,
    dist_runs: int,
    warmup_seconds: float,
    monitor: GpuMonitor,
) -> Measurement:
    """CUDA Graph 捕获 net(x) 后重放，剔除 Python / kernel launch 开销。."""
    if not x.is_cuda:
        raise RuntimeError("CUDA Graph 仅在 CUDA 设备上可用")
    net.eval()
    batch = x.shape[0]

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side), torch.inference_mode():
        for _ in range(30):
            net(x)
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.inference_mode(), torch.cuda.graph(graph):
        net(x)

    call = lambda: graph.replay()
    warm_iters, warm_seconds, snap_before = warmup_with_clock_check(
        call, device, warmup_seconds, monitor, max_iters=5000
    )
    torch.cuda.reset_peak_memory_stats(device)

    latency_repeats, fps_repeats, gpu_repeats = [], [], []
    for _ in range(repeats):
        sync(device)
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        t0 = time.perf_counter()
        for _ in range(runs):
            graph.replay()
        ev1.record()
        sync(device)
        wall_ms = (time.perf_counter() - t0) * 1000.0 / runs
        latency_repeats.append(wall_ms)
        fps_repeats.append(batch * 1000.0 / wall_ms)
        gpu_repeats.append(ev0.elapsed_time(ev1) / runs)

    snap_after = monitor.snapshot()
    iter_times = []
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(dist_runs)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(dist_runs)]
    for i in range(dist_runs):
        starts[i].record()
        graph.replay()
        ends[i].record()
    torch.cuda.synchronize()
    iter_times = [s.elapsed_time(e) for s, e in zip(starts, ends)]
    peak = torch.cuda.max_memory_allocated(device) / 1024**2

    result = build_measurement(
        model_name=model_name,
        weights=weights,
        mode="graph",
        batch=batch,
        latency_repeats=latency_repeats,
        fps_repeats=fps_repeats,
        warmup_iters=warm_iters,
        warmup_seconds=warm_seconds,
        snap_before=snap_before,
        snap_after=snap_after,
        gpu_repeats=gpu_repeats,
        iter_times=iter_times,
        peak_mem_mb=peak,
    )
    if iter_times:
        result.iter_p99_ms = round(float(np.percentile(iter_times, 99)), 4)
    del graph
    return result


def measure_e2e(
    model,
    source,
    batch: int,
    device: str,
    *,
    model_name: str,
    weights: str,
    imgsz: int,
    conf: float,
    iou: float,
    max_det: int,
    half: bool,
    runs: int,
    repeats: int,
    dist_runs: int,
    warmup_seconds: float,
    monitor: GpuMonitor,
) -> Measurement:
    kwargs = {"imgsz": imgsz, "conf": conf, "iou": iou, "max_det": max_det, "verbose": False, "device": device}
    if half:
        kwargs["quantize"] = 16  # 等价于旧版 half=True，避免 deprecation warning
    call = lambda: model.predict(source, **kwargs)

    warm_iters, warm_seconds, snap_before = warmup_with_clock_check(
        call, device, warmup_seconds, monitor, max_iters=2000
    )
    if is_cuda(device):
        torch.cuda.reset_peak_memory_stats(device)

    latency_repeats, fps_repeats = [], []
    for _ in range(repeats):
        sync(device)
        t0 = time.perf_counter()
        for _ in range(runs):
            call()
        sync(device)
        wall_ms = (time.perf_counter() - t0) * 1000.0 / runs
        latency_repeats.append(wall_ms)
        fps_repeats.append(batch * 1000.0 / wall_ms)

    snap_after = monitor.snapshot()

    iter_times, detections = [], []
    for _ in range(dist_runs):
        t0 = time.perf_counter()
        results = call()
        iter_times.append((time.perf_counter() - t0) * 1000.0)
        detections.append(sum(len(r.boxes) for r in results))
    avg_det = float(np.mean(detections)) / batch if detections else None
    peak = torch.cuda.max_memory_allocated(device) / 1024**2 if is_cuda(device) else None

    result = build_measurement(
        model_name=model_name,
        weights=weights,
        mode="e2e",
        batch=batch,
        latency_repeats=latency_repeats,
        fps_repeats=fps_repeats,
        warmup_iters=warm_iters,
        warmup_seconds=warm_seconds,
        snap_before=snap_before,
        snap_after=snap_after,
        iter_times=iter_times,
        avg_det=avg_det,
        peak_mem_mb=peak,
    )
    if iter_times:
        result.iter_p99_ms = round(float(np.percentile(iter_times, 99)), 4)
    return result


# =============================================================================
# 结果输出
# =============================================================================
def result_row(measurement: Measurement, model_result: ModelResult) -> dict:
    row = asdict(measurement)
    row["params_m"] = model_result.params_m
    row["gflops"] = model_result.gflops
    row["repeats_fps"] = ";".join(f"{v:.3f}" for v in measurement.repeats_fps)
    row["repeats_latency_ms"] = ";".join(f"{v:.4f}" for v in measurement.repeats_latency_ms)
    return row


def write_csv(path: Path, models: list[ModelResult]) -> None:
    fields = [
        "model",
        "weights",
        "mode",
        "batch",
        "params_m",
        "gflops",
        "fps",
        "fps_std",
        "fps_cv_pct",
        "latency_ms",
        "latency_std",
        "latency_cv_pct",
        "per_image_ms",
        "gpu_ms",
        "gpu_share_pct",
        "iter_p50_ms",
        "iter_p95_ms",
        "iter_p99_ms",
        "avg_det",
        "peak_mem_mb",
        "sm_clock_before",
        "sm_clock_after",
        "power_w",
        "temp_c",
        "throttle",
        "drift_pct",
        "stability",
        "warmup_iters",
        "warmup_seconds",
        "repeats_fps",
        "repeats_latency_ms",
    ]
    rows = [result_row(m, mr) for mr in models for m in mr.measurements]
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def write_markdown(
    path: Path, env: dict, args: argparse.Namespace, models: list[ModelResult], warnings: list[str]
) -> None:
    lines: list[str] = []
    lines.append("# YOLO 检测模型 FPS 基准测试报告")
    lines.append("")
    lines.append(f"生成时间：{env['timestamp']}　|　主机：{env['hostname']}")
    lines.append("")

    lines.append("## 1. 测试环境")
    lines.append("")
    lines.append("| 项目 | 值 |")
    lines.append("| --- | --- |")
    env_keys = [
        ("GPU", "gpu"),
        ("GPU 显存 (GB)", "gpu_vram_gb"),
        ("GPU 驱动", "gpu_driver"),
        ("CUDA 版本", "torch_cuda"),
        ("cuDNN", "cudnn"),
        ("PyTorch", "torch"),
        ("Ultralytics", "ultralytics"),
        ("Python", "python"),
        ("操作系统", "platform"),
        ("CPU", "cpu"),
        ("CPU 线程", "torch_threads"),
        ("进程高优先级", "process_high_priority"),
        ("测量前系统 CPU 占用 (%)", "cpu_load_pct"),
        ("电源方案", "power_scheme"),
        ("GPU 最大 SM 时钟 (MHz)", "gpu_max_sm_clock_mhz"),
        ("GPU 功耗上限 (W)", "gpu_power_limit_w"),
    ]
    for label, key in env_keys:
        if key in env and env[key] is not None:
            value = env[key]
            if isinstance(value, bool):
                value = "是" if value else "否"
            lines.append(f"| {label} | {value} |")
    lines.append("")

    lines.append("## 2. 测量协议")
    lines.append("")
    lines.append(
        f"- **输入尺寸**：{args.imgsz} × {args.imgsz}；**精度**：{args.precision.upper()}；"
        f"**设备**：`{args.device}`；**batch**：{args.batch_sizes}。"
    )
    lines.append(f"- **预热**：≥ {args.warmup:.1f} s 且 ≥ 30 次迭代；若 SM 时钟低于最大值的 70%，自动补一轮预热。")
    lines.append(
        f"- **重复**：{args.repeats} 轮独立重复；纯前向/Graph 每轮 {args.runs} 次，端到端每轮 {args.e2e_runs} 次。"
    )
    lines.append("- **主指标**：各轮延迟中位数 L；`FPS = batch × 1000 / L`；单图等效延迟 `L / batch`。")
    lines.append("- **标准差 / CV**：对各轮 FPS 与延迟分别计算；CV 越小越稳定（<1% 优秀，<3% 良好，<5% 可接受）。")
    lines.append(
        "- **pure（Eager 前向）**：只调用 `net(x)`，不含前处理/NMS/Results 封装；"
        "包含 PyTorch Python 调度与 kernel launch 开销。"
    )
    lines.append(
        "- **graph（CUDA Graph）**：捕获 `net(x)` 后重放，剔除 Python/launch 开销，衡量 GPU 计算上限；仅 CUDA 可用。"
    )
    lines.append(
        "- **Event ms**：CUDA Event 测得的 GPU 流时间；Eager 前向若 CPU 启动跟不上，"
        "会包含 kernel 之间的空闲间隙；CUDA Graph 的 Event 时间即 GPU 执行时间。"
    )
    lines.append(
        "- **e2e（端到端）**：`model.predict()`，含 letterbox、归一化、H2D、前向、NMS、"
        "Results 封装；不含磁盘读图/JPEG 解码（图片已预加载）。"
    )
    lines.append(
        "- **注意**：e2e 包含 CPU 前处理与 H2D，在 Windows 动态调频下 GPU 可能间歇降频，"
        "CV 偏高属于正常现象；模型结构对比请以 pure/graph 为主，e2e 作为部署参考。"
    )
    lines.append("- **检测数**：端到端每图平均检测框数（受 conf/iou/max_det 与输入图片影响）。")
    lines.append(f"- **端到端阈值**：conf={args.conf}，iou={args.iou}，max_det={args.max_det}。")
    lines.append(
        f"- **输入**：pure/graph 为固定随机张量；e2e 为真实图片 `{env.get('image_dir') or '无'}`"
        f"（{env.get('e2e_resize', 'square')} 预处理），共 {env.get('image_count', 0)} 张。"
    )
    lines.append(
        "- **cuDNN benchmark**：{}；**cuDNN TF32**：{}。".format(
            env.get("cudnn_benchmark"), env.get("cudnn_allow_tf32")
        )
    )
    lines.append("- **CPU 侧**：eager 前向受 Python/CPU 调度影响显著；测量前请关闭 QQ、浏览器、同步盘等后台程序。")
    lines.append("- 所有数值为同一进程、同一 GPU、连续测量；模型按列表顺序执行。")
    lines.append("")

    lines.append("## 3. 结果")
    lines.append("")
    mode_counter = 0
    for mode in [m for m in ("pure", "graph", "e2e") if any(x.mode == m for mr in models for x in mr.measurements)]:
        mode_counter += 1
        lines.append(f"### 3.{mode_counter} {MODE_LABELS[mode]}")
        lines.append("")
        lines.append(
            "| 模型 | Params (M) | GFLOPs | Batch | 延迟 (ms) | FPS | FPS std | 延迟 CV (%) | Event ms | 检测数 | 每图 ms | 稳定 |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
        for mr in models:
            rows = sorted([m for m in mr.measurements if m.mode == mode], key=lambda m: m.batch)
            for m in rows:
                lines.append(
                    f"| {mr.name} | {fmt(mr.params_m, 2)} | {fmt(mr.gflops, 2)} | {m.batch} | "
                    f"{m.latency_ms:.3f} | {m.fps:.1f} | {m.fps_std:.1f} | {m.latency_cv_pct:.2f} | "
                    f"{fmt(m.gpu_ms, 3)} | {fmt(m.avg_det, 2)} | {m.per_image_ms:.3f} | {m.stability} |"
                )
        lines.append("")

    # 基线对比
    baseline_name = args.baseline
    if not baseline_name:
        baseline_name = next((mr.name for mr in models if "基线" in mr.name or "baseline" in mr.name.lower()), None)
    if baseline_name:
        baseline = next((mr for mr in models if mr.name == baseline_name), None)
        if baseline:
            lines.append("## 4. 相对基线速度")
            lines.append("")
            lines.append(f"基线：**{baseline.name}**。数值 > 1 表示比基线快。")
            lines.append("")
            batches = sorted({m.batch for mr in models for m in mr.measurements if m.mode in {"pure", "e2e"}})
            columns = [(mode, batch) for batch in batches for mode in ("pure", "e2e")]
            lines.append(
                "| 模型 | "
                + " | ".join(f"{'纯前向' if mode == 'pure' else '端到端'} bs={batch}" for mode, batch in columns)
                + " |"
            )
            lines.append("| --- | " + " | ".join("---:" for _ in columns) + " |")
            for mr in models:
                cells = []
                for mode, batch in columns:
                    current = next((m for m in mr.measurements if m.mode == mode and m.batch == batch), None)
                    base = next((m for m in baseline.measurements if m.mode == mode and m.batch == batch), None)
                    cells.append(f"{current.fps / base.fps:.3f}×" if current and base and base.fps else "—")
                lines.append(f"| {mr.name} | " + " | ".join(cells) + " |")
            lines.append("")

    lines.append("## 5. 稳定性诊断")
    lines.append("")
    lines.append("| 模型 | 模式 | Batch | 延迟 CV (%) | 首末轮漂移 (%) | SM 时钟 (前→后) | 功耗/温度 | 判定 |")
    lines.append("| --- | --- | ---: | ---: | ---: | --- | --- | --- |")
    mode_order = {"pure": 0, "graph": 1, "e2e": 2}
    for mr in models:
        for m in sorted(mr.measurements, key=lambda x: (mode_order.get(x.mode, 9), x.batch)):
            clock = f"{m.sm_clock_before or '—'} → {m.sm_clock_after or '—'} MHz"
            power = f"{fmt(m.power_w, 1)} W / {fmt(m.temp_c, 0)} °C"
            if m.throttle and m.throttle != "无":
                power += f" / {m.throttle}"
            lines.append(
                f"| {mr.name} | {MODE_LABELS.get(m.mode, m.mode)} | {m.batch} | {m.latency_cv_pct:.2f} | "
                f"{fmt(m.drift_pct, 2)} | {clock} | {power} | {m.stability} |"
            )
    lines.append("")

    if warnings:
        lines.append("## 6. 警告与说明")
        lines.append("")
        for warning in dict.fromkeys(warnings):
            lines.append(f"- {warning}")
        lines.append("")

    lines.append("## 7. 复现")
    lines.append("")
    lines.append("```bash")
    lines.append(env.get("command") or ("python " + " ".join([Path(sys.argv[0]).name, *sys.argv[1:]])))
    lines.append("```")
    lines.append("")
    lines.append(
        "论文中建议注明：PyTorch eager / CUDA Graph / 端到端 三种口径，"
        "并报告 3 次独立运行的中位数；若与 TensorRT 等部署框架对比，需另行说明。"
    )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_json(path: Path, env: dict, args: argparse.Namespace, models: list[ModelResult], warnings: list[str]) -> None:
    payload = {
        "schema": "yolo-fps-benchmark/1",
        "created": env["timestamp"],
        "environment": env,
        "config": {k: v for k, v in vars(args).items()},
        "models": [
            {
                **{k: v for k, v in asdict(mr).items() if k != "measurements"},
                "measurements": [asdict(m) for m in mr.measurements],
            }
            for mr in models
        ],
        "warnings": list(dict.fromkeys(warnings)),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


# =============================================================================
# 命令行
# =============================================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="YOLO 检测模型 FPS 基准测试（论文级：多轮重复 + GPU 时钟监控 + 分口径报告）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--models", default=None, help="逗号分隔的模型名子串；默认全部")
    parser.add_argument("--batch-sizes", default=DEFAULT_BATCH_SIZES, help="逗号分隔，如 1,4,8")
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ)
    parser.add_argument("--device", default=None, help="cuda:0 / cpu；默认自动")
    parser.add_argument("--precision", choices=["fp32", "fp16"], default="fp32")
    parser.add_argument("--modes", default="pure,e2e", help="pure,e2e,graph 的任意组合")
    parser.add_argument(
        "--e2e-resize",
        choices=["square", "short", "none"],
        default="square",
        help="端到端输入预处理：square=直接缩放到 imgsz；short=短边缩放；none=原图",
    )
    parser.add_argument("--warmup", type=float, default=DEFAULT_WARMUP_SECONDS, help="warmup 秒数")
    parser.add_argument("--runs", type=int, default=DEFAULT_RUNS, help="纯前向每轮迭代数")
    parser.add_argument("--e2e-runs", type=int, default=DEFAULT_E2E_RUNS, help="端到端每轮迭代数")
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS, help="独立重复轮数")
    parser.add_argument("--dist-runs", type=int, default=DEFAULT_DIST_RUNS, help="逐次分布采样数")
    parser.add_argument("--dist-runs-e2e", type=int, default=DEFAULT_DIST_RUNS_E2E)
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF)
    parser.add_argument("--iou", type=float, default=DEFAULT_IOU)
    parser.add_argument("--max-det", type=int, default=DEFAULT_MAX_DET)
    parser.add_argument("--baseline", default=None, help="基线模型名；默认自动匹配含'基线'的模型")
    parser.add_argument("--out", default="benchmark_results", help="输出目录")
    parser.add_argument("--tag", default="", help="输出文件名后缀")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--quick", action="store_true", help="快速冒烟：小样本、短预热")
    parser.add_argument("--no-monitor", action="store_true", help="禁用 NVML 监控")
    parser.add_argument("--no-priority", action="store_true", help="不提升进程优先级")
    parser.add_argument("--list-models", action="store_true", help="列出模型后退出")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def select_models(query: str | None) -> dict[str, str]:
    if not query:
        return dict(DEFAULT_MODELS)
    parts = [part.strip().lower() for part in query.split(",") if part.strip()]
    selected = {
        name: path
        for name, path in DEFAULT_MODELS.items()
        if any(part in name.lower() or part in Path(path).stem.lower() for part in parts)
    }
    if not selected:
        available = "、".join(DEFAULT_MODELS)
        raise SystemExit(f"[FATAL] --models 没有匹配项：{query}\n可用模型：{available}")
    return selected


# =============================================================================
# 主流程
# =============================================================================
def main() -> int:
    args = parse_args()

    if args.list_models:
        print("可用模型：")
        for name, path in DEFAULT_MODELS.items():
            resolved = resolve_weights(path)
            print(f"  {'[OK]' if resolved.exists() else '[--]'} {pad(name, 18)} {resolved}")
        return 0

    if args.quick:
        args.warmup = min(args.warmup, 1.0)
        args.runs = min(args.runs, 50)
        args.e2e_runs = min(args.e2e_runs, 30)
        args.repeats = min(args.repeats, 3)
        args.dist_runs = min(args.dist_runs, 30)
        args.dist_runs_e2e = min(args.dist_runs_e2e, 20)

    if args.device is None:
        args.device = "cuda:0" if torch.cuda.is_available() else "cpu"
    cuda = is_cuda(args.device)
    half = args.precision == "fp16" and cuda
    if args.precision == "fp16" and not cuda:
        print("[WARN] CPU 不支持 fp16，自动使用 fp32")

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    valid_modes = {"pure", "e2e", "graph"}
    bad_modes = [m for m in modes if m not in valid_modes]
    if bad_modes:
        raise SystemExit(f"[FATAL] 未知模式：{bad_modes}，可选 {sorted(valid_modes)}")
    if "graph" in modes and not cuda:
        print("[WARN] 非 CUDA 设备，跳过 graph 模式")
        modes = [m for m in modes if m != "graph"]
    if not modes:
        raise SystemExit("[FATAL] 没有可执行的模式（graph 需要 CUDA）")

    batch_sizes = sorted({int(v) for v in args.batch_sizes.split(",") if v.strip()})
    if not batch_sizes or any(v <= 0 for v in batch_sizes):
        raise SystemExit("[FATAL] --batch-sizes 必须是正整数，如 1,8")
    if args.repeats < 1 or args.runs < 1 or args.e2e_runs < 1:
        raise SystemExit("[FATAL] --repeats / --runs / --e2e-runs 必须 >= 1")
    if args.warmup < 0:
        raise SystemExit("[FATAL] --warmup 必须 >= 0")
    if args.imgsz <= 0:
        raise SystemExit("[FATAL] --imgsz 必须 > 0")

    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = BASE_DIR / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if cuda:
        torch.cuda.manual_seed_all(args.seed)

    priority_set, priority_error = (False, "用户禁用") if args.no_priority else set_high_priority()
    if cuda:
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.set_device(gpu_index(args.device))

    monitor = GpuMonitor(gpu_index(args.device)) if (cuda and not args.no_monitor) else GpuMonitor(-1)
    if args.no_monitor:
        monitor.ok = False
        monitor.error = "用户禁用"

    env = collect_env(args.device, monitor, priority_set, priority_error)
    env["command"] = "python " + " ".join([Path(sys.argv[0]).name, *sys.argv[1:]])
    idle_snapshot = monitor.snapshot()
    if idle_snapshot:
        env["gpu_idle_clock_mhz"] = idle_snapshot.get("sm_clock_mhz")

    models = select_models(args.models)
    missing = [name for name, path in models.items() if not resolve_weights(path).exists()]
    for name in missing:
        print(f"[SKIP] {name}: 权重不存在 {resolve_weights(models[name])}")

    images, image_dir = find_images(max(batch_sizes), args.e2e_resize, args.imgsz) if "e2e" in modes else ([], None)
    if images:
        env["image_dir"] = str(image_dir)
        env["image_count"] = len(images)
        env["e2e_resize"] = args.e2e_resize
    else:
        env["image_dir"] = None
        env["image_count"] = 0
        env["e2e_resize"] = args.e2e_resize

    warnings: list[str] = []
    cpu_load = system_cpu_load()
    if cpu_load is not None:
        env["cpu_load_pct"] = round(cpu_load, 1)
        if cpu_load > 30:
            warnings.append(
                f"测量前系统 CPU 占用约 {cpu_load:.0f}%，会放大 PyTorch eager 的 Python/launch 抖动；"
                "建议关闭后台程序后重测。"
            )
    apps = gpu_compute_apps() if cuda else []
    if apps:
        warnings.append(
            "检测到其他 GPU 进程（可能引入抖动）：" + "、".join(apps[:6]) + (" 等" if len(apps) > 6 else "")
        )
    scheme_high = is_high_performance_scheme(env.get("power_scheme"))
    if scheme_high is False:
        warnings.append(f"Windows 电源方案不是高性能/卓越性能：{env.get('power_scheme')}；建议切换后再测。")
    if cuda and not monitor.ok:
        warnings.append(f"NVML 监控不可用（{monitor.error}），无法记录 GPU 时钟/功耗/降频原因。")
    if not cuda:
        warnings.append("未使用 CUDA，FPS 为 CPU 结果，不能与 GPU 论文结果直接比较。")
    if "e2e" in modes and not images:
        warnings.append(
            f"未找到真实图片（候选目录：{', '.join(str(p) for p in IMAGE_DIR_CANDIDATES)}），端到端模式跳过。"
        )
    if any(b > len(images) for b in batch_sizes) and "e2e" in modes:
        warnings.append(f"图片数 {len(images)} 小于部分 batch，相关端到端配置将跳过。")
    if not cuda:
        args.runs = min(args.runs, 50)
        args.e2e_runs = min(args.e2e_runs, 20)
        args.repeats = min(args.repeats, 3)

    print("=" * 96)
    print("YOLO FPS Benchmark")
    for key in ("gpu", "gpu_driver", "torch", "torch_cuda", "cudnn", "ultralytics", "python", "platform"):
        if env.get(key) is not None:
            print(f"  {pad(key, 14)}: {env[key]}")
    print(f"  {pad('device', 14)}: {args.device}")
    print(f"  {pad('precision', 14)}: {args.precision}")
    print(f"  {pad('modes', 14)}: {', '.join(modes)}")
    print(f"  {pad('batch_sizes', 14)}: {batch_sizes}")
    print(f"  {pad('images', 14)}: {len(images)} ({image_dir})")
    print(f"  {pad('warmup', 14)}: {args.warmup:.1f} s")
    print(f"  {pad('repeats', 14)}: {args.repeats}")
    print("=" * 96)

    results: list[ModelResult] = []
    gc.disable()
    try:
        for name, weight_path in models.items():
            path = resolve_weights(weight_path)
            if not path.exists():
                continue
            print(f"\n>>> {name}")
            model = None
            net = None
            try:
                model = YOLO(str(path))
                try:
                    model.fuse()
                except Exception as exc:
                    warnings.append(f"{name}: fuse() 失败，按未融合模型测量（{type(exc).__name__}: {exc}）")
                net = model.model.to(args.device).eval()
                params_m = sum(p.numel() for p in net.parameters()) / 1e6
                try:
                    flops = float(get_flops(net, args.imgsz))
                except Exception as exc:
                    flops = None
                    warnings.append(f"{name}: GFLOPs 计算失败（{type(exc).__name__}: {exc}）")
                if half:
                    net.half()
                model_result = ModelResult(
                    name=name,
                    weights=str(path),
                    params_m=round(params_m, 3),
                    gflops=round(flops, 2) if flops else None,
                )
                print(
                    f"    Params {params_m:.2f} M | GFLOPs {fmt(model_result.gflops, 2)} | dtype "
                    f"{'fp16' if half else 'fp32'}"
                )

                for batch in batch_sizes:
                    x = make_pure_input(batch, args.imgsz, args.device, half, args.seed)
                    if "pure" in modes:
                        try:
                            measurement = measure_pure(
                                net,
                                x,
                                args.device,
                                model_name=name,
                                weights=str(path),
                                runs=args.runs,
                                repeats=args.repeats,
                                dist_runs=args.dist_runs,
                                warmup_seconds=args.warmup,
                                monitor=monitor,
                            )
                            model_result.measurements.append(measurement)
                            print_measurement(measurement)
                        except Exception as exc:
                            warnings.append(f"{name} pure bs={batch} 失败：{type(exc).__name__}: {exc}")
                            if args.verbose:
                                traceback.print_exc()
                    if "graph" in modes and cuda:
                        try:
                            measurement = measure_graph(
                                net,
                                x,
                                args.device,
                                model_name=name,
                                weights=str(path),
                                runs=args.runs,
                                repeats=args.repeats,
                                dist_runs=args.dist_runs,
                                warmup_seconds=args.warmup,
                                monitor=monitor,
                            )
                            model_result.measurements.append(measurement)
                            print_measurement(measurement)
                        except Exception as exc:
                            warnings.append(f"{name} CUDA Graph bs={batch} 失败（已跳过）：{type(exc).__name__}: {exc}")
                            if args.verbose:
                                traceback.print_exc()
                    del x

                if "e2e" in modes and images:
                    for batch in batch_sizes:
                        if batch > len(images):
                            print(f"    [SKIP] e2e bs={batch}: 图片不足")
                            continue
                        source = images[0] if batch == 1 else images[:batch]
                        try:
                            measurement = measure_e2e(
                                model,
                                source,
                                batch,
                                args.device,
                                model_name=name,
                                weights=str(path),
                                imgsz=args.imgsz,
                                conf=args.conf,
                                iou=args.iou,
                                max_det=args.max_det,
                                half=half,
                                runs=args.e2e_runs,
                                repeats=args.repeats,
                                dist_runs=args.dist_runs_e2e,
                                warmup_seconds=args.warmup,
                                monitor=monitor,
                            )
                            model_result.measurements.append(measurement)
                            print_measurement(measurement)
                        except Exception as exc:
                            warnings.append(f"{name} e2e bs={batch} 失败：{type(exc).__name__}: {exc}")
                            if args.verbose:
                                traceback.print_exc()

                results.append(model_result)
            except Exception as exc:
                warnings.append(f"{name} 加载/测量失败：{type(exc).__name__}: {exc}")
                if args.verbose:
                    traceback.print_exc()
                results.append(ModelResult(name=name, weights=str(path), error=str(exc)))
            finally:
                del model, net
                gc.collect()
                if cuda:
                    torch.cuda.empty_cache()
    finally:
        gc.enable()
        monitor.close()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = f"fps_{stamp}" + (f"_{args.tag}" if args.tag else "")
    csv_path = out_dir / f"{stem}.csv"
    json_path = out_dir / f"{stem}.json"
    md_path = out_dir / f"{stem}.md"
    write_csv(csv_path, results)
    write_json(json_path, env, args, results, warnings)
    write_markdown(md_path, env, args, results, warnings)

    print("\n" + "=" * 96)
    print("汇总（中位数；FPS = batch × 1000 / L）")
    print("=" * 96)
    print(
        f"{pad('模型', 18)}{pad('模式', 12)}{pad('Batch', 7)}{pad('延迟(ms)', 12)}"
        f"{pad('FPS', 10)}{pad('CV(%)', 9)}{pad('Event(ms)', 11)}稳定"
    )
    print("-" * 96)
    for model_result in results:
        for measurement in sorted(model_result.measurements, key=lambda m: (m.mode, m.batch)):
            print(
                f"{pad(model_result.name, 18)}"
                f"{pad(MODE_LABELS.get(measurement.mode, measurement.mode), 12)}"
                f"{pad(measurement.batch, 7)}"
                f"{pad(f'{measurement.latency_ms:.3f}', 12)}"
                f"{pad(f'{measurement.fps:.1f}', 10)}"
                f"{pad(f'{measurement.latency_cv_pct:.2f}', 9)}"
                f"{pad(fmt(measurement.gpu_ms, 3), 10)}"
                f"{measurement.stability}"
            )
        if model_result.error:
            print(f"{pad(model_result.name, 18)}ERROR: {model_result.error}")
    print("-" * 96)

    if warnings:
        print("\n警告 / 说明：")
        for warning in dict.fromkeys(warnings):
            print(f"  - {warning}")

    print(f"\n结果已保存：\n  {csv_path}\n  {json_path}\n  {md_path}")
    return 0


def print_measurement(measurement: Measurement) -> None:
    print(
        f"    [{MODE_LABELS.get(measurement.mode, measurement.mode)}] bs={measurement.batch:<2} "
        f"{measurement.fps:7.1f} FPS | {measurement.latency_ms:7.3f} ms | "
        f"CV {measurement.latency_cv_pct:5.2f}% | SM {measurement.sm_clock_before or '—'}→"
        f"{measurement.sm_clock_after or '—'} MHz | {measurement.stability}"
    )


if __name__ == "__main__":
    raise SystemExit(main())
