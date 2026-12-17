"""Colab / 新版 torchvision (0.29+) 兼容视频写出共享模块。

用途:
- 上游 minWM/minwm/engine/inferencer.py:430-436 的 ResultWriter._save_video
  直接导入 torchvision.io.write_video，而新版 torchvision (如 Colab 0.29.1+cu130)
  已移除该接口。
- 本模块在不修改 ./minWM/ 的前提下，提供统一的 RGB uint8 视频写出函数与
  ResultWriter._save_video 薄补丁：
    1) 若 torchvision.io.write_video 可导入则保留原行为；
    2) 否则按顺序回退: imageio (imageio_ffmpeg) -> av -> ffmpeg 子进程 -> cv2 (RGB->BGR)；
    3) 严格保持帧顺序、分辨率、fps 与 uint8 [0, 255] 色彩范围一致；
    4) 写入后强校验文件存在且非空；全部后端失败则直接抛错，严禁静默跳过。
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch


def _verify_nonempty_file(path: Path, backend: str) -> int:
    if not path.is_file():
        raise RuntimeError(f"[{backend}] 写出完成但目标文件不存在: {path}")
    size = path.stat().st_size
    if size <= 0:
        raise RuntimeError(f"[{backend}] 写出的视频文件为空 (0 bytes): {path}")
    return size


def write_video_rgb_uint8(frames_rgb: np.ndarray, path: str | Path, fps: int) -> str:
    """将 [F, H, W, 3] 的 RGB uint8 帧序列写为 mp4，返回实际命中的编码后端名称。"""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    arr = np.ascontiguousarray(frames_rgb)
    if arr.ndim != 4 or arr.shape[-1] != 3 or arr.dtype != np.uint8:
        raise ValueError(
            f"write_video_rgb_uint8 需要 [F, H, W, 3] uint8 RGB 数组，收到 shape={arr.shape}, dtype={arr.dtype}"
        )
    num_frames, height, width, _ = arr.shape
    if num_frames == 0:
        raise ValueError("write_video_rgb_uint8 收到空帧序列 (F=0)")
    fps_int = max(1, int(round(float(fps))))

    errors: list[str] = []

    # 1) 优先保留上游 torchvision.io.write_video 原行为（若当前版本仍提供）
    try:
        from torchvision.io import write_video as tv_write_video  # type: ignore

        tv_write_video(str(out_path), torch.from_numpy(arr), fps=fps_int)
        _verify_nonempty_file(out_path, "torchvision.io.write_video")
        return "torchvision.io.write_video"
    except Exception as exc:
        errors.append(f"torchvision.io.write_video: {type(exc).__name__}: {exc}")

    # 2) imageio + imageio_ffmpeg（显式 yuv420p 与 macro_block_size=1 保持精确分辨率）
    try:
        import imageio.v2 as imageio  # type: ignore

        with imageio.get_writer(
            str(out_path),
            fps=fps_int,
            codec="libx264",
            pixelformat="yuv420p",
            macro_block_size=1,
        ) as writer:
            for frame in arr:
                writer.append_data(frame)
        _verify_nonempty_file(out_path, "imageio(libx264)")
        return "imageio(libx264)"
    except Exception as exc:
        errors.append(f"imageio(libx264): {type(exc).__name__}: {exc}")

    # 3) PyAV (av)
    try:
        import av  # type: ignore

        container = av.open(str(out_path), mode="w")
        try:
            stream = container.add_stream("libx264", rate=fps_int)
            stream.width = width
            stream.height = height
            stream.pix_fmt = "yuv420p"
            for frame in arr:
                vf = av.VideoFrame.from_ndarray(frame, format="rgb24")
                for packet in stream.encode(vf):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        finally:
            container.close()
        _verify_nonempty_file(out_path, "av(libx264)")
        return "av(libx264)"
    except Exception as exc:
        errors.append(f"av(libx264): {type(exc).__name__}: {exc}")

    # 4) ffmpeg 子进程
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        try:
            cmd = [
                ffmpeg_bin,
                "-y",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{width}x{height}",
                "-r",
                str(fps_int),
                "-i",
                "-",
                "-an",
                "-vcodec",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(out_path),
            ]
            proc = subprocess.run(
                cmd,
                input=arr.tobytes(),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )
            if proc.returncode != 0:
                stderr_tail = proc.stderr.decode("utf-8", errors="replace")[-400:]
                raise RuntimeError(f"ffmpeg 退出码 {proc.returncode}: {stderr_tail}")
            _verify_nonempty_file(out_path, "ffmpeg_subprocess(libx264)")
            return "ffmpeg_subprocess(libx264)"
        except Exception as exc:
            errors.append(f"ffmpeg_subprocess(libx264): {type(exc).__name__}: {exc}")
    else:
        errors.append("ffmpeg_subprocess(libx264): FileNotFoundError: ffmpeg not found in PATH")

    # 5) OpenCV (cv2) — 务必做 RGB -> BGR 转换防偏色
    try:
        import cv2  # type: ignore

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vw = cv2.VideoWriter(str(out_path), fourcc, float(fps_int), (width, height))
        if not vw.isOpened():
            raise RuntimeError(f"cv2.VideoWriter 无法打开输出文件: {out_path}")
        try:
            for frame in arr:
                bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                vw.write(bgr)
        finally:
            vw.release()
        _verify_nonempty_file(out_path, "cv2(mp4v,RGB->BGR)")
        return "cv2(mp4v,RGB->BGR)"
    except Exception as exc:
        errors.append(f"cv2(mp4v,RGB->BGR): {type(exc).__name__}: {exc}")

    raise RuntimeError(
        "[ERROR] 所有视频编码后端均不可用或写出失败，拒绝静默跳过：\n  - "
        + "\n  - ".join(errors)
    )


def patch_result_writer_save_video(record: dict | None = None) -> None:
    """对上游 minwm.engine.inferencer.ResultWriter._save_video 打薄补丁（不修改 ./minWM/）。"""
    from minwm.engine.inferencer import ResultWriter

    def _compat_save_video(self, video: torch.Tensor, path: str) -> None:
        # 严格对齐上游 inferencer.py:435 转换：[F, C, H, W] in [0, 1] -> [F, H, W, 3] uint8 RGB
        frames_u8 = (
            (video * 255.0).clamp(0, 255).permute(0, 2, 3, 1).to(torch.uint8).cpu().numpy()
        )
        backend = write_video_rgb_uint8(frames_u8, path, fps=self.fps)
        size_kb = Path(path).stat().st_size / 1024.0
        if record is not None:
            record["video_encode_backend"] = backend
        print(
            f"[INFO] ResultWriter._save_video 命中编码后端: {backend} -> {path} ({size_kb:.1f} KiB)",
            flush=True,
        )

    ResultWriter._save_video = _compat_save_video  # type: ignore[method-assign]
