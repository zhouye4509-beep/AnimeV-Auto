from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


WIDTH = 1280
HEIGHT = 720
FPS = 25
FONT_NAME = "Alibaba Sans Heavy"
PRIMARY_YELLOW_ASS = "&H0000FFFF"
OUTLINE_BLACK_ASS = "&H00000000"


@dataclass(slots=True)
class SubtitleCue:
    start: float
    end: float
    text: str


@dataclass(slots=True)
class ClipTask:
    index: int
    image: Path
    audio: Path
    line: str
    output: Path
    word_boundaries: list[dict[str, Any]] | None = None


class RenderError(RuntimeError):
    pass


def find_ffmpeg() -> Path:
    candidates = [
        Path(r"D:\Avs-code\ffmpeg\bin\ffmpeg.exe"),
        Path(r"D:\ffmpeg\bin\ffmpeg.exe"),
        Path(r"C:\ffmpeg\bin\ffmpeg.exe"),
        Path.cwd() / "ffmpeg" / "bin" / "ffmpeg.exe",
        Path.cwd() / "bin" / "ffmpeg.exe",
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    found = shutil.which("ffmpeg")
    if found:
        return Path(found)

    raise FileNotFoundError(
        "未找到 ffmpeg。请安装 FFmpeg，或放到 D:\\Avs-code\\ffmpeg\\bin\\ffmpeg.exe。"
    )


def find_ffprobe(ffmpeg: Path) -> Path | None:
    probe_name = "ffprobe.exe" if os.name == "nt" else "ffprobe"
    sibling = ffmpeg.with_name(probe_name)
    if sibling.exists():
        return sibling

    found = shutil.which("ffprobe")
    return Path(found) if found else None


def run_process(args: list[str | os.PathLike[str]], *, label: str) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        [str(arg) for arg in args],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        tail = "\n".join(result.stderr.splitlines()[-20:])
        raise RenderError(f"{label} 失败，FFmpeg 原始报错最后 20 行：\n{tail}")
    return result


def get_audio_duration(audio: Path, ffmpeg: Path) -> float:
    ffprobe = find_ffprobe(ffmpeg)
    if ffprobe:
        result = subprocess.run(
            [
                str(ffprobe),
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(audio),
            ],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding="utf-8",
            errors="replace",
        )
        if result.returncode == 0:
            try:
                duration = float(result.stdout.strip())
                if duration > 0:
                    return duration
            except ValueError:
                pass

    result = run_process(
        [ffmpeg, "-i", audio, "-f", "null", "-"],
        label="读取音频时长",
    )
    for line in result.stderr.splitlines():
        if "Duration:" in line:
            raw = line.split("Duration:", 1)[1].split(",", 1)[0].strip()
            hours, minutes, seconds = raw.split(":")
            return int(hours) * 3600 + int(minutes) * 60 + float(seconds)

    raise RenderError(f"无法读取音频时长：{audio}")


def escape_ass_text(text: str) -> str:
    return (
        text.replace("\\", r"\\")
        .replace("{", r"\{")
        .replace("}", r"\}")
        .replace("\r", "")
        .replace("\n", "")
    )


def ass_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    centiseconds = int(round(seconds * 100))
    cs = centiseconds % 100
    total_seconds = centiseconds // 100
    sec = total_seconds % 60
    minutes = (total_seconds // 60) % 60
    hours = total_seconds // 3600
    return f"{hours}:{minutes:02d}:{sec:02d}.{cs:02d}"


def normalize_words(raw_boundaries: list[dict[str, Any]] | None) -> list[tuple[str, float]]:
    if not raw_boundaries:
        return []

    words: list[tuple[str, float]] = []
    for item in raw_boundaries:
        text = str(item.get("text") or item.get("word") or "").strip()
        if not text:
            continue

        offset = item.get("offset", item.get("Offset"))
        if offset is None:
            offset = item.get("time", item.get("start", 0))

        try:
            start = float(offset)
        except (TypeError, ValueError):
            start = 0.0

        # Edge-TTS metadata is commonly in 100-nanosecond ticks. Some wrappers
        # already return seconds, so only scale clearly-large offsets.
        if start > 10_000:
            start /= 10_000_000
        elif start > 1_000:
            start /= 1000

        words.append((text, start))

    return sorted(words, key=lambda pair: pair[1])


def split_text_fixed(text: str, *, max_chars: int = 22) -> list[str]:
    clean = "".join(text.split())
    if not clean:
        return [""]
    return [clean[i : i + max_chars] for i in range(0, len(clean), max_chars)]


def build_subtitle_cues(
    line: str,
    duration: float,
    raw_boundaries: list[dict[str, Any]] | None,
    *,
    max_chars: int = 22,
) -> list[SubtitleCue]:
    words = normalize_words(raw_boundaries)
    if not words:
        chunks = split_text_fixed(line, max_chars=max_chars)
        part = max(duration / max(len(chunks), 1), 0.25)
        return [
            SubtitleCue(i * part, min((i + 1) * part, duration), chunk)
            for i, chunk in enumerate(chunks)
        ]

    cues: list[SubtitleCue] = []
    bucket: list[str] = []
    bucket_start = words[0][1]

    for word, start in words:
        candidate = "".join(bucket) + word
        if bucket and len(candidate) > max_chars:
            cues.append(SubtitleCue(bucket_start, start, "".join(bucket)))
            bucket = [word]
            bucket_start = start
        else:
            bucket.append(word)

    if bucket:
        cues.append(SubtitleCue(bucket_start, duration, "".join(bucket)))

    fixed: list[SubtitleCue] = []
    for i, cue in enumerate(cues):
        next_start = cues[i + 1].start if i + 1 < len(cues) else duration
        end = max(cue.start + 0.2, min(cue.end, next_start, duration))
        fixed.append(SubtitleCue(min(cue.start, duration), end, cue.text))
    return fixed


def write_ass_file(path: Path, cues: Iterable[SubtitleCue]) -> None:
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {WIDTH}
PlayResY: {HEIGHT}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{FONT_NAME},44,{PRIMARY_YELLOW_ASS},{PRIMARY_YELLOW_ASS},{OUTLINE_BLACK_ASS},&H80000000,-1,0,0,0,100,100,0,0,1,3,0,2,40,40,50,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = [
        f"Dialogue: 0,{ass_time(cue.start)},{ass_time(cue.end)},Default,,0,0,50,,{escape_ass_text(cue.text)}"
        for cue in cues
        if cue.text
    ]
    path.write_text(header + "\n".join(events) + "\n", encoding="utf-8-sig")


def escape_ffmpeg_filter_path(path: Path) -> str:
    escaped = path.resolve().as_posix()
    escaped = escaped.replace("\\", "/")
    escaped = escaped.replace(":", r"\:")
    escaped = escaped.replace("'", r"\'")
    return escaped


def build_video_filter(scene_index: int, duration: float, ass_path: Path) -> str:
    total_frames = max(1, int(math.ceil(duration * FPS)))
    if scene_index % 2 == 1:
        y_expr = f"(ih-{HEIGHT})*n/{total_frames}"
    else:
        y_expr = f"(ih-{HEIGHT})*(1-n/{total_frames})"

    ass_escaped = escape_ffmpeg_filter_path(ass_path)
    return (
        f"scale={WIDTH}:-1,"
        f"crop={WIDTH}:{HEIGHT}:0:{y_expr},"
        f"fps={FPS},"
        f"subtitles='{ass_escaped}'"
    )


async def render_clip(task: ClipTask, ffmpeg: Path, temp_dir: Path) -> Path:
    duration = get_audio_duration(task.audio, ffmpeg)
    ass_path = temp_dir / f"scene_{task.index:04d}.ass"
    cues = build_subtitle_cues(task.line, duration, task.word_boundaries)
    write_ass_file(ass_path, cues)

    task.output.parent.mkdir(parents=True, exist_ok=True)
    vf = build_video_filter(task.index, duration, ass_path)
    args = [
        ffmpeg,
        "-y",
        "-loop",
        "1",
        "-t",
        f"{duration:.3f}",
        "-i",
        task.image,
        "-i",
        task.audio,
        "-vf",
        vf,
        "-r",
        str(FPS),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        "-movflags",
        "+faststart",
        task.output,
    ]
    await asyncio.to_thread(run_process, args, label=f"渲染第 {task.index} 幕")
    return task.output


def load_tasks(path: Path, output_dir: Path) -> list[ClipTask]:
    data = json.loads(path.read_text(encoding="utf-8"))
    scenes = data.get("scenes", data if isinstance(data, list) else [])
    if not isinstance(scenes, list):
        raise ValueError("任务 JSON 必须是数组，或包含 scenes 数组。")

    tasks: list[ClipTask] = []
    for i, item in enumerate(scenes, start=1):
        image = Path(item["image"])
        audio = Path(item["audio"])
        if not image.is_absolute():
            image = path.parent / image
        if not audio.is_absolute():
            audio = path.parent / audio

        output = item.get("output")
        output_path = Path(output) if output else output_dir / f"scene_{i:04d}.mp4"
        if not output_path.is_absolute():
            output_path = path.parent / output_path

        tasks.append(
            ClipTask(
                index=int(item.get("index", i)),
                image=image,
                audio=audio,
                line=str(item.get("line", "")),
                output=output_path,
                word_boundaries=item.get("word_boundaries"),
            )
        )
    return tasks


def write_concat_list(paths: list[Path], concat_path: Path) -> None:
    lines = []
    for path in paths:
        safe = path.resolve().as_posix().replace("'", r"'\''")
        lines.append(f"file '{safe}'")
    concat_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


async def assemble_clips(
    clips: list[Path],
    final_output: Path,
    ffmpeg: Path,
    temp_dir: Path,
) -> None:
    concat_path = temp_dir / "concat.txt"
    write_concat_list(clips, concat_path)
    final_output.parent.mkdir(parents=True, exist_ok=True)
    args = [
        ffmpeg,
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        concat_path,
        "-c",
        "copy",
        final_output,
    ]
    await asyncio.to_thread(run_process, args, label="合并总片")


async def render_batch(
    tasks: list[ClipTask],
    final_output: Path | None,
    *,
    keep_temp: bool,
    concurrency: int,
) -> None:
    ffmpeg = find_ffmpeg()
    semaphore = asyncio.Semaphore(max(1, concurrency))

    with tempfile.TemporaryDirectory(prefix="animev_auto_") as tmp:
        temp_dir = Path(tmp)

        async def guarded(task: ClipTask) -> Path:
            async with semaphore:
                return await render_clip(task, ffmpeg, temp_dir)

        clips = await asyncio.gather(*(guarded(task) for task in tasks))

        if final_output:
            await assemble_clips(clips, final_output, ffmpeg, temp_dir)

        if keep_temp:
            saved = Path.cwd() / "animev_temp_debug"
            saved.mkdir(exist_ok=True)
            for file in temp_dir.iterdir():
                shutil.copy2(file, saved / file.name)
            print(f"已保留临时字幕/清单：{saved}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="AnimeV-Auto 核心渲染脚本：4:3 图片转 16:9 动态漫剪，并烧录逐行字幕。"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    one = sub.add_parser("clip", help="渲染单幕片段")
    one.add_argument("--index", type=int, default=1, help="幕序号，奇数向下，偶数向上")
    one.add_argument("--image", required=True, type=Path, help="输入图片")
    one.add_argument("--audio", required=True, type=Path, help="输入音频")
    one.add_argument("--line", required=True, help="字幕文案")
    one.add_argument("--word-boundaries", type=Path, help="edge-tts WordBoundary JSON")
    one.add_argument("--output", required=True, type=Path, help="输出 MP4")
    one.add_argument("--keep-temp", action="store_true", help="保留 ASS 字幕调试文件")

    batch = sub.add_parser("batch", help="根据 JSON 批量渲染并可选合并")
    batch.add_argument("--tasks", required=True, type=Path, help="任务 JSON")
    batch.add_argument("--clips-dir", default=Path("rendered_clips"), type=Path, help="片段输出目录")
    batch.add_argument("--output", type=Path, help="合并后的最终 MP4")
    batch.add_argument("--concurrency", type=int, default=2, help="并发渲染数量")
    batch.add_argument("--keep-temp", action="store_true", help="保留 ASS 字幕和 concat 清单")
    return parser


def read_word_boundaries(path: Path | None) -> list[dict[str, Any]] | None:
    if not path:
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        return data.get("word_boundaries") or data.get("metadata")
    return None


async def async_main() -> None:
    args = build_parser().parse_args()

    if args.command == "clip":
        task = ClipTask(
            index=args.index,
            image=args.image,
            audio=args.audio,
            line=args.line,
            output=args.output,
            word_boundaries=read_word_boundaries(args.word_boundaries),
        )
        await render_batch([task], None, keep_temp=args.keep_temp, concurrency=1)
        print(f"单幕渲染完成：{task.output}")
        return

    if args.command == "batch":
        tasks = load_tasks(args.tasks, args.clips_dir)
        await render_batch(
            tasks,
            args.output,
            keep_temp=args.keep_temp,
            concurrency=args.concurrency,
        )
        print(f"批量渲染完成：{len(tasks)} 个片段")
        if args.output:
            print(f"总片输出：{args.output}")


def main() -> int:
    try:
        asyncio.run(async_main())
        return 0
    except Exception as exc:
        print(f"\n[AnimeV-Auto] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
