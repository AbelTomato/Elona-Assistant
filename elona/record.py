"""录制：把一次真实运行落成可回放的样本。

产物结构：

    runs/<name>/
        meta.json           串号、视口、模板表哈希、开始时间、是否完整
        frames/000001.png   原始截图（不裁不缩放）
        frames.jsonl        每帧一行：{index, ts, frame, obs, action, note}

原则：
- 录原始截图，不录归一化后的图——否则视口算法一改，旧样本就废了。
- 每帧写完立刻 flush：录制途中断电/崩溃时，已写的行仍然可读，只是 meta 里
  `complete` 保持 false，回放时能看出这是半截样本。
- `index` 从 1 开始，与 PNG 文件名对齐，方便人对着文件说话。
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np

from .models import Action, Observation

VERSION = 1
FRAME_DIGITS = 6


class RecordError(RuntimeError):
    """录制目录不可用或写盘失败。"""


def templates_digest(assets: Path) -> str:
    """`templates.json` 的 sha256 前 16 位：阈值一改，样本里立刻能看出来。"""
    index = Path(assets) / "templates.json"
    try:
        return hashlib.sha256(index.read_bytes()).hexdigest()[:16]
    except OSError:
        return ""


def frame_name(index: int) -> str:
    return f"frames/{index:0{FRAME_DIGITS}d}.png"


class Recorder:
    """一次录制的写端。`open` → 多次 `add` → `close`。"""

    def __init__(self, root: Path, name: str, *, overwrite: bool = False) -> None:
        self.dir = Path(root) / name
        self.frames = self.dir / "frames"
        self.overwrite = overwrite
        self._handle = None
        self._meta: dict = {}
        self._count = 0

    def __enter__(self) -> Recorder:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @property
    def count(self) -> int:
        return self._count

    def open(self, meta: dict) -> None:
        """建目录、写 meta 头。目录里有东西且没开 overwrite 就拒绝，避免覆盖旧样本。"""
        if self._handle is not None:
            raise RecordError("recorder 已经打开过")
        if self.dir.exists() and any(self.dir.iterdir()) and not self.overwrite:
            raise RecordError(f"{self.dir} 已有内容：换个 --name，或显式 overwrite")
        self.frames.mkdir(parents=True, exist_ok=True)
        self._meta = dict(meta)
        self._meta.update(
            {
                "version": VERSION,
                "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "frames": 0,
                "complete": False,
            }
        )
        self._write_meta()
        self._handle = (self.dir / "frames.jsonl").open("w", encoding="utf-8", newline="\n")
        self._count = 0

    def add(
        self, image: np.ndarray, obs: Observation, action: Action | None = None, *, note: str = ""
    ) -> int:
        """落一帧，返回该帧编号（从 1 开始）。"""
        if self._handle is None:
            raise RecordError("先 open 再 add")
        self._count += 1
        relative = frame_name(self._count)
        path = self.dir / relative
        # 用 imencode + write_bytes 而不是 imwrite：Windows 下 imwrite 遇到中文路径会静默失败
        ok, buffer = cv2.imencode(".png", image)
        if not ok:
            raise RecordError(f"截图编码失败：{path.name}")
        path.write_bytes(buffer.tobytes())
        record = {
            "index": self._count,
            "ts": obs.ts,
            "frame": relative,
            "obs": obs.to_dict(),
            "action": action.to_dict() if action is not None else None,
            "note": note,
        }
        self._handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._handle.flush()
        return self._count

    def close(self) -> Path:
        """收尾并返回样本目录。重复调用安全。"""
        if self._handle is not None:
            self._handle.close()
            self._handle = None
            self._meta.update(
                {
                    "frames": self._count,
                    "complete": True,
                    "ended": time.strftime("%Y-%m-%dT%H:%M:%S"),
                }
            )
            self._write_meta()
        return self.dir

    def update_meta(self, **fields) -> None:
        """补写 meta 字段（例如第一帧才知道的视口），立刻落盘。"""
        if self._handle is None:
            raise RecordError("先 open 再改 meta")
        self._meta.update(fields)
        self._write_meta()

    def _write_meta(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "meta.json").write_text(
            json.dumps(self._meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


def load_sample(dir: Path) -> tuple[dict, list[dict]]:
    """读 meta + 全部帧索引；`obs` / `action` 已反序列化成对象。"""
    root = Path(dir)
    meta_path = root / "meta.json"
    index_path = root / "frames.jsonl"
    if not meta_path.is_file() or not index_path.is_file():
        raise RecordError(f"{root} 不是完整样本：缺 meta.json 或 frames.jsonl")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    records: list[dict] = []
    for line in index_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        raw["obs"] = Observation.from_dict(raw["obs"])
        raw["action"] = Action.from_dict(raw["action"]) if raw.get("action") else None
        records.append(raw)
    return meta, records


def read_frame(path: Path) -> np.ndarray:
    """读一帧原始截图。

    用 `imdecode` 而不是 `imread`：Windows 下 `imread` 遇到非 ASCII 路径会返回 None，
    和"文件坏了"没法区分。
    """
    try:
        buffer = np.fromfile(str(path), dtype=np.uint8)
        image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    except (OSError, cv2.error) as exc:
        raise RecordError(f"图片读不出来：{path}") from exc
    if image is None:
        raise RecordError(f"图片读不出来：{path}")
    return image


def iter_frames(dir: Path):
    """逐帧产出 `(record, image)`：大样本不一次性吃内存。"""
    root = Path(dir)
    _, records = load_sample(root)
    for record in records:
        try:
            image = read_frame(root / record["frame"])
        except RecordError as exc:
            raise RecordError(f"第 {record['index']} 帧缺图：{exc}") from exc
        yield record, image
