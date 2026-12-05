"""关节样本校验和双臂时间配对。此模块仅依赖 Python 标准库。"""

from dataclasses import dataclass
from math import isfinite
from typing import Sequence


JOINTS = (
    "shoulder_joint", "upperArm_joint", "foreArm_joint",
    "wrist1_joint", "wrist2_joint", "wrist3_joint",
)
ARMS = ("i5h", "i10h")
SIM_TOPICS = {arm: f"/aubo_lab_sim/{arm}/joint_states" for arm in ARMS}


@dataclass(frozen=True)
class Sample:
    receive_ns: int
    header_ns: int | None
    position_rad: tuple[float, ...]

    def time_ns(self, clock: str) -> int:
        if clock == "receive":
            return self.receive_ns
        if self.header_ns is None or self.header_ns <= 0:
            raise ValueError("缺少有效的 ROS 消息时间戳")
        return self.header_ns


def ordered_positions(
    names: Sequence[str], positions: Sequence[float], expected: Sequence[str],
) -> tuple[float, ...]:
    """按名字取关节角。JointState 中的位置顺序可能随发布者变化。"""
    if len(names) != len(positions) or len(names) != len(set(names)):
        raise ValueError("消息的关节名重复或位置数组长度不一致")
    by_name = dict(zip(names, positions))
    missing = [name for name in expected if name not in by_name]
    if missing:
        raise ValueError("缺少关节 " + ", ".join(missing))
    result = tuple(float(by_name[name]) for name in expected)
    if not all(isfinite(value) for value in result):
        raise ValueError("位置包含 NaN 或无穷值")
    return result


def align_samples(left: Sequence[Sample], right: Sequence[Sample], clock: str, tolerance_ns: float):
    """双方各从最早的未配对样本开始，每条最多使用一次。"""
    i = j = 0
    while i < len(left) and j < len(right):
        skew_ns = right[j].time_ns(clock) - left[i].time_ns(clock)
        if abs(skew_ns) <= tolerance_ns:
            yield i, j, skew_ns
            i += 1
            j += 1
        elif skew_ns > 0:
            i += 1  # 左边已经太早，右边后续样本只会更晚。
        else:
            j += 1
