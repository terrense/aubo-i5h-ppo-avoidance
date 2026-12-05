"""离线核对两款遨博机械臂的官方标称 URDF。仅使用 Python 标准库。"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from urllib.request import urlopen
import xml.etree.ElementTree as ET


# 遨博 ROS 2 驱动固定使用的 aubo_description 子模块提交。
MODEL_REVISION = "47fa5e02fa873f27f7e812d31f31e3f4cf5e56b1"
MODEL_URL = f"https://raw.githubusercontent.com/AuboRobot/aubo_description/{MODEL_REVISION}/urdf"
MODEL_HASHES = {
    "aubo_i5H": "83d1c61c765e66c9247245b9b016be37ac8c63850c72d7a9681dc497d22a4d80",
    "aubo_i10H": "fc08d135833de765710719a4cb7c77f95fa9d9ba0b29a6ac094026f7fa299fca",
}
JOINT_ORDER = (
    "shoulder_joint", "upperArm_joint", "foreArm_joint",
    "wrist1_joint", "wrist2_joint", "wrist3_joint",
)


def check_model(model: str, source_dir: Path | None) -> dict:
    filename = f"{model}.urdf"
    url = f"{MODEL_URL}/{filename}"
    if source_dir is None:
        with urlopen(url, timeout=30) as response:
            urdf = response.read()
    else:
        urdf = (source_dir / filename).read_bytes()

    # 下载或本地重用均先验哈希，确保报告可追溯到原始资料。
    digest = hashlib.sha256(urdf).hexdigest()
    if digest != MODEL_HASHES[model]:
        raise ValueError(f"{filename} SHA-256 不符，预期 {MODEL_HASHES[model]}，实测 {digest}")
    robot = ET.fromstring(urdf)
    if robot.tag != "robot" or robot.get("name") != model:
        raise ValueError(f"{filename} 的 robot name 与预期型号不符")
    actuated = [joint for joint in robot.findall("joint") if joint.get("type") != "fixed"]
    if tuple(joint.get("name") for joint in actuated) != JOINT_ORDER:
        raise ValueError(f"{filename} 的活动关节清单或声明顺序有变")

    joints = []
    previous_link = "base_link"
    for joint in actuated:
        name = joint.attrib["name"]
        parent_link = joint.find("parent").attrib["link"]
        child_link = joint.find("child").attrib["link"]
        if joint.get("type") != "revolute" or parent_link != previous_link:
            raise ValueError(f"{model}/{name} 的类型或关节链有变")

        # URDF 的旋转关节位置单位为 rad，速度单位为 rad/s，位移单位为 m。
        origin = [float(component) for component in joint.find("origin").attrib["xyz"].split()]
        limit = joint.find("limit").attrib
        lower = float(limit["lower"])
        upper = float(limit["upper"])
        velocity = float(limit["velocity"])
        effort = float(limit["effort"])
        if (
            len(origin) != 3
            or not all(math.isfinite(value) for value in (*origin, lower, upper, velocity, effort))
            or lower >= upper
            or min(velocity, effort) <= 0
        ):
            raise ValueError(f"{model}/{name} 的标称几何参数或上下限无效")

        joints.append({
            "name": name,
            "parent_link": parent_link,
            "child_link": child_link,
            "origin_xyz_m": origin,
            "position_limits_rad": [lower, upper],
            "velocity_limit_rad_per_s": velocity,
            "effort_limit_nm": effort,
        })
        previous_link = child_link

    return {"name": model, "source_url": url, "sha256": digest, "joints": joints}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--download", action="store_true", help="从固定的官方提交读取 XML")
    source.add_argument("--urdf-dir", type=Path, help="使用已有的两份原始 URDF，离线复查")
    parser.add_argument("--report", type=Path, help="将检查结果保存为 UTF-8 JSON")
    args = parser.parse_args()

    try:
        models = [check_model(model, args.urdf_dir) for model in MODEL_HASHES]
        report = {
            "result": "pass",
            "scope": "官方标称模型核对，适用于离线几何准备。实物校准和控制限值另行验证。",
            "source_commit": MODEL_REVISION,
            "joint_order": JOINT_ORDER,
            "models": models,
        }
        result = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(result, encoding="utf-8")
        print(result, end="")
    except (OSError, ValueError, ET.ParseError) as error:
        print(f"模型检查失败：{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
