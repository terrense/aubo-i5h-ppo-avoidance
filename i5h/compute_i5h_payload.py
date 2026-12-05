"""离线合算末端组件、夹爪和工件的质量及相对法兰的重心。"""

import argparse
import json
import math
from pathlib import Path


GRAVITY_M_S2 = 9.80665
SCHEMA = "flange_payload.v1"
FRAME = "aubo_tool_flange"
DATA_SOURCES = ("example", "estimate", "measured")

# 数值用来展示录入方式。夹爪、安装板、相机、线缆和工件都要按实物替换。
EXAMPLE = {
    "schema": SCHEMA,
    "coordinate_frame": FRAME,
    "data_source": "example",
    "tool_components": [
        {"name": "法兰转接板", "mass_kg": 0.15, "cog_mm": [0, 0, 8]},
        {"name": "夹爪本体", "mass_kg": 0.62, "cog_mm": [0, 0, 48]},
        {"name": "夹指一对", "mass_kg": 0.14, "cog_mm": [0, 0, 84]},
        {"name": "相机", "mass_kg": 0.08, "cog_mm": [40, 0, 20]},
        {"name": "相机侧支架", "mass_kg": 0.06, "cog_mm": [34, 0, 18]},
        {"name": "随腕线段与接头", "mass_kg": 0.03, "cog_mm": [12, 4, 24]},
        {"name": "紧固件与线夹", "mass_kg": 0.02, "cog_mm": [0, 0, 10]},
    ],
    "holding_cases": [
        {"name": "夹持样件 A", "added_components": [
            {"name": "样件 A", "mass_kg": 0.18, "cog_mm": [0, 0, 115]},
        ]},
    ],
}


def read_name(obj, label):
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str) or not obj["name"].strip():
        raise ValueError(f"{label} 必须是带有效 name 的对象")
    return obj["name"].strip()


def is_number(value):
    # bool 在 Python 中属于 int 的子类，不能把 true 当作 1 kg。
    return type(value) in (int, float) and math.isfinite(value)


def read_components(entries, label):
    if not isinstance(entries, list):
        raise ValueError(f"{label} 必须是数组")
    components = []
    for index, item in enumerate(entries, start=1):
        name = read_name(item, f"{label} 第 {index} 项")
        mass, centre = item.get("mass_kg"), item.get("cog_mm")
        if not is_number(mass) or mass <= 0:
            raise ValueError(f"{name} 的 mass_kg 须为有限正数")
        if not isinstance(centre, list) or len(centre) != 3 or not all(map(is_number, centre)):
            raise ValueError(f"{name} 的 cog_mm 须为按法兰 XYZ 排列的三个有限数值")
        components.append({"name": name, "mass_kg": float(mass), "cog_mm": list(map(float, centre))})
    return components


def combine(name, components):
    names = [item["name"] for item in components]
    if len(set(names)) != len(names):
        raise ValueError(f"{name} 有重名组件，请检查同一零件是否计入两次")
    mass = math.fsum(item["mass_kg"] for item in components)
    cog_mm = cog_m = None
    static_upper_nm = 0.0
    if mass:
        # 重心是质量加权的坐标平均值。用米和标准重力估计任意朝向下最大静态重力矩。
        cog_mm = [math.fsum(item["mass_kg"] / mass * item["cog_mm"][axis] for item in components)
                  for axis in range(3)]
        cog_m = [coordinate / 1000 for coordinate in cog_mm]
        static_upper_nm = mass * GRAVITY_M_S2 * math.hypot(*cog_m)
        if not math.isfinite(static_upper_nm):
            raise ValueError(f"{name} 的输入超出可计算范围")
    return {
        "name": name, "components": components, "mass_kg": mass, "cog_mm": cog_mm, "cog_m": cog_m,
        "worst_orientation_static_gravity_moment_about_flange_nm": static_upper_nm,
    }


def calculate(document):
    if not isinstance(document, dict) or document.get("schema") != SCHEMA:
        raise ValueError(f"schema 须为 {SCHEMA}")
    if document.get("coordinate_frame") != FRAME:
        raise ValueError(f"coordinate_frame 须为 {FRAME}，各组件坐标按同一法兰坐标系填写")
    source = document.get("data_source")
    if source not in DATA_SOURCES:
        raise ValueError("data_source 须为 example、estimate 或 measured")
    tools = read_components(document.get("tool_components"), "tool_components")
    cases = document.get("holding_cases", [])
    if not isinstance(cases, list):
        raise ValueError("holding_cases 必须是数组")

    report = [combine("tool_only", tools)]
    case_names = {"tool_only"}
    for case in cases:
        name = read_name(case, "夹持工况")
        if name in case_names:
            raise ValueError(f"工况名称重复：{name}")
        case_names.add(name)
        parts = read_components(case.get("added_components"), f"{name} 的 added_components")
        if not parts:
            raise ValueError(f"{name} 至少需要一个额外负载组件")
        report.append(combine(name, tools + parts))
    return {
        "schema": SCHEMA, "coordinate_frame": FRAME, "data_source": source,
        "load_cases": report, "gravity_reference_m_s2": GRAVITY_M_S2,
        "calculation_scope": "组合质量、重心和仅由重力产生的最大静态法兰力矩",
        "needs_separate_review": ["机器人载荷曲线与惯量", "动态负载和夹持力", "支架强度", "线缆牵引", "现场控制器配置"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--example", action="store_true", help="输出可编辑的演示输入 JSON")
    mode.add_argument("--input", type=Path, help="由称重、CAD 或测量得到的 JSON 输入")
    parser.add_argument("--out", type=Path, help="可选的新 JSON 文件，省略时输出到终端")
    args = parser.parse_args()
    try:
        result = EXAMPLE if args.example else calculate(json.loads(args.input.read_text(encoding="utf-8-sig")))
        content = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if args.out:
            with args.out.open("x", encoding="utf-8") as output:
                output.write(content)
            print(args.out.resolve())
        else:
            print(content, end="")
    except (ValueError, OverflowError, OSError) as error:
        parser.exit(2, f"无法输出载荷计算结果：{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
