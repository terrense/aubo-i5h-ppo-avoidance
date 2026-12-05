"""离线检查 i5H 标称 URDF 的正运动学与 MuJoCo 的障碍物接触检测。"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from struct import iter_unpack, unpack_from
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from check_models import JOINT_ORDER, check_model
from fetch_i5h_assets import MODEL_NAME, MESH_ALIAS, MESH_SHA256, VENDOR_ROOT
from sim_support import DEFAULT_MODELS_DIR, UPSTREAM_REPO


WRIST_LINK = "wrist3_Link"
BOX_HALF_EXTENT_M = 0.055


def collision_spec(urdf: Path):
    """保留原始运动链与碰撞几何，把软链接指向的 STL 注入 MuJoCo。"""
    alias = urdf.parent / "meshes/aubo_i5H/collision.symlink"
    if alias.read_bytes() != MESH_ALIAS:
        raise ValueError("i5H 厂商碰撞目录软链接与固定提交不符")
    mesh_dir = (alias.parent / MESH_ALIAS.decode("ascii")).resolve()
    robot = ET.parse(urdf).getroot()
    assets = {}
    evidence = {}
    for link in robot.findall("link"):
        for visual in link.findall("visual"):
            link.remove(visual)
        for collision in link.findall("collision"):
            parent = link.attrib["name"]
            mesh = collision.find("geometry/mesh")
            filename = Path(mesh.attrib["filename"]).name
            if mesh.attrib["filename"] != f"package://aubo_description/meshes/aubo_i5H/collision/{filename}":
                raise ValueError(f"意料之外的 i5H 碰撞网格位置：{mesh.attrib['filename']}")
            asset = (mesh_dir / filename).read_bytes()
            digest = sha256(asset).hexdigest()
            if digest != MESH_SHA256[filename]:
                raise ValueError(f"{filename} SHA-256 不符")

            # 固定版本提供 binary STL。由顶点包围盒验证尺度合理，按 URDF 的米直接载入。
            triangles = unpack_from("<I", asset, 80)[0]
            if triangles == 0 or len(asset) != 84 + 50 * triangles:
                raise ValueError(f"{filename} 不是完整的 binary STL")
            vertices = [face[start:start + 3] for face in iter_unpack("<12fH", asset[84:])
                        for start in (3, 6, 9)]
            bounds_m = np.ptp(np.asarray(vertices), axis=0)
            if not np.isfinite(bounds_m).all() or not 0.05 < max(bounds_m) < 0.8:
                raise ValueError(f"{filename} 的包围盒与预期米制尺度不符")
            name = f"collision_{parent}"
            collision.set("name", name)
            mesh.set("filename", filename)
            assets[filename] = asset
            evidence[name] = {
                "link": parent, "source_url": f"{VENDOR_ROOT}/meshes/aubo_i5/collision/{filename}",
                "sha256": digest, "stl_triangles": triangles, "stl_extent_xyz_m": bounds_m.tolist(),
            }
    if tuple(sorted(assets)) != tuple(sorted(MESH_SHA256)) or len(evidence) != len(MESH_SHA256):
        raise ValueError("需要完整的一套七个碰撞网格")
    extension = ET.SubElement(robot, "mujoco")
    # 保留固定底座。MuJoCo 可修正惯性张量的平衡性，本检查只读取静态位姿和接触。
    ET.SubElement(extension, "compiler", fusestatic="false", balanceinertia="true")
    spec = mujoco.MjSpec.from_string(ET.tostring(robot, encoding="unicode"), assets=assets)
    return spec, evidence


def forward(model, positions):
    if (model.nq, model.nv, model.nu) != (6, 6, 0):
        raise ValueError("预期六个旋转关节且模型无执行器")
    state = mujoco.MjData(model)
    for name, angle in zip(JOINT_ORDER, positions):
        if model.joint(name).type[0] != mujoco.mjtJoint.mjJNT_HINGE:
            raise ValueError(f"{name} 的关节类型不是 hinge")
        state.joint(name).qpos[0] = angle
    mujoco.mj_forward(model, state)
    return state


def check_obstacle(spec, anchor, positions, collision_geoms, box_center):
    """在相同关节角下检查固定方块与全部七个碰撞网格的接触。"""
    anchor.pos = box_center
    model = spec.compile()
    state = forward(model, positions)
    box_id = model.geom("fixed_obstacle").id
    names_by_id = {model.geom(name).id: name for name in collision_geoms}
    distances = {
        name: float(mujoco.mj_geomDistance(model, state, arm_id, box_id, 4.0, None))
        for arm_id, name in names_by_id.items()
    }
    contacts = []
    for contact in state.contact[:state.ncon]:
        ids = {contact.geom1, contact.geom2}
        if box_id in ids:
            arm_id = (ids - {box_id}).pop()
            contacts.append({"geom": names_by_id[arm_id], "distance_m": float(contact.dist)})
    nearest = min(distances, key=distances.get)
    return {
        "box_center_xyz_m": box_center.tolist(),
        "nearest_mesh": nearest,
        "nearest_mesh_distance_m": distances[nearest],
        "contacts": contacts,
    }


def obstacle_cases(spec, model, state, joints, evidence):
    for name, item in evidence.items():
        geom = model.geom(name)
        if (geom.type[0] != mujoco.mjtGeom.mjGEOM_MESH or not geom.contype[0]
                or model.body(int(geom.bodyid[0])).name != item["link"]):
            raise ValueError(f"未加载有效的 {name} 物理碰撞网格")
    if model.ngeom != 7 or model.nmesh != 7:
        raise ValueError("碰撞模型必须包含七个独立链接的网格")
    wrist_mesh = f"collision_{WRIST_LINK}"
    wrist_center = state.geom(wrist_mesh).xpos.copy()
    anchor = spec.worldbody.add_geom(
        name="fixed_obstacle", type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[BOX_HALF_EXTENT_M] * 3,
    )
    # 远处方块给出几何分离基准，交叠用例将方块移到腕部网格中心。
    clear = check_obstacle(spec, anchor, joints, evidence, wrist_center + np.array([1.5, 0, 0]))
    overlap = check_obstacle(spec, anchor, joints, evidence, wrist_center)
    if (clear["contacts"] or clear["nearest_mesh_distance_m"] <= 0
            or not any(contact["distance_m"] < 0 for contact in overlap["contacts"])):
        raise ValueError(f"全臂网格与方块的接触结果异常：分离={clear}，交叠={overlap}")
    return {
        "box_half_extent_m": BOX_HALF_EXTENT_M,
        "clear": clear,
        "overlap": overlap,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf-dir", type=Path, default=DEFAULT_MODELS_DIR, help="本地官方 URDF 缓存目录")
    parser.add_argument("--out", required=True, type=Path, help="本次验收 JSON 的新文件路径")
    args = parser.parse_args()
    output = args.out.resolve()
    if output.exists() or output.is_relative_to(UPSTREAM_REPO):
        parser.error("--out must be a new JSON file outside the repository")

    cache = args.urdf_dir.resolve()
    urdf = cache / f"{MODEL_NAME}.urdf"
    verified = check_model(MODEL_NAME, cache)
    # Use an explicit synthetic pose so the check runs without historical hardware captures.
    position_rad = [0.0] * len(JOINT_ORDER)
    spec, evidence = collision_spec(urdf)
    model = spec.compile()
    state = forward(model, position_rad)
    wrist = state.body(WRIST_LINK)
    wrist_m = wrist.xpos.copy()
    obstacle_smoke = obstacle_cases(spec, model, state, position_rad, evidence)

    result = {
        "passed": True,
        "mujoco_version": mujoco.__version__,
        "official_urdf": {"source_url": verified["source_url"], "sha256": verified["sha256"]},
        "scope": "离线标称运动学与全臂网格对固定方块的静态接触检查。",
        "input": {
            "source": "synthetic_neutral_pose",
            "joint_positions_rad": dict(zip(JOINT_ORDER, position_rad)),
        },
        "kinematics": {
            "hinge_joints": model.njnt,
            "actuators": model.nu,
            "reference_frame": "world",
            "body": WRIST_LINK,
            "wrist_xyz_m": wrist_m.tolist(),
            "wrist_quaternion_wxyz": wrist.xquat.tolist(),
        },
        "collision_model": {
            "vendor_alias_url": f"{VENDOR_ROOT}/meshes/aubo_i5H/collision",
            "vendor_alias_target": MESH_ALIAS.decode("ascii"),
            "mesh_count": model.nmesh,
            "mesh_scale_xyz": [1, 1, 1],
            "meshes": evidence,
            "nominal_pose_arm_self_contacts": [
                {"geoms": [model.geom(contact.geom1).name, model.geom(contact.geom2).name],
                 "distance_m": float(contact.dist)}
                for contact in state.contact[:state.ncon]
            ],
        },
        "obstacle_smoke": obstacle_smoke,
    }
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
