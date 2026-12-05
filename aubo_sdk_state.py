"""检查 AUBO SDK，或把 SDK 读取到的关节状态送入本机 ROS 2。"""

import argparse
from contextlib import contextmanager
from getpass import getpass
from importlib.metadata import version
from ipaddress import IPv4Address
import json
from math import isfinite
from pathlib import Path
import sys
from time import monotonic, monotonic_ns, sleep, time_ns

from telemetry import ARMS, JOINTS, ordered_positions


RPC_PORT = 30004
RPC_METHODS = (
    "setRequestTimeout", "connect", "hasConnected", "login", "hasLogined",
    "getRobotNames", "getRobotInterface", "logout", "disconnect",
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("probe", help="离线检查 SDK 版本和方法，不创建连接")
    read = commands.add_parser("read", help="从明确指定的控制器读取一次关节角")
    read.add_argument("--tool-configuration", action="store_true", help="同时只读记录当前负载与 TCP 偏移")
    read.add_argument("--stationary-reference", action="store_true",
                      help="读取 20 组实机关节角和基坐标系 TCP，同时留存模式和工具设置")
    read.add_argument("--json-out", type=Path, help="把结果写进全新 JSON 文件，与 SDK 诊断行分开")
    publish = commands.add_parser("publish", help="将关节角发布到该型号的本机 ROS 2 状态话题")
    for command in (read, publish):
        command.add_argument("--arm", required=True, choices=ARMS, help="操作者确认的实物标签")
        command.add_argument("--ip", required=True, type=IPv4Address, help="该臂控制器的 IPv4 地址")
        command.add_argument("--username", required=True, help="控制器账号，密码稍后在终端读入")
        command.add_argument("--robot-name", help="控制器暴露多个实体时按名称明确选择")
        command.add_argument("--password-stdin", action="store_true", help="从已授权的匿名管道读取一行密码")
    publish.add_argument("--rate-hz", type=float, default=10.0, help="期望查询频率")
    publish.add_argument("--duration", type=float, default=20.0, help="发布秒数")
    publish.add_argument("--require-real", action="store_true", help="仅在控制器报告仿真关闭时发布")
    args = parser.parse_args()
    if args.command == "read" and args.json_out and args.json_out.exists():
        parser.error("--json-out 必须是尚未存在的文件")
    if args.command == "publish" and not all(
        isfinite(value) and value > 0 for value in (args.duration, args.rate_hz)
    ):
        parser.error("--duration 和 --rate-hz 必须为有限正数")
    return args


def probe(sdk):
    required = {"RpcClient": RPC_METHODS, "RobotInterface": ("getRobotState",),
                "RobotState": ("getJointPositions",)}
    for class_name, methods in required.items():
        cls = getattr(sdk, class_name, None)
        for method in methods:
            if not callable(getattr(cls, method, None)):
                raise RuntimeError(f"SDK 缺少 {class_name}.{method}")
    print(json.dumps({"pyaubo_sdk": version("pyaubo-sdk"), "mode": "offline_import",
                      "verified_methods": required}, indent=2))


@contextmanager
def robot_state(client, ip, username, password, robot_name):
    """打开 SDK 会话以读取状态，退出作用域时登出并断开。"""
    client.setRequestTimeout(1000)
    try:
        client.connect(str(ip), RPC_PORT)
        if not client.hasConnected():
            raise RuntimeError("控制器 RPC 连接失败")
        client.login(username, password)
        if not client.hasLogined():
            raise RuntimeError("控制器登录失败")
        names = list(client.getRobotNames())
        if robot_name is None and len(names) == 1:
            robot_name = names[0]
        if robot_name not in names:
            raise RuntimeError(f"请确认 --robot-name，控制器返回的名称为 {names}")
        yield robot_name, client.getRobotInterface(robot_name).getRobotState()
    finally:
        # 登出失败时仍断开连接。清理异常只显示异常类型，避免日志带入认证参数。
        try:
            if client.hasLogined():
                client.logout()
        except Exception as error:
            print(f"SDK 登出异常 {type(error).__name__}", file=sys.stderr)
        finally:
            try:
                client.disconnect()
            except Exception as error:
                print(f"SDK 断开异常 {type(error).__name__}", file=sys.stderr)


def positions(state):
    # SDK 返回机械臂六轴位置，单位为弧度。与 URDF 肩到腕的顺序在实机首读时核对。
    return ordered_positions(JOINTS, state.getJointPositions(), JOINTS)


def tool_configuration(client, name, state):
    """读取控制器内部设置。称量和实物安装状态需要另外确认。"""
    configuration = client.getRobotInterface(name).getRobotConfig()
    mass, center_of_gravity, inertia_axes, inertia = configuration.getPayload()
    # TCP 偏移是控制器实际使用的法兰到工具坐标变换，前三项是米，后三项是弧度。
    return {"configured_payload_kg": mass, "configured_center_of_gravity_m": center_of_gravity,
            "configured_inertia_axes_rad": inertia_axes, "configured_inertia_kg_m2": inertia,
            "active_tcp_offset_m_rad": state.getActualTcpOffset()}


def stationary_reference(state, manage):
    """对人工保持静止的机械臂做短采样。两条 RPC 分别打本机收包时间。"""
    if manage.isSimulationEnabled():
        raise RuntimeError("实机参考采样要求控制器仿真关闭")
    samples = []
    deadline = monotonic()
    for _ in range(20):
        start = monotonic_ns()
        joints = positions(state)
        joint_received = time_ns()
        tcp = list(state.getTcpPose())
        tcp_received = time_ns()
        if len(tcp) != 6 or not all(isfinite(value) for value in tcp):
            raise ValueError("控制器 TCP 必须包含六个有限数值")
        samples.append({"joint_position_rad": joints, "joint_received_unix_ns": joint_received,
                        "tcp_pose_base_m_rad_zyx": tcp, "tcp_received_unix_ns": tcp_received,
                        "rpc_pair_elapsed_ms": (monotonic_ns() - start) / 1e6})
        deadline += 0.1
        sleep(max(0.0, deadline - monotonic()))
    if manage.isSimulationEnabled():
        raise RuntimeError("采样结束时控制器已进入仿真模式，请重新采实机参考")
    angle_series = zip(*(sample["joint_position_rad"] for sample in samples))
    return {"simulation_enabled": False, "robot_mode": state.getRobotModeType().name,
            "safety_mode": state.getSafetyModeType().name,
            "joint_span_rad": [max(axis) - min(axis) for axis in map(tuple, angle_series)],
            "samples": samples}


def publish_state(args, state, verify_real=None):
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from sensor_msgs.msg import JointState

    topic = f"/aubo/{args.arm}/joint_states"
    count = 0
    rclpy.init(args=[])
    node = rclpy.create_node(f"aubo_{args.arm}_sdk_state", start_parameter_services=False, enable_rosout=False)
    try:
        publisher = node.create_publisher(JointState, topic, 10)

        def send_state():
            nonlocal count
            if verify_real is not None:
                verify_real()
            message = JointState()
            message.name = list(JOINTS)
            message.position = list(positions(state))
            # SDK 这条 RPC 不给控制器采样时间，用收到有效响应时的主机时钟打标。
            message.header.stamp = node.get_clock().now().to_msg()
            publisher.publish(message)
            count += 1

        node.create_timer(1 / args.rate_hz, send_state)
        print(f"SDK 只读状态发布到 {topic}，持续 {args.duration:g} 秒", flush=True)
        deadline = monotonic() + args.duration
        while rclpy.ok() and (remaining := deadline - monotonic()) > 0:
            rclpy.spin_once(node, timeout_sec=min(0.1, remaining))
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
        print(f"{topic} 共发布 {count} 条有效样本", flush=True)
    return 0 if count else 2


def main():
    args = parse_args()
    try:
        import pyaubo_sdk as sdk
    except ImportError as error:
        print(f"无法导入 pyaubo_sdk：{error}。请核对文档中的 SDK 路径和 Python 版本。", file=sys.stderr)
        return 2
    try:
        if args.command == "probe":
            probe(sdk)
            return 0
        if args.password_stdin:
            if sys.stdin.isatty():
                raise RuntimeError("--password-stdin 仅用于匿名管道")
            password = sys.stdin.readline().rstrip("\r\n")
            if not password:
                raise RuntimeError("密码管道没有提供一整行密码")
        else:
            if not sys.stdin.isatty():
                raise RuntimeError("请在交互式 WSL 终端中输入控制器密码")
            password = getpass("控制器密码（输入隐藏）：")
        client = sdk.RpcClient()
        with robot_state(client, args.ip, args.username, password, args.robot_name) as (name, state):
            del password
            if args.command == "publish":
                if not args.require_real:
                    return publish_state(args, state)
                manage = client.getRobotInterface(name).getRobotManage()

                def verify_real():
                    # 只读查询仿真开关。在仿真启用或查询失败时停止实机话题的样本流。
                    if manage.isSimulationEnabled():
                        raise RuntimeError("控制器已进入仿真模式，停止实机关节状态发布")

                verify_real()
                print(f"{name} 已确认仿真关闭；每个样本发布前复查", flush=True)
                return publish_state(args, state, verify_real)
            result = {"arm_label": args.arm, "sdk_robot_name": name,
                      "joint_names": JOINTS, "position_rad": positions(state)}
            if args.tool_configuration or args.stationary_reference:
                result["tool_configuration"] = tool_configuration(client, name, state)
            if args.stationary_reference:
                manage = client.getRobotInterface(name).getRobotManage()
                result["stationary_reference"] = stationary_reference(state, manage)
        output = json.dumps(result, indent=2, allow_nan=False)
        if args.json_out:
            # SDK 本身也向终端写诊断行。机器可读记录直接写独立文件。
            with args.json_out.open("x", encoding="utf-8") as stream:
                stream.write(output + "\n")
        else:
            print(output)
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError, ValueError, sdk.AuboException) as error:
        print(f"SDK 状态读取流程停止：{error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
