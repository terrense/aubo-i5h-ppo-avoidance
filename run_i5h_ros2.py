"""连接已配置的 i5H，只读发布关节状态、实时显示和短录 ROS 2 包。"""

import argparse
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
from getpass import getpass
from ipaddress import IPv4Address
import json
from math import isfinite
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import monotonic, sleep


PROJECT = Path(__file__).resolve().parent
TOPIC = "/aubo/i5h/joint_states"
LOCAL_TZ = timezone(timedelta(hours=8))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ip", type=IPv4Address, default="192.168.77.10", help="i5H 控制器地址")
    parser.add_argument("--robot-name", default="rob1", help="控制器内的机器人名称")
    parser.add_argument("--username", help="SDK 账号，省略时在终端询问")
    parser.add_argument("--password-stdin", action="store_true", help="仅从经授权的匿名管道读取密码")
    parser.add_argument("--duration", type=float, default=8, help="本次录包秒数")
    parser.add_argument("--live-seconds", type=float, default=600, help="实况窗口的最长运行秒数")
    parser.add_argument("--domain-id", type=int, default=81, help="本机专用 ROS 域")
    parser.add_argument("--no-view", action="store_true", help="仅运行状态发布和短录，关节角写入采集日志")
    parser.add_argument("--out", type=Path, help="新日志目录，默认写入项目 logs")
    parser.add_argument("--start-trigger", type=Path, help="首帧通过后等待共享触发文件再录制")
    args = parser.parse_args()
    if not isfinite(args.duration) or not isfinite(args.live_seconds) or args.duration <= 0:
        parser.error("录包时长必须为有限正数")
    if args.live_seconds < args.duration + 12:
        parser.error("实况时长至少比录包长 12 秒，用于 ROS 发现和完成验证")
    if not 0 <= args.domain_id <= 101:
        parser.error("本机 ROS 域请选择 0 到 101")
    return args


def credentials(args):
    if args.password_stdin:
        if not args.username or sys.stdin.isatty():
            raise ValueError("管道模式要求 --username，且密码必须来自匿名管道")
        password = sys.stdin.readline().rstrip("\r\n")
        username = args.username
    else:
        if not sys.stdin.isatty():
            raise ValueError("请从 WSL 交互终端启动，以便隐藏输入账号密码")
        username = args.username or input("SDK 账号：").strip()
        password = getpass("SDK 密码（输入隐藏）：")
    if not username or not password:
        raise ValueError("SDK 账号和密码不能为空")
    return username, password


def stop_child(process):
    if process.poll() is not None:
        return
    process.send_signal(signal.SIGINT)
    try:
        process.wait(timeout=4)
    except subprocess.TimeoutExpired:
        process.terminate()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def verify_recording(capture):
    from rclpy.serialization import deserialize_message
    from rosbag2_py import ConverterOptions, SequentialReader, StorageOptions
    from sensor_msgs.msg import JointState
    from telemetry import JOINTS, ordered_positions

    summary = json.loads((capture / "summary.json").read_text(encoding="utf-8"))
    with (capture / "i5h.jsonl").open(encoding="utf-8") as stream:
        samples = [json.loads(line) for line in stream]
    reader = SequentialReader()
    reader.open(StorageOptions(uri=str(capture / "rosbag"), storage_id="sqlite3"), ConverterOptions("cdr", "cdr"))
    count = 0
    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic != TOPIC or count >= len(samples):
            raise RuntimeError("rosbag 话题或长度与 JSONL 不一致")
        message = deserialize_message(data, JointState)
        stamp_ns = message.header.stamp.sec * 1_000_000_000 + message.header.stamp.nanosec
        pose = ordered_positions(message.name, message.position, JOINTS)
        if stamp_ns != samples[count]["header_ns"] or list(pose) != samples[count]["position_rad"]:
            raise RuntimeError(f"第 {count} 条 rosbag 记录与同一条 JSONL 的时间或关节值不一致")
        count += 1
    metrics = summary["arms"]["i5h"]
    if summary["failure"] or summary["interrupted"] or count != len(samples) or count != metrics["samples"] or count < 2:
        raise RuntimeError("录制中断或可复核的样本不足")
    return {"source": "aubo_i5h_physical", "topic": TOPIC, "bag_and_jsonl_per_message_match": True,
            "verified_samples": count, "metrics": metrics, "first_position_rad": samples[0]["position_rad"],
            "last_position_rad": samples[-1]["position_rad"]}


def main():
    args = parse_args()
    stamp = datetime.now(LOCAL_TZ).strftime("%Y-%m-%d-%H%M%S")
    out = (args.out or PROJECT / "logs" / f"{stamp}-i5h-real").resolve()
    viewer_script = PROJECT / "view_i5h_live.py"
    try:
        if not args.no_view and not viewer_script.is_file():
            raise ValueError("找不到 i5H RViz 查看器，可以用 --no-view 单独录制")
        username, password = credentials(args)
        out.mkdir(parents=True, exist_ok=False)
        env = os.environ.copy()
        env.update(ROS_LOCALHOST_ONLY="1", ROS_DOMAIN_ID=str(args.domain_id),
                   ROS_LOG_DIR=str(out / "ros"), PYTHONDONTWRITEBYTECODE="1")
        for key in ("ROS_DISCOVERY_SERVER", "ROS_STATIC_PEERS"):
            env.pop(key, None)
        print(f"i5H 实机只读 | ROS 域 {args.domain_id} | {TOPIC} | 记录 {out}", flush=True)
        with ExitStack() as stack:
            def launch(script, options, logfile, stdin=subprocess.DEVNULL):
                stream = stack.enter_context((out / logfile).open("x", encoding="utf-8"))
                proc = subprocess.Popen([sys.executable, "-B", str(PROJECT / script), *options],
                                        env=env, stdin=stdin, stdout=stream, stderr=subprocess.STDOUT,
                                        text=True)
                stack.callback(stop_child, proc)
                return proc

            bridge = launch("aubo_sdk_state.py", [
                "publish", "--arm", "i5h", "--ip", str(args.ip), "--robot-name", args.robot_name,
                "--username", username, "--password-stdin", "--require-real", "--rate-hz", "10",
                "--duration", str(args.live_seconds)], "bridge.log", stdin=subprocess.PIPE)
            # 密码仅传给本次子进程。命令行、输出日志和录包都没有密码字段。
            bridge.stdin.write(password + "\n")
            bridge.stdin.close()
            del password
            deadline = monotonic() + 8
            while monotonic() < deadline:
                if bridge.poll() is not None:
                    raise RuntimeError("SDK 发布进程提前退出，查看 bridge.log")
                if "每个样本发布前复查" in (out / "bridge.log").read_text(encoding="utf-8", errors="replace"):
                    break
                sleep(0.15)
            else:
                raise RuntimeError("等待 SDK 发布进程准备就绪超时，查看 bridge.log")
            try:
                # 显式传消息类型，避免 CLI 在 DDS 刚启动、尚未发现话题时提前退出。
                message = subprocess.run(["ros2", "topic", "echo", "--no-daemon", "--once",
                                          "--qos-profile", "sensor_data", TOPIC, "sensor_msgs/msg/JointState"],
                                         env=env, capture_output=True, text=True, timeout=10)
            except subprocess.TimeoutExpired as error:
                raise RuntimeError("等待 ROS 2 关节首帧超时，查看 bridge.log") from error
            (out / "first-ros-message.stderr.log").write_text(message.stderr, encoding="utf-8")
            if message.returncode != 0 or not message.stdout.strip():
                raise RuntimeError("ROS 2 首帧检查失败，查看 first-ros-message.stderr.log 和 bridge.log")
            (out / "first-ros-message.yaml").write_text(message.stdout, encoding="utf-8")

            if args.start_trigger:
                # 先验证实机 DDS 消息，再让 Windows 预览显示可以开始。两端用同一个文件触发。
                (out / "capture-ready").write_text("i5H real joint stream verified\n", encoding="utf-8")
                print("静止关节流已就绪，等待短录触发。", flush=True)
                deadline = monotonic() + min(180, args.live_seconds - args.duration - 15)
                while not args.start_trigger.is_file():
                    if bridge.poll() is not None or monotonic() >= deadline:
                        raise RuntimeError("等待同录触发时 SDK 结束或超过等待时间")
                    sleep(0.05)

            viewer = None if args.no_view else launch("view_i5h_live.py", ["--domain-id", str(args.domain_id)], "rviz.log")
            capture = out / "capture"
            recorder = launch("capture_joint_states.py", [
                "--source", "robot", "--arms", "i5h", "--i5h-topic", TOPIC, "--clock", "header",
                "--duration", str(args.duration), "--rosbag", "--show-live", "--out", str(capture)],
                "capture.log")
            if recorder.wait() != 0 or bridge.poll() is not None:
                raise RuntimeError("录制或 SDK 发布失败，查看 capture.log 和 bridge.log")
            report = verify_recording(capture)
            result = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
            (out / "verification.json").write_text(result + "\n", encoding="utf-8")
            print(result, flush=True)
            if viewer is not None:
                print("短录已完成。关闭 RViz 即结束本轮实况。", flush=True)
                while viewer.poll() is None and bridge.poll() is None:
                    sleep(0.3)
                if viewer.poll() not in (None, 0):
                    print(f"RViz 退出码 {viewer.returncode}，查看 rviz.log", file=sys.stderr)
                    return 2
                if bridge.poll() not in (None, 0):
                    print(f"SDK 发布提前结束，查看 bridge.log", file=sys.stderr)
                    return 2
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError, ValueError) as error:
        print(f"i5H 会话结束：{error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
