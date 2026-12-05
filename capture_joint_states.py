"""ROS 2 AUBO 关节状态只读采集。执行 python3 capture_joint_states.py --help 查看参数。"""

import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime
import json
from math import degrees, isfinite
import os
from pathlib import Path
from statistics import median
from time import monotonic, monotonic_ns

from telemetry import ARMS, JOINTS, SIM_TOPICS, Sample, align_samples, ordered_positions


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("sim", "robot"), required=True, help="数据来源")
    parser.add_argument("--arms", choices=(*ARMS, "both"), default="i5h", help="要采集的机械臂")
    parser.add_argument("--duration", type=float, default=5.0, help="订阅建立后的采集秒数")
    parser.add_argument("--clock", choices=("receive", "header"), default="receive",
                        help="按本机接收时间对齐，或按已就绪的共同 ROS 时钟对齐")
    parser.add_argument("--max-skew-ms", type=float, default=25, help="双臂允许的时间差，单位毫秒")
    parser.add_argument("--out", type=Path, required=True, help="本次日志目录，必须是新目录")
    parser.add_argument("--rosbag", action="store_true", help="将已校验的同一批消息同时保存为 SQLite rosbag2")
    parser.add_argument("--show-live", action="store_true", help="每秒在终端显示一组关节角（度）")
    for arm in ARMS:
        parser.add_argument(f"--{arm}-topic", help="该臂的实机 ROS 2 绝对话题")
        parser.add_argument(f"--{arm}-joints", help="覆盖默认关节名，按肩到腕次序，以逗号分隔")
    args = parser.parse_args()
    if not isfinite(args.duration) or args.duration <= 0:
        parser.error("--duration 必须为有限正数")
    if not isfinite(args.max_skew_ms) or args.max_skew_ms < 0:
        parser.error("--max-skew-ms 必须为有限非负数")

    arms = ARMS if args.arms == "both" else (args.arms,)
    topics, joints = {}, {}
    for arm in arms:
        topic = getattr(args, f"{arm}_topic")
        raw_joints = getattr(args, f"{arm}_joints")
        joints[arm] = tuple(name.strip() for name in raw_joints.split(",")) if raw_joints else JOINTS
        if len(joints[arm]) != 6 or len(set(joints[arm])) != 6 or "" in joints[arm]:
            parser.error(f"--{arm}-joints 需要六个互不重复的关节名")
        if args.source == "sim":
            if topic is not None:
                parser.error("模拟采集使用固定的 /aubo_lab_sim 话题")
            topics[arm] = SIM_TOPICS[arm]
        else:
            if not topic or not topic.startswith("/") or topic.startswith("/aubo_lab_sim/"):
                parser.error(f"--{arm}-topic 需要明确指定实机状态的绝对话题")
            topics[arm] = topic
    if len(set(topics.values())) != len(topics):
        parser.error("i5H 和 i10H 需要可独立确认的话题")
    return args, topics, joints


def json_line(stream, value):
    print(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")), file=stream)


def collect(args, topics, joints):
    # 把 ROS 依赖留在入口，让参数帮助和数据层测试也能在普通 Python 下运行。
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import JointState

    args.out.mkdir(parents=True, exist_ok=False)
    started_at = datetime.now().astimezone().isoformat(timespec="seconds")
    samples = {arm: [] for arm in topics}
    rejected = {arm: Counter() for arm in topics}
    max_publishers = dict.fromkeys(topics, 0)
    display_due_ns = dict.fromkeys(topics, 0)
    interrupted = False
    failure = None

    rclpy.init(args=[])
    node = rclpy.create_node("aubo_lab_capture", start_parameter_services=False, enable_rosout=False)
    try:
        with ExitStack() as stack:
            streams = {arm: stack.enter_context((args.out / f"{arm}.jsonl").open(
                "x", encoding="utf-8", buffering=1,
            )) for arm in topics}
            if args.rosbag:
                from rclpy.serialization import serialize_message
                from rosbag2_py import ConverterOptions, SequentialWriter, StorageOptions, TopicMetadata

                # 原始 ROS 消息和 JSONL 使用同一个订阅回调，便于逐帧追查。
                bag = SequentialWriter()
                bag.open(StorageOptions(uri=str(args.out / "rosbag"), storage_id="sqlite3"),
                         ConverterOptions("cdr", "cdr"))
                stack.callback(bag.close)
                for topic in topics.values():
                    bag.create_topic(TopicMetadata(name=topic, type="sensor_msgs/msg/JointState",
                                                  serialization_format="cdr"))
            # BEST_EFFORT 订阅可以接收 RELIABLE 或 BEST_EFFORT 发布。原始样本逐行写盘。
            profile = QoSProfile(depth=30, reliability=ReliabilityPolicy.BEST_EFFORT,
                                 durability=DurabilityPolicy.VOLATILE)

            def handler(arm):
                def callback(message):
                    received = monotonic_ns()
                    stamp = message.header.stamp.sec * 1_000_000_000 + message.header.stamp.nanosec
                    try:
                        sample = Sample(received, stamp or None,
                                        ordered_positions(message.name, message.position, joints[arm]))
                        previous = samples[arm][-1] if samples[arm] else None
                        timestamp = sample.time_ns(args.clock)
                        if previous is not None and timestamp <= previous.time_ns(args.clock):
                            raise ValueError("所选时钟的时间戳重复或倒退")
                    except ValueError as error:
                        rejected[arm][str(error)] += 1
                        if rejected[arm][str(error)] == 1:
                            print(f"{arm} 丢弃样本：{error}", flush=True)
                        return
                    if args.rosbag:
                        bag.write(topics[arm], serialize_message(message), node.get_clock().now().nanoseconds)
                    json_line(streams[arm], asdict(sample))
                    samples[arm].append(sample)
                    if args.show_live and received >= display_due_ns[arm]:
                        angles = "  ".join(f"J{i} {degrees(angle):+.2f}°"
                                           for i, angle in enumerate(sample.position_rad, 1))
                        print(f"{arm}  {angles}", flush=True)
                        display_due_ns[arm] = received + 1_000_000_000
                return callback

            for arm, topic in topics.items():
                node.create_subscription(JointState, topic, handler(arm), profile)
                print(f"订阅 {arm} {topic}，来源 {args.source}，时钟 {args.clock}", flush=True)

            deadline = monotonic() + args.duration
            try:
                while rclpy.ok() and (remaining := deadline - monotonic()) > 0:
                    for arm, topic in topics.items():
                        count = node.count_publishers(topic)
                        max_publishers[arm] = max(max_publishers[arm], count)
                        if count > 1:
                            raise RuntimeError(f"{topic} 有 {count} 个发布者，无法确认样本属于同一台臂")
                    rclpy.spin_once(node, timeout_sec=min(0.1, remaining))
                interrupted = not rclpy.ok()
            except (KeyboardInterrupt, ExternalShutdownException):
                interrupted = True
            except RuntimeError as error:
                failure = str(error)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()

    detail = {}
    for arm, stream in samples.items():
        gaps_ns = [later.time_ns(args.clock) - earlier.time_ns(args.clock)
                   for earlier, later in zip(stream, stream[1:])]
        elapsed = sum(gaps_ns) / 1e9
        spans_deg = [round(degrees(max(column) - min(column)), 6)
                     for column in zip(*(sample.position_rad for sample in stream))]
        detail[arm] = {"topic": topics[arm], "joint_names": joints[arm], "samples": len(stream),
                       "observed_hz": round((len(stream) - 1) / elapsed, 2) if elapsed else None,
                       "observed_span_s": round(elapsed, 6),
                       "max_gap_ms": round(max(gaps_ns) / 1e6, 3) if gaps_ns else None,
                       "joint_position_span_deg": spans_deg,
                       "rejected": dict(rejected[arm]), "publishers_max": max_publishers[arm]}
    pairing = None
    if len(topics) == 2:
        left, right = (samples[arm] for arm in ARMS)
        skews_ms = []
        with (args.out / "pairs.jsonl").open("x", encoding="utf-8") as stream:
            for i, j, skew in align_samples(left, right, args.clock, args.max_skew_ms * 1e6):
                json_line(stream, {"i5h_row": i, "i10h_row": j, "i10h_minus_i5h_ns": skew})
                skews_ms.append(abs(skew) / 1e6)
        pairing = {"pairs": len(skews_ms), "unmatched": {"i5h": len(left) - len(skews_ms),
                                                         "i10h": len(right) - len(skews_ms)},
                   "median_abs_skew_ms": round(median(skews_ms), 3) if skews_ms else None,
                   "max_abs_skew_ms": round(max(skews_ms), 3) if skews_ms else None,
                   "tolerance_ms": args.max_skew_ms}
    if failure is None and any(not stream for stream in samples.values()):
        failure = "部分话题未收到有效关节状态"
    if failure is None and pairing is not None and pairing["pairs"] == 0:
        failure = "未生成双臂样本对，请检查时钟和话题频率"
    result = {"schema_version": 1, "source": args.source, "started_at": started_at,
              "ros_distro": os.environ.get("ROS_DISTRO"), "clock": args.clock,
              "requested_duration_s": args.duration, "interrupted": interrupted,
              "rosbag": "rosbag" if args.rosbag else None,
              "failure": failure, "arms": detail, "alignment": pairing}
    report = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    (args.out / "summary.json").write_text(report + "\n", encoding="utf-8")
    print(report, flush=True)
    return 2 if failure else 0


def main():
    args, topics, joints = parse_args()
    try:
        return collect(args, topics, joints)
    except FileExistsError:
        raise SystemExit(f"日志目录已存在：{args.out}") from None
    except ModuleNotFoundError as error:
        if error.name not in {"rclpy", "sensor_msgs"}:
            raise
        raise SystemExit("请先在 WSL 中加载 ROS 2 环境，例如 source /opt/ros/humble/setup.bash") from None


if __name__ == "__main__":
    raise SystemExit(main())
