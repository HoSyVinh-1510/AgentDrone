import asyncio
import json
import math
import re
from pathlib import Path
from typing import Annotated, Optional

from mavsdk.follow_me import Config, FollowMeError, TargetLocation
from mavsdk.offboard import OffboardError, PositionNedYaw

from agent_d.skills.drone_session import (
    format_error_report,
    format_position,
    format_success_report,
    get_shared_drone,
    is_drone_in_air,
    raise_if_command_cancelled,
    read_current_yaw,
    read_local_position,
    sleep_with_cancel,
    stop_offboard_and_hold,
    wait_until_altitude_reached,
    wait_for_global_position_ready,
)


_POSE_TOPIC_SUFFIXES = ("/dynamic_pose/info", "/pose/info")
_BACKGROUND_MODELS = {
    "ground_plane",
    "striped_grass",
    "concrete_surround",
    "field_lines",
    "sun",
    "sunutc",
}
_DRONE_MODEL_KEYWORDS = (
    "iris",
    "drone",
    "quad",
    "uav",
    "px4",
    "x500",
    "typhoon",
    "solo",
    "vtol",
)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _normalize_bool(value: bool | str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() not in {"0", "false", "no", "off", "khong", "không"}
    return bool(value)


def _norm2d(x: float, y: float) -> float:
    return math.hypot(x, y)


def _normalize2d(x: float, y: float) -> tuple[float, float]:
    norm = _norm2d(x, y)
    if norm < 1e-6:
        return (0.0, 0.0)
    return (x / norm, y / norm)


def _wrap_angle_deg(angle_deg: float) -> float:
    return (angle_deg + 180.0) % 360.0 - 180.0


def _move_towards_2d(
    current_x: float,
    current_y: float,
    target_x: float,
    target_y: float,
    max_step: float,
) -> tuple[float, float]:
    dx = target_x - current_x
    dy = target_y - current_y
    distance = _norm2d(dx, dy)
    if distance <= max_step or distance < 1e-6:
        return target_x, target_y
    scale = max_step / distance
    return current_x + dx * scale, current_y + dy * scale


def _move_towards_scalar(current: float, target: float, max_step: float) -> float:
    delta = target - current
    if abs(delta) <= max_step:
        return target
    return current + math.copysign(max_step, delta)


def _move_angle_towards(current_deg: float, target_deg: float, max_delta_deg: float) -> float:
    delta = _wrap_angle_deg(target_deg - current_deg)
    if abs(delta) <= max_delta_deg:
        return target_deg
    return current_deg + math.copysign(max_delta_deg, delta)


def _bearing_deg(from_n: float, from_e: float, to_n: float, to_e: float) -> float:
    return math.degrees(math.atan2(to_e - from_e, to_n - from_n))


def _looks_like_gz_error_output(text: str) -> bool:
    lowered = text.lower()
    return any(
        marker in lowered
        for marker in (
            "command failed",
            "service call to",
            "timed out",
            "failed to",
            "error in getifaddrs",
        )
    )


async def _run_cmd(cmd: list[str], timeout: float = 2.0) -> tuple[str, str, int]:
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        return stdout.decode().strip(), stderr.decode().strip(), proc.returncode
    except asyncio.TimeoutError:
        try:
            proc.kill()
        except Exception:
            pass
        return "", "timeout", -1
    except Exception as exc:
        return "", str(exc), -1


def _parse_xyz(text: str) -> Optional[tuple[float, float, float]]:
    xyz: dict[str, float] = {}
    for axis in ("x", "y", "z"):
        match = re.search(
            rf"\b{axis}\s*[:=]\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)",
            text,
            flags=re.IGNORECASE,
        )
        if match:
            xyz[axis] = float(match.group(1))

    if len(xyz) == 3:
        return xyz["x"], xyz["y"], xyz["z"]

    numbers = [
        float(token)
        for token in re.findall(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", text)
    ]
    if len(numbers) >= 3:
        return numbers[0], numbers[1], numbers[2]
    return None


def _extract_pose_blocks(stdout: str) -> list[str]:
    blocks: list[str] = []
    current: list[str] = []
    depth = 0
    capturing = False

    for raw_line in stdout.splitlines():
        line = raw_line.rstrip()
        stripped = line.strip()
        if not capturing and stripped.startswith("pose {"):
            capturing = True
            current = [line]
            depth = stripped.count("{") - stripped.count("}")
            if depth <= 0:
                blocks.append("\n".join(current))
                capturing = False
        elif capturing:
            current.append(line)
            depth += stripped.count("{") - stripped.count("}")
            if depth <= 0:
                blocks.append("\n".join(current))
                capturing = False

    return blocks


def _parse_pose_topic_message(stdout: str) -> dict[str, tuple[float, float, float]]:
    poses: dict[str, tuple[float, float, float]] = {}

    for block in _extract_pose_blocks(stdout):
        name_match = re.search(r'\bname:\s*"([^"]+)"', block)
        if not name_match:
            continue

        name = name_match.group(1).strip()
        if not name or "::" in name or name in poses:
            continue

        position_block = re.search(r"position\s*\{(.*?)\}", block, flags=re.DOTALL)
        if not position_block:
            continue

        xyz = _parse_xyz(position_block.group(1))
        if xyz is None:
            continue

        poses[name] = xyz

    return poses


async def _discover_pose_topic() -> Optional[str]:
    out, err, code = await _run_cmd(["gz", "topic", "-l"], timeout=3.0)
    if code != 0 or not out or _looks_like_gz_error_output(out):
        if err:
            print(f"[Follow Me] Không đọc được danh sách Gazebo topics: {err}")
        return None

    topics = [line.strip() for line in out.splitlines() if line.strip()]
    for suffix in _POSE_TOPIC_SUFFIXES:
        for topic in topics:
            if topic.startswith("/world/") and topic.endswith(suffix):
                return topic
    return None


async def _read_pose_snapshot(pose_topic: Optional[str]) -> dict[str, tuple[float, float, float]]:
    if not pose_topic:
        return {}

    out, err, code = await _run_cmd(
        ["gz", "topic", "-e", "-n", "1", "-t", pose_topic],
        timeout=3.0,
    )
    if code != 0 or not out or _looks_like_gz_error_output(out):
        if err:
            print(f"[Follow Me] Không đọc được pose topic {pose_topic}: {err}")
        return {}
    return _parse_pose_topic_message(out)


async def _read_single_model_pose(model_name: str) -> Optional[tuple[float, float, float]]:
    for cmd in (
        ["gz", "model", "-m", model_name, "-p"],
        ["gz", "model", "--model", model_name, "--pose"],
    ):
        out, _, code = await _run_cmd(cmd, timeout=2.0)
        if code == 0 and out and not _looks_like_gz_error_output(out):
            xyz = _parse_xyz(out)
            if xyz is not None:
                return xyz
    return None


async def _read_required_model_poses(
    pose_topic: Optional[str],
    model_names: set[str],
) -> dict[str, tuple[float, float, float]]:
    poses = await _read_pose_snapshot(pose_topic)
    missing = [name for name in model_names if name and name not in poses]
    for name in missing:
        xyz = await _read_single_model_pose(name)
        if xyz is not None:
            poses[name] = xyz
    return poses


def _looks_like_drone_model(name: str) -> bool:
    lowered = name.lower()
    return any(keyword in lowered for keyword in _DRONE_MODEL_KEYWORDS)


def _select_self_model(requested_name: str, pose_map: dict[str, tuple[float, float, float]]) -> str:
    if requested_name in pose_map:
        return requested_name

    requested_lower = requested_name.lower()
    for name in pose_map:
        if requested_lower and requested_lower in name.lower():
            return name

    drone_candidates = sorted(name for name in pose_map if _looks_like_drone_model(name))
    if not drone_candidates:
        return requested_name
    if "x500_0" in drone_candidates:
        return "x500_0"
    return drone_candidates[0]


def _select_target_model(
    requested_name: str,
    self_model: str,
    pose_map: dict[str, tuple[float, float, float]],
) -> str:
    if requested_name:
        return requested_name
    if "target_0" in pose_map:
        return "target_0"

    candidates = sorted(
        name
        for name in pose_map
        if name != self_model
        and name.lower() not in _BACKGROUND_MODELS
        and not _looks_like_drone_model(name)
    )
    return candidates[0] if candidates else ""


def _world_target_to_local(
    drone_local: tuple[float, float, float],
    self_world_enu: tuple[float, float, float],
    target_world_enu: tuple[float, float, float],
) -> tuple[float, float, float]:
    drone_n, drone_e, drone_u = drone_local
    self_x, self_y, self_z = self_world_enu
    target_x, target_y, target_z = target_world_enu
    rel_n = target_y - self_y
    rel_e = target_x - self_x
    rel_u = target_z - self_z
    return drone_n + rel_n, drone_e + rel_e, drone_u + rel_u


def _read_target_json(path: str) -> Optional[dict]:
    target_path = Path(path)
    if not target_path.exists() or not target_path.is_file():
        return None
    try:
        data = json.loads(target_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return data if isinstance(data, dict) else None


async def _ensure_airborne(drone, altitude: float) -> None:
    if await is_drone_in_air(drone):
        return

    takeoff_altitude = max(altitude, 3.0)
    print("[Follow Me] Drone đang ở mặt đất. Tiến hành cất cánh trước...")
    await wait_for_global_position_ready(drone)
    await drone.action.arm()
    await drone.action.set_takeoff_altitude(takeoff_altitude)
    await drone.action.takeoff()
    print(f"[Follow Me] Đang chờ drone đạt gần {takeoff_altitude:.1f} m...")
    await wait_until_altitude_reached(drone, takeoff_altitude)


async def _follow_gazebo_model(
    drone,
    altitude: float,
    duration_sec: float,
    update_rate_hz: float,
    follow_distance_m: float,
    face_target: bool,
    target_model: str,
    self_model: str,
    chase_speed_m_s: float,
    prediction_sec: float,
    search_timeout_sec: float,
) -> str:
    control_rate_hz = _clamp(update_rate_hz, 5.0, 12.0)
    pose_rate_hz = min(control_rate_hz, 4.0)
    control_period = 1.0 / control_rate_hz
    pose_period = 1.0 / pose_rate_hz
    vertical_speed_m_s = min(1.5, chase_speed_m_s * 0.6)
    yaw_rate_deg_s = 120.0

    pose_topic = await _discover_pose_topic()
    print(
        f"[Follow Me] Chế độ bám model | control={control_rate_hz:.1f}Hz | "
        f"pose={pose_rate_hz:.1f}Hz | dist={follow_distance_m:.1f}m..."
    )

    loop = asyncio.get_running_loop()
    search_deadline = loop.time() + max(2.0, search_timeout_sec)
    effective_self_model = self_model
    effective_target_model = target_model
    pose_map: dict[str, tuple[float, float, float]] = {}

    while loop.time() < search_deadline:
        raise_if_command_cancelled()
        pose_map = await _read_pose_snapshot(pose_topic)
        if pose_map:
            effective_self_model = _select_self_model(effective_self_model, pose_map)
            effective_target_model = _select_target_model(
                effective_target_model,
                effective_self_model,
                pose_map,
            )

        required_models = {name for name in (effective_self_model, effective_target_model) if name}
        if required_models:
            pose_map.update(await _read_required_model_poses(None, required_models))

        if (
            effective_self_model
            and effective_target_model
            and effective_self_model in pose_map
            and effective_target_model in pose_map
        ):
            break

        await sleep_with_cancel(0.25)
    else:
        if not effective_target_model:
            raise RuntimeError(
                "Không tìm thấy target model để bám. Hãy truyền `target_model` hoặc tạo `target_0` trong world."
            )
        raise RuntimeError(
            f"Không đọc được pose của `{effective_target_model}` hoặc `{effective_self_model}` trong Gazebo."
        )

    current_n, current_e, current_u = await read_local_position(drone)
    current_yaw = await read_current_yaw(drone)
    await drone.offboard.set_position_ned(PositionNedYaw(current_n, current_e, -current_u, current_yaw))
    try:
        await drone.offboard.start()
    except OffboardError as error:
        raise RuntimeError(f"Không bật được offboard: {error._result.result}") from error

    command_n, command_e, command_u = current_n, current_e, current_u
    command_yaw = current_yaw
    last_pose_fetch_at = 0.0
    lost_target_since: Optional[float] = None
    last_sample_at: Optional[float] = None
    last_raw_target: Optional[tuple[float, float, float]] = None
    smoothed_target: Optional[tuple[float, float, float]] = None
    target_velocity_n = 0.0
    target_velocity_e = 0.0
    last_standoff_dir = (1.0, 0.0)

    control_steps = 0
    pose_samples = 0
    missed_pose_samples = 0
    avg_separation_sum = 0.0
    avg_follow_error_sum = 0.0
    max_separation = 0.0
    started_at = loop.time()

    try:
        while loop.time() - started_at < duration_sec:
            raise_if_command_cancelled()
            now = loop.time()
            current_n, current_e, current_u = await read_local_position(drone)

            if now - last_pose_fetch_at >= pose_period:
                pose_map = await _read_required_model_poses(
                    pose_topic,
                    {effective_self_model, effective_target_model},
                )
                if (
                    effective_self_model in pose_map and
                    effective_target_model in pose_map
                ):
                    raw_target = _world_target_to_local(
                        (current_n, current_e, current_u),
                        pose_map[effective_self_model],
                        pose_map[effective_target_model],
                    )

                    if last_raw_target is not None and last_sample_at is not None:
                        sample_dt = max(1e-3, now - last_sample_at)
                        raw_vel_n = (raw_target[0] - last_raw_target[0]) / sample_dt
                        raw_vel_e = (raw_target[1] - last_raw_target[1]) / sample_dt
                        vel_alpha = 1.0 - math.exp(-sample_dt / 0.45)
                        target_velocity_n += (raw_vel_n - target_velocity_n) * vel_alpha
                        target_velocity_e += (raw_vel_e - target_velocity_e) * vel_alpha

                    if smoothed_target is None:
                        smoothed_target = raw_target
                    else:
                        sample_dt = pose_period if last_sample_at is None else max(1e-3, now - last_sample_at)
                        pos_alpha = 1.0 - math.exp(-sample_dt / 0.30)
                        smoothed_target = (
                            smoothed_target[0] + (raw_target[0] - smoothed_target[0]) * pos_alpha,
                            smoothed_target[1] + (raw_target[1] - smoothed_target[1]) * pos_alpha,
                            smoothed_target[2] + (raw_target[2] - smoothed_target[2]) * pos_alpha,
                        )

                    last_raw_target = raw_target
                    last_sample_at = now
                    lost_target_since = None
                    pose_samples += 1
                else:
                    missed_pose_samples += 1
                    if lost_target_since is None:
                        lost_target_since = now

                last_pose_fetch_at = now

            if smoothed_target is None:
                if now - started_at > search_timeout_sec:
                    raise RuntimeError(
                        f"Không lấy được pose ban đầu của target `{effective_target_model}`."
                    )
                await sleep_with_cancel(control_period)
                continue

            if lost_target_since is not None and now - lost_target_since > 1.5:
                raise RuntimeError(
                    f"Mất dấu target `{effective_target_model}` quá lâu. Hãy kiểm tra Gazebo và tên model."
                )

            sample_age = 0.0 if last_sample_at is None else now - last_sample_at
            lead_time = min(1.0, prediction_sec + sample_age)
            predicted_target_n = smoothed_target[0] + target_velocity_n * lead_time
            predicted_target_e = smoothed_target[1] + target_velocity_e * lead_time

            rel_n = predicted_target_n - current_n
            rel_e = predicted_target_e - current_e
            separation = _norm2d(rel_n, rel_e)
            target_speed = _norm2d(target_velocity_n, target_velocity_e)

            if target_speed > 0.25:
                standoff_dir = _normalize2d(target_velocity_n, target_velocity_e)
            elif separation > 0.15:
                standoff_dir = _normalize2d(rel_n, rel_e)
            else:
                standoff_dir = last_standoff_dir

            if _norm2d(*standoff_dir) < 1e-6:
                standoff_dir = last_standoff_dir
            if _norm2d(*standoff_dir) < 1e-6:
                standoff_dir = (1.0, 0.0)
            last_standoff_dir = standoff_dir

            desired_n = predicted_target_n - standoff_dir[0] * follow_distance_m
            desired_e = predicted_target_e - standoff_dir[1] * follow_distance_m
            desired_u = max(1.0, altitude)

            max_horizontal_step = chase_speed_m_s * control_period
            max_vertical_step = vertical_speed_m_s * control_period

            command_n, command_e = _move_towards_2d(
                command_n,
                command_e,
                desired_n,
                desired_e,
                max_horizontal_step,
            )
            command_u = _move_towards_scalar(
                command_u,
                desired_u,
                max_vertical_step,
            )

            desired_yaw = command_yaw
            if face_target:
                desired_yaw = _bearing_deg(command_n, command_e, predicted_target_n, predicted_target_e)
            command_yaw = _move_angle_towards(
                command_yaw,
                desired_yaw,
                yaw_rate_deg_s * control_period,
            )

            await drone.offboard.set_position_ned(
                PositionNedYaw(command_n, command_e, -command_u, command_yaw)
            )

            avg_separation_sum += separation
            avg_follow_error_sum += abs(separation - follow_distance_m)
            max_separation = max(max_separation, separation)
            control_steps += 1

            await sleep_with_cancel(control_period)

        await stop_offboard_and_hold(drone)
        hold_n, hold_e, hold_u = await read_local_position(drone)
        avg_separation = avg_separation_sum / max(control_steps, 1)
        avg_follow_error = avg_follow_error_sum / max(control_steps, 1)
        return format_success_report(
            "follow me",
            (
                f"target_model={effective_target_model} | alt={altitude:.1f}m | "
                f"dist={follow_distance_m:.1f}m"
            ),
            (
                f"đã bám {duration_sec:.1f}s | control={control_rate_hz:.1f}Hz | "
                f"pose={pose_rate_hz:.1f}Hz | {pose_samples} mẫu pose"
            ),
            (
                f"đã hoàn tất bám mục tiêu liên tục | lệch bám TB={avg_follow_error:.2f}m | "
                f"khoảng cách TB={avg_separation:.2f}m | max={max_separation:.2f}m"
            ),
            format_position(hold_n, hold_e, hold_u),
            extra=f"Missed pose={missed_pose_samples} | self_model={effective_self_model}",
        )
    except Exception:
        await stop_offboard_and_hold(drone)
        raise


async def _follow_gps_target(
    drone,
    latitude: float,
    longitude: float,
    altitude: float,
    velocity: float,
    duration_sec: float,
    update_rate_hz: float,
    follow_distance_m: float,
    target_file: str,
) -> str:
    if not (-90.0 <= latitude <= 90.0) or not (-180.0 <= longitude <= 180.0):
        raise ValueError("Latitude/longitude không hợp lệ.")

    config = Config(
        follow_distance_m,
        8.0,
        0.2,
        Config.FollowAltitudeMode.CONSTANT,
        5.0,
        180.0,
    )
    await drone.follow_me.set_config(config)

    print("[Follow Me] Đang bật chế độ Follow Me (GPS)...")
    try:
        await drone.follow_me.start()
    except FollowMeError as error:
        raise RuntimeError(f"Không bật được Follow Me GPS: {error._result.result}") from error

    started_at = asyncio.get_running_loop().time()
    period = 1.0 / _clamp(update_rate_hz, 1.0, 8.0)
    last_target = TargetLocation(latitude, longitude, altitude, max(velocity, 0.1), 0.0, 0.0)
    await drone.follow_me.set_target_location(last_target)

    try:
        while asyncio.get_running_loop().time() - started_at < duration_sec:
            raise_if_command_cancelled()
            if target_file:
                data = _read_target_json(target_file)
                if data:
                    lat = float(data.get("latitude", latitude))
                    lon = float(data.get("longitude", longitude))
                    alt = float(data.get("altitude", altitude))
                    vel = float(data.get("velocity", velocity))
                    if (-90.0 <= lat <= 90.0) and (-180.0 <= lon <= 180.0):
                        last_target = TargetLocation(lat, lon, alt, max(vel, 0.1), 0.0, 0.0)
                        await drone.follow_me.set_target_location(last_target)
            await sleep_with_cancel(period)
    finally:
        try:
            await drone.follow_me.stop()
        except FollowMeError:
            pass

    await stop_offboard_and_hold(drone)
    hold_n, hold_e, hold_u = await read_local_position(drone)
    return format_success_report(
        "follow me",
        (
            f"lat={last_target.latitude_deg:.6f} | lon={last_target.longitude_deg:.6f} | "
            f"alt={last_target.absolute_altitude_m:.1f}m"
        ),
        f"đã bám mục tiêu GPS {duration_sec:.1f}s",
        "đã dừng chế độ Follow Me GPS",
        format_position(hold_n, hold_e, hold_u),
    )


async def follow_me(
    latitude: Annotated[float, "Latitude of the target in decimal degrees"] = 0.0,
    longitude: Annotated[float, "Longitude of the target in decimal degrees"] = 0.0,
    altitude: Annotated[float, "Desired drone altitude in meters"] = 5.0,
    velocity: Annotated[float, "Target speed hint for GPS mode in m/s"] = 1.0,
    duration_sec: Annotated[float, "How long to follow, in seconds"] = 45.0,
    update_rate_hz: Annotated[float, "Control update rate in Hz"] = 8.0,
    follow_distance_m: Annotated[float, "Desired horizontal follow distance in meters"] = 3.0,
    face_target: Annotated[bool, "If true, yaw will face the target"] = True,
    target_model: Annotated[str, "Gazebo model name to follow, e.g. target_0"] = "",
    self_model: Annotated[str, "Gazebo model name of the drone"] = "x500_0",
    target_file: Annotated[str, "Path to JSON file for GPS target updates"] = "",
    chase_speed_m_s: Annotated[float, "Maximum chase speed for model tracking in m/s"] = 3.0,
    prediction_sec: Annotated[float, "Lead time for target motion prediction in seconds"] = 0.45,
    search_timeout_sec: Annotated[float, "How long to wait for target model discovery"] = 5.0,
) -> Annotated[str, "A message indicating the follow-me status"]:
    drone = None
    try:
        latitude = float(latitude) if latitude is not None else 0.0
        longitude = float(longitude) if longitude is not None else 0.0
        altitude = float(altitude) if altitude is not None else 5.0
        velocity = float(velocity) if velocity is not None else 1.0
        duration_sec = float(duration_sec) if duration_sec is not None else 45.0
        update_rate_hz = float(update_rate_hz) if update_rate_hz is not None else 8.0
        follow_distance_m = float(follow_distance_m) if follow_distance_m is not None else 3.0
        target_model = (target_model or "").strip()
        self_model = (self_model or "x500_0").strip()
        target_file = (target_file or "").strip()
        chase_speed_m_s = float(chase_speed_m_s) if chase_speed_m_s is not None else 3.0
        prediction_sec = float(prediction_sec) if prediction_sec is not None else 0.45
        search_timeout_sec = float(search_timeout_sec) if search_timeout_sec is not None else 5.0
        face_target = _normalize_bool(face_target)

        altitude = max(1.0, altitude)
        velocity = max(0.1, velocity)
        duration_sec = max(1.0, duration_sec)
        update_rate_hz = _clamp(update_rate_hz, 2.0, 12.0)
        follow_distance_m = max(1.0, follow_distance_m)
        chase_speed_m_s = _clamp(chase_speed_m_s, 1.0, 6.0)
        prediction_sec = _clamp(prediction_sec, 0.0, 1.0)
        search_timeout_sec = max(2.0, search_timeout_sec)

        drone = await get_shared_drone()
        print("[Follow Me] Đã kết nối với drone.")
        await _ensure_airborne(drone, altitude)

        if target_model or (not target_file and abs(latitude) < 1e-6 and abs(longitude) < 1e-6):
            return await _follow_gazebo_model(
                drone=drone,
                altitude=altitude,
                duration_sec=duration_sec,
                update_rate_hz=update_rate_hz,
                follow_distance_m=follow_distance_m,
                face_target=face_target,
                target_model=target_model,
                self_model=self_model,
                chase_speed_m_s=chase_speed_m_s,
                prediction_sec=prediction_sec,
                search_timeout_sec=search_timeout_sec,
            )

        return await _follow_gps_target(
            drone=drone,
            latitude=latitude,
            longitude=longitude,
            altitude=altitude,
            velocity=velocity,
            duration_sec=duration_sec,
            update_rate_hz=update_rate_hz,
            follow_distance_m=follow_distance_m,
            target_file=target_file,
        )

    except Exception as error:
        if drone is not None:
            try:
                await stop_offboard_and_hold(drone)
            except Exception:
                pass
        return format_error_report("follow me", "thực thi lệnh", error)


if __name__ == "__main__":
    import sys

    lat = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
    lon = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    alt = float(sys.argv[3]) if len(sys.argv) > 3 else 5.0
    vel = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
    model = sys.argv[5] if len(sys.argv) > 5 else ""
    asyncio.run(follow_me(lat, lon, alt, vel, target_model=model))
