import asyncio
import math
import re
import shutil
from collections import deque
from typing import Annotated, Deque, List, Optional, Tuple

from mavsdk import System

from agent_d.skills.drone_session import get_shared_drone

_BACKGROUND_MODELS = {"ground_plane", "sun"}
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
_SELF_FILTER_DISTANCE_M = 0.75
_MODEL_POSE_TOPIC_SUFFIXES = ("/pose/info", "/dynamic_pose/info")
_STABLE_SAMPLE_COUNT = 8
_STABLE_SAMPLE_INTERVAL_SEC = 0.2
_STABLE_SPEED_THRESHOLD_M_S = 0.35
_STABLE_POSITION_THRESHOLD_M = 0.40
_STABLE_HOVER_TIMEOUT_SEC = 8.0


async def _run_cmd(cmd: List[str], timeout: float = 3.0) -> Tuple[str, str, int]:
    """Run a shell command asynchronously and return stdout, stderr, exit code."""
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE
        )
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        return stdout.decode().strip(), stderr.decode().strip(), proc.returncode
    except asyncio.TimeoutError:
        try:
            proc.kill()
        except Exception:
            pass
        return "", "timeout", -1
    except Exception:
        return "", "exception", -1


def _normalize_model_name(raw_name: str) -> str:
    name = raw_name.strip().strip("\"'")
    name = re.sub(r"^\[\d+\]\s*", "", name)
    name = re.sub(r"^(model|name)\s*:\s*", "", name, flags=re.IGNORECASE)
    if name.startswith("[") and name.endswith("]"):
        name = name[1:-1].strip()
    return name


def _parse_model_names(stdout: str) -> List[str]:
    names: List[str] = []
    seen = set()

    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line or line.lower().startswith("requesting"):
            continue

        candidates: List[str] = []
        bracket_names = re.findall(r"\[([^\[\]]+)\]", line)
        for item in bracket_names:
            if item and not item.isdigit():
                name = _normalize_model_name(item)
                if name and not name.lower().startswith("world") and name not in seen:
                    seen.add(name)
                    names.append(name)

        without_index = re.sub(r"^\[\d+\]\s*", "", line)
        if without_index != line:
            candidates.append(without_index)

        label_match = re.search(r"(?:model|name)\s*:\s*(.+)$", line, flags=re.IGNORECASE)
        if label_match:
            candidates.append(label_match.group(1))

        candidates.append(line)

        for candidate in candidates:
            name = _normalize_model_name(candidate)
            if not name:
                continue
            if name.lower().startswith("world"):
                continue
            if name not in seen:
                seen.add(name)
                names.append(name)
                break

    return names


def _looks_like_gz_error_output(text: str) -> bool:
    lowered = text.lower()
    error_markers = (
        "command failed",
        "service call to",
        "timed out",
        "error in getifaddrs",
        "failed to",
    )
    return any(marker in lowered for marker in error_markers)


def _parse_pose(stdout: str) -> Optional[dict]:
    """Extract x, y, z float values from gz model -p output."""
    xyz = {}
    for axis in ("x", "y", "z"):
        match = re.search(
            rf"\b{axis}\s*[:=]\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)",
            stdout,
            flags=re.IGNORECASE,
        )
        if match:
            xyz[axis] = float(match.group(1))

    if len(xyz) == 3:
        return {"x": xyz["x"], "y": xyz["y"], "z": xyz["z"]}

    nums = [
        float(token)
        for token in re.findall(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", stdout)
    ]
    if len(nums) >= 3:
        return {"x": nums[0], "y": nums[1], "z": nums[2]}
    return None


async def _fetch_pose(name: str) -> Optional[dict]:
    """Fetch pose of a single Gazebo model."""
    pose_cmds = [
        ["gz", "model", "-m", name, "-p"],
        ["gz", "model", "--model", name, "--pose"],
    ]
    for cmd in pose_cmds:
        out, _, code = await _run_cmd(cmd, timeout=2.0)
        if code == 0 and out and not _looks_like_gz_error_output(out):
            p = _parse_pose(out)
            if p is not None:
                return {"name": name, "x": p["x"], "y": p["y"], "z": p["z"]}
    return None


async def _list_models() -> Tuple[Optional[str], Optional[str]]:
    """Try multiple gz command variants to list models."""
    list_cmds = [
        ["gz", "model", "-l"],
        ["gz", "model", "--list"],
    ]
    last_err = None
    for cmd in list_cmds:
        out, err, code = await _run_cmd(cmd, timeout=3.0)
        if code == 0 and out and not _looks_like_gz_error_output(out):
            return out, None
        if err:
            last_err = err
        elif out:
            last_err = out
    return None, last_err


async def _list_topics() -> Tuple[Optional[str], Optional[str]]:
    out, err, code = await _run_cmd(["gz", "topic", "-l"], timeout=3.0)
    if code == 0 and out and not _looks_like_gz_error_output(out):
        return out, None
    if err:
        return None, err
    if out:
        return None, out
    return None, "failed to list Gazebo topics."


def _select_pose_topic(stdout: str) -> Optional[str]:
    topics = [line.strip() for line in stdout.splitlines() if line.strip()]
    for suffix in _MODEL_POSE_TOPIC_SUFFIXES:
        for topic in topics:
            if topic.startswith("/world/") and topic.endswith(suffix):
                return topic
    return None


def _extract_pose_blocks(stdout: str) -> List[str]:
    blocks: List[str] = []
    current: List[str] = []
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


def _parse_pose_topic_message(stdout: str) -> List[dict]:
    poses: List[dict] = []
    seen = set()

    for block in _extract_pose_blocks(stdout):
        name_match = re.search(r'\bname:\s*"([^"]+)"', block)
        if not name_match:
            continue

        name = _normalize_model_name(name_match.group(1))
        if not name or name in seen or "::" in name:
            continue

        position_block = re.search(r"position\s*\{(.*?)\}", block, flags=re.DOTALL)
        if not position_block:
            continue

        pose = _parse_pose(position_block.group(1))
        if pose is None:
            continue

        poses.append({"name": name, "x": pose["x"], "y": pose["y"], "z": pose["z"]})
        seen.add(name)

    return poses


async def _get_models_from_pose_topic() -> Tuple[Optional[List[dict]], Optional[str]]:
    topics_out, topics_err = await _list_topics()
    if topics_out is None:
        return None, topics_err

    pose_topic = _select_pose_topic(topics_out)
    if pose_topic is None:
        return None, "No Gazebo pose topic was found."

    out, err, code = await _run_cmd(
        ["gz", "topic", "-e", "-n", "1", "-t", pose_topic],
        timeout=4.0,
    )
    if code != 0 or not out or _looks_like_gz_error_output(out):
        if err:
            return None, err
        if out:
            return None, out
        return None, f"Failed to read pose topic {pose_topic}."

    poses = _parse_pose_topic_message(out)
    if poses:
        return poses, None
    return None, f"Unable to parse any model poses from topic {pose_topic}."


async def _wait_until_connected(drone: System) -> None:
    async for state in drone.core.connection_state():
        if state.is_connected:
            return


async def _is_drone_in_air(drone: System) -> bool:
    async for in_air in drone.telemetry.in_air():
        return bool(in_air)
    return False


async def _read_ned_sample(drone: System) -> Tuple[float, float, float, float]:
    async for ned in drone.telemetry.position_velocity_ned():
        velocity = ned.velocity
        speed = math.sqrt(
            velocity.north_m_s ** 2 +
            velocity.east_m_s ** 2 +
            velocity.down_m_s ** 2
        )
        return (
            ned.position.north_m,
            ned.position.east_m,
            -ned.position.down_m,
            speed,
        )

    raise RuntimeError("Unable to read drone position sample.")


def _is_stable_hover(samples: Deque[Tuple[float, float, float, float]]) -> bool:
    if len(samples) < _STABLE_SAMPLE_COUNT:
        return False

    avg_n = sum(sample[0] for sample in samples) / len(samples)
    avg_e = sum(sample[1] for sample in samples) / len(samples)
    avg_u = sum(sample[2] for sample in samples) / len(samples)

    max_speed = max(sample[3] for sample in samples)
    max_position_deviation = max(
        math.sqrt(
            (sample[0] - avg_n) ** 2 +
            (sample[1] - avg_e) ** 2 +
            (sample[2] - avg_u) ** 2
        )
        for sample in samples
    )

    return (
        max_speed <= _STABLE_SPEED_THRESHOLD_M_S and
        max_position_deviation <= _STABLE_POSITION_THRESHOLD_M
    )


def _average_position(samples: Deque[Tuple[float, float, float, float]]) -> Tuple[float, float, float]:
    count = len(samples)
    return (
        sum(sample[0] for sample in samples) / count,
        sum(sample[1] for sample in samples) / count,
        sum(sample[2] for sample in samples) / count,
    )


def _looks_like_drone_model(name: str) -> bool:
    lowered = name.lower()
    return any(keyword in lowered for keyword in _DRONE_MODEL_KEYWORDS)


async def _get_drone_position_ned(wait_for_stable_hover: bool = False) -> Tuple[float, float, float]:
    """Return drone position as north/east/up in meters relative to home."""
    drone = await get_shared_drone()

    if not wait_for_stable_hover:
        north, east, up, _ = await _read_ned_sample(drone)
        return north, east, up

    if not await _is_drone_in_air(drone):
        raise RuntimeError("Drone must be in the air and hovering stably before scanning for nearby objects.")

    samples: Deque[Tuple[float, float, float, float]] = deque(maxlen=_STABLE_SAMPLE_COUNT)
    loop = asyncio.get_running_loop()
    deadline = loop.time() + _STABLE_HOVER_TIMEOUT_SEC

    while loop.time() < deadline:
        samples.append(await _read_ned_sample(drone))
        if _is_stable_hover(samples):
            return _average_position(samples)
        await asyncio.sleep(_STABLE_SAMPLE_INTERVAL_SEC)

    raise RuntimeError(
        "Drone is not stable enough for scanning yet. Keep it hovering in place for about "
        f"{_STABLE_SAMPLE_COUNT * _STABLE_SAMPLE_INTERVAL_SEC:.1f} seconds and try again."
    )


async def get_nearby_objects_data(
    max_distance: float = 20.0,
    drone_position: Optional[Tuple[float, float, float]] = None,
    wait_for_stable_hover: bool = False,
) -> Tuple[Tuple[float, float, float], List[dict]]:
    """
    Return structured nearby-object data so navigation skills can reuse it.
    `drone_position` is (north, east, up); when omitted, it is read from MAVSDK.
    """
    max_distance = float(max_distance) if max_distance is not None else 20.0
    if max_distance <= 0:
        raise ValueError("max_distance must be greater than 0.")

    if shutil.which("gz") is None:
        raise RuntimeError("'gz' command not found. Please source Gazebo environment first.")

    if drone_position is None:
        drone_n, drone_e, drone_u = await _get_drone_position_ned(
            wait_for_stable_hover=wait_for_stable_hover
        )
    else:
        drone_n, drone_e, drone_u = drone_position

    topic_results, topic_err = await _get_models_from_pose_topic()
    if topic_results is not None:
        results = topic_results
    else:
        out, err = await _list_models()
        if out is None:
            details = []
            if topic_err:
                details.append(f"pose topic error: {topic_err}")
            if err:
                details.append(f"gz model error: {err}")
            detail_text = " | ".join(details)
            if detail_text:
                raise RuntimeError(
                    "failed to read Gazebo object poses. Ensure Gazebo Sim 8 is running. "
                    f"Details: {detail_text}"
                )
            raise RuntimeError("failed to read Gazebo object poses. Ensure Gazebo Sim 8 is running.")

        names = _parse_model_names(out)
        if not names:
            return (drone_n, drone_e, drone_u), []
        results = await asyncio.gather(*[_fetch_pose(n) for n in names])

    nearby = []
    for item in results:
        if not item:
            continue

        name = item["name"]
        if name.lower() in _BACKGROUND_MODELS:
            continue

        rel_n = item["x"] - drone_n
        rel_e = item["y"] - drone_e
        rel_u = item["z"] - drone_u
        distance = math.sqrt(rel_n ** 2 + rel_e ** 2 + rel_u ** 2)

        # Ignore the drone airframe itself and any model nearly coincident with it.
        if distance < _SELF_FILTER_DISTANCE_M:
            continue

        if _looks_like_drone_model(name) and distance < 2.0:
            continue

        if distance <= max_distance:
            nearby.append(
                {
                    "name": name,
                    "x": item["x"],
                    "y": item["y"],
                    "z": item["z"],
                    "distance": distance,
                    "rel_n": rel_n,
                    "rel_e": rel_e,
                    "rel_u": rel_u,
                }
            )

    nearby.sort(key=lambda obj: obj["distance"])
    return (drone_n, drone_e, drone_u), nearby


def _format_nearby_objects(
    drone_position: Tuple[float, float, float],
    nearby: List[dict],
    max_distance: float,
) -> str:
    drone_n, drone_e, drone_u = drone_position
    if not nearby:
        return (
            "Kỹ năng: quét vật thể\n"
            "Trạng thái: hoàn tất\n"
            f"Phạm vi quét: {max_distance:.1f}m\n"
            "Kết quả: không phát hiện vật thể gần drone\n"
            f"Vị trí drone: N={drone_n:.2f} | E={drone_e:.2f} | U={drone_u:.2f}m"
        )

    top_objects = nearby[:3]
    object_lines = " | ".join(
        f"{obj['name']} ({obj['distance']:.1f}m)"
        for obj in top_objects
    )
    return (
        "Kỹ năng: quét vật thể\n"
        "Trạng thái: hoàn tất\n"
        f"Phạm vi quét: {max_distance:.1f}m\n"
        f"Kết quả: phát hiện {len(nearby)} vật thể\n"
        f"Gần nhất: {object_lines}\n"
        f"Vị trí drone: N={drone_n:.2f} | E={drone_e:.2f} | U={drone_u:.2f}m"
    )


async def get_objects(
    max_distance: Annotated[float, "Only return objects within this 3D distance from the drone, in meters."] = 20.0
) -> Annotated[str, "List of nearby detected objects and their 3D coordinates relative to the drone"]:
    """
    Wait until the drone is hovering stably, then return nearby Gazebo models
    that fall within a scan radius centered on the drone.
    """
    try:
        drone_position, nearby = await get_nearby_objects_data(
            max_distance=max_distance,
            wait_for_stable_hover=True,
        )
        return _format_nearby_objects(drone_position, nearby, float(max_distance))
    except Exception as e:
        return (
            "Kỹ năng: quét vật thể\n"
            "Trạng thái: lỗi\n"
            "Bước lỗi: đọc dữ liệu môi trường\n"
            "Nguyên nhân: Exception\n"
            f"Chi tiết: {e}"
        )


if __name__ == "__main__":
    print(asyncio.run(get_objects()))
