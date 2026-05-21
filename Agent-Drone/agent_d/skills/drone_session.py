import asyncio
import math
from contextlib import suppress
from typing import Optional

from mavsdk import System
from mavsdk.offboard import OffboardError, PositionNedYaw


_SYSTEM_ADDRESS = "udpin://0.0.0.0:14540"
_CONNECT_TIMEOUT_SEC = 5.0
_GLOBAL_POSITION_TIMEOUT_SEC = 15.0

_shared_drone: Optional[System] = None
_connection_lock = asyncio.Lock()
_cancel_requested = False


class CommandCancelledError(Exception):
    pass


async def _wait_until_connected(drone: System, timeout_sec: float = _CONNECT_TIMEOUT_SEC) -> None:
    async def _wait() -> None:
        async for state in drone.core.connection_state():
            if state.is_connected:
                return

    await asyncio.wait_for(_wait(), timeout=timeout_sec)


async def get_shared_drone() -> System:
    global _shared_drone

    async with _connection_lock:
        if _shared_drone is None:
            drone = System()
            await drone.connect(system_address=_SYSTEM_ADDRESS)
            await _wait_until_connected(drone)
            _shared_drone = drone

        return _shared_drone


async def close_shared_drone() -> None:
    global _shared_drone

    async with _connection_lock:
        _shared_drone = None


def request_command_cancel() -> None:
    global _cancel_requested
    _cancel_requested = True


def clear_command_cancel() -> None:
    global _cancel_requested
    _cancel_requested = False


def is_command_cancel_requested() -> bool:
    return _cancel_requested


def raise_if_command_cancelled() -> None:
    if _cancel_requested:
        raise CommandCancelledError("Lệnh hiện tại đã bị huỷ theo yêu cầu người dùng.")


async def is_drone_in_air(drone: System) -> bool:
    async for in_air in drone.telemetry.in_air():
        return bool(in_air)
    return False


async def read_local_position(drone: System) -> tuple[float, float, float]:
    async for ned in drone.telemetry.position_velocity_ned():
        return (
            ned.position.north_m,
            ned.position.east_m,
            max(0.0, -ned.position.down_m),
        )
    raise RuntimeError("Unable to read local drone position.")


async def read_current_yaw(drone: System) -> float:
    async for attitude in drone.telemetry.attitude_euler():
        return attitude.yaw_deg
    raise RuntimeError("Unable to read current yaw.")


async def stop_offboard(drone: System) -> None:
    with suppress(Exception):
        await drone.offboard.stop()


async def stop_offboard_and_hold(drone: System) -> None:
    await stop_offboard(drone)
    if not await is_drone_in_air(drone):
        return
    with suppress(Exception):
        await drone.action.hold()


async def sleep_with_cancel(duration_sec: float, interval_sec: float = 0.2) -> None:
    deadline = asyncio.get_running_loop().time() + max(0.0, duration_sec)
    while True:
        raise_if_command_cancelled()
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            return
        await asyncio.sleep(min(interval_sec, remaining))


async def wait_for_global_position_ready(
    drone: System,
    timeout_sec: float = _GLOBAL_POSITION_TIMEOUT_SEC,
) -> float:
    started_at = asyncio.get_running_loop().time()

    async def _wait() -> None:
        async for health in drone.telemetry.health():
            raise_if_command_cancelled()
            if health.is_global_position_ok and health.is_home_position_ok:
                return

    try:
        await asyncio.wait_for(_wait(), timeout=timeout_sec)
    except asyncio.TimeoutError as exc:
        raise TimeoutError(
            "Drone chưa sẵn sàng GPS/home position để thực hiện lệnh. "
            f"Đã chờ {timeout_sec:.1f}s."
        ) from exc

    return asyncio.get_running_loop().time() - started_at


def estimate_takeoff_sleep(target_altitude_m: float) -> float:
    return max(6.0, min(20.0, 3.0 + max(0.0, target_altitude_m) * 1.0))


def estimate_move_sleep(
    current_north: float,
    current_east: float,
    current_altitude: float,
    target_north: float,
    target_east: float,
    target_altitude: float,
) -> float:
    horizontal_distance = math.sqrt(
        (target_north - current_north) ** 2 +
        (target_east - current_east) ** 2
    )
    vertical_distance = abs(target_altitude - current_altitude)
    travel_time = max(horizontal_distance / 2.0, vertical_distance / 1.0)
    return max(4.0, min(30.0, travel_time + 4.0))


def estimate_yaw_sleep(current_yaw_deg: float, target_yaw_deg: float) -> float:
    yaw_error = abs((target_yaw_deg - current_yaw_deg + 180.0) % 360.0 - 180.0)
    return max(2.0, min(10.0, 2.0 + yaw_error / 45.0))


def estimate_takeoff_timeout(target_altitude_m: float) -> float:
    return estimate_takeoff_sleep(target_altitude_m) + 12.0


def estimate_move_timeout(
    current_north: float,
    current_east: float,
    current_altitude: float,
    target_north: float,
    target_east: float,
    target_altitude: float,
) -> float:
    return estimate_move_sleep(
        current_north,
        current_east,
        current_altitude,
        target_north,
        target_east,
        target_altitude,
    ) + 10.0


def _local_state_from_ned(ned) -> tuple[float, float, float, float]:
    north = ned.position.north_m
    east = ned.position.east_m
    up = max(0.0, -ned.position.down_m)
    speed = math.sqrt(
        ned.velocity.north_m_s ** 2 +
        ned.velocity.east_m_s ** 2 +
        ned.velocity.down_m_s ** 2
    )
    return north, east, up, speed


async def wait_until_altitude_reached(
    drone: System,
    target_altitude: float,
    tolerance_m: float = 0.35,
    stable_samples: int = 3,
    speed_tolerance_m_s: float = 0.7,
    timeout_sec: Optional[float] = None,
    check_cancel: bool = True,
) -> tuple[float, float, float, float]:
    timeout_sec = timeout_sec or estimate_takeoff_timeout(target_altitude)
    started_at = asyncio.get_running_loop().time()
    last_state: Optional[tuple[float, float, float, float]] = None

    async def _wait() -> tuple[float, float, float]:
        consecutive_samples = 0

        async for ned in drone.telemetry.position_velocity_ned():
            if check_cancel:
                raise_if_command_cancelled()
            north, east, up, speed = _local_state_from_ned(ned)
            nonlocal last_state
            last_state = (north, east, up, speed)

            altitude_error = abs(up - target_altitude)
            if altitude_error <= tolerance_m and speed <= speed_tolerance_m_s:
                consecutive_samples += 1
                if consecutive_samples >= stable_samples:
                    return north, east, up
            else:
                consecutive_samples = 0

    try:
        north, east, up = await asyncio.wait_for(_wait(), timeout=timeout_sec)
        elapsed = asyncio.get_running_loop().time() - started_at
        return north, east, up, elapsed
    except asyncio.TimeoutError as exc:
        if last_state is None:
            north, east, up = await read_local_position(drone)
        else:
            north, east, up, _ = last_state
        raise TimeoutError(
            "Drone chưa đạt độ cao mục tiêu "
            f"{target_altitude:.2f}m sau {timeout_sec:.1f}s. Hiện tại: {format_position(north, east, up)}"
        ) from exc


async def wait_until_position_reached(
    drone: System,
    target_north: float,
    target_east: float,
    target_altitude: float,
    horizontal_tolerance_m: float = 0.6,
    vertical_tolerance_m: float = 0.35,
    stable_samples: int = 3,
    speed_tolerance_m_s: float = 0.8,
    timeout_sec: Optional[float] = None,
    check_cancel: bool = True,
) -> tuple[float, float, float, float]:
    current_north, current_east, current_altitude = await read_local_position(drone)
    timeout_sec = timeout_sec or estimate_move_timeout(
        current_north,
        current_east,
        current_altitude,
        target_north,
        target_east,
        target_altitude,
    )
    started_at = asyncio.get_running_loop().time()
    last_state: Optional[tuple[float, float, float, float]] = None

    async def _wait() -> tuple[float, float, float]:
        consecutive_samples = 0

        async for ned in drone.telemetry.position_velocity_ned():
            if check_cancel:
                raise_if_command_cancelled()
            north, east, up, speed = _local_state_from_ned(ned)
            nonlocal last_state
            last_state = (north, east, up, speed)

            horizontal_error = math.sqrt(
                (target_north - north) ** 2 +
                (target_east - east) ** 2
            )
            vertical_error = abs(target_altitude - up)

            if (
                horizontal_error <= horizontal_tolerance_m and
                vertical_error <= vertical_tolerance_m and
                speed <= speed_tolerance_m_s
            ):
                consecutive_samples += 1
                if consecutive_samples >= stable_samples:
                    return north, east, up
            else:
                consecutive_samples = 0

    try:
        north, east, up = await asyncio.wait_for(_wait(), timeout=timeout_sec)
        elapsed = asyncio.get_running_loop().time() - started_at
        return north, east, up, elapsed
    except asyncio.TimeoutError as exc:
        if last_state is None:
            north, east, up = await read_local_position(drone)
        else:
            north, east, up, _ = last_state
        raise TimeoutError(
            "Drone chưa tới vị trí mục tiêu "
            f"N={target_north:.2f} | E={target_east:.2f} | U={target_altitude:.2f}m "
            f"sau {timeout_sec:.1f}s. Hiện tại: {format_position(north, east, up)}"
        ) from exc


async def wait_until_landed(
    drone: System,
    timeout_sec: float = 45.0,
    check_cancel: bool = True,
) -> tuple[bool, float]:
    started_at = asyncio.get_running_loop().time()

    async def _wait() -> bool:
        async for in_air in drone.telemetry.in_air():
            if check_cancel:
                raise_if_command_cancelled()
            if not in_air:
                return True

    try:
        landed = await asyncio.wait_for(_wait(), timeout=timeout_sec)
    except asyncio.TimeoutError:
        landed = False
    elapsed = asyncio.get_running_loop().time() - started_at
    return landed, elapsed


async def capture_drone_snapshot() -> Optional[dict]:
    try:
        drone = await get_shared_drone()
        in_air = await is_drone_in_air(drone)
        north, east, up = await read_local_position(drone)
        yaw = await read_current_yaw(drone)
        return {
            "in_air": in_air,
            "north": north,
            "east": east,
            "up": up,
            "yaw": yaw,
        }
    except Exception:
        return None


async def restore_drone_snapshot(snapshot: Optional[dict]) -> str:
    await asyncio.sleep(0.1)
    drone = await get_shared_drone()
    await stop_offboard(drone)

    if not snapshot:
        if await is_drone_in_air(drone):
            await drone.action.hold()
            north, east, up = await read_local_position(drone)
            yaw = await read_current_yaw(drone)
            return format_success_report(
                "huỷ lệnh",
                "dừng lệnh hiện tại",
                "không có snapshot trước lệnh",
                "đã chuyển drone về chế độ hold an toàn",
                format_pose(north, east, up, yaw),
            )
        return format_success_report(
            "huỷ lệnh",
            "dừng lệnh hiện tại",
            "không có snapshot trước lệnh",
            "drone đã ở trạng thái an toàn",
            "mặt đất",
        )

    target_in_air = bool(snapshot.get("in_air", False))
    target_north = float(snapshot.get("north", 0.0))
    target_east = float(snapshot.get("east", 0.0))
    target_up = max(0.0, float(snapshot.get("up", 0.0)))
    target_yaw = float(snapshot.get("yaw", 0.0))

    if not target_in_air:
        if await is_drone_in_air(drone):
            await drone.action.land()
            landed, elapsed = await wait_until_landed(
                drone,
                timeout_sec=30.0,
                check_cancel=False,
            )
            if landed:
                return format_success_report(
                    "huỷ lệnh",
                    "quay về trạng thái trước lệnh",
                    f"đã hạ cánh sau {elapsed:.1f} giây",
                    "đã phục hồi trạng thái trước lệnh",
                    "mặt đất",
                )
            return format_success_report(
                "huỷ lệnh",
                "quay về trạng thái trước lệnh",
                f"đã chờ {elapsed:.1f} giây để hạ cánh",
                "đang tiếp tục hạ cánh về trạng thái cũ",
                "đang chờ cập nhật",
            )
        return format_success_report(
            "huỷ lệnh",
            "quay về trạng thái trước lệnh",
            "drone đã ở mặt đất",
            "không cần phục hồi thêm",
            "mặt đất",
        )

    if not await is_drone_in_air(drone):
        return format_success_report(
            "huỷ lệnh",
            "quay về trạng thái trước lệnh",
            "snapshot trước lệnh ở trên không nhưng drone hiện đã ở mặt đất",
            "không thể phục hồi chính xác tư thế cũ",
            "mặt đất",
        )

    cur_n, cur_e, cur_u = await read_local_position(drone)
    cur_yaw = await read_current_yaw(drone)

    await drone.offboard.set_position_ned(PositionNedYaw(cur_n, cur_e, -cur_u, cur_yaw))
    try:
        await drone.offboard.start()
    except OffboardError as exc:
        await stop_offboard_and_hold(drone)
        return format_error_report("huỷ lệnh", "khởi động offboard để phục hồi trạng thái", exc)

    await drone.offboard.set_position_ned(
        PositionNedYaw(target_north, target_east, -target_up, target_yaw)
    )
    _, _, _, elapsed = await wait_until_position_reached(
        drone,
        target_north,
        target_east,
        target_up,
        timeout_sec=20.0,
        check_cancel=False,
    )
    await stop_offboard_and_hold(drone)

    hold_n, hold_e, hold_u = await read_local_position(drone)
    hold_yaw = await read_current_yaw(drone)
    return format_success_report(
        "huỷ lệnh",
        "quay về trạng thái trước lệnh",
        f"đã phục hồi vị trí sau {elapsed:.1f} giây",
        "đã quay về trạng thái trước lệnh",
        format_pose(hold_n, hold_e, hold_u, hold_yaw),
    )


def format_position(north: float, east: float, up: float) -> str:
    return f"N={north:.2f} | E={east:.2f} | U={up:.2f}m"


def format_pose(north: float, east: float, up: float, yaw: float) -> str:
    return f"N={north:.2f} | E={east:.2f} | U={up:.2f}m | Yaw={yaw:.1f}°"

def format_success_report(
    skill: str,
    target: str,
    progress: str,
    result: str,
    current: str,
    extra: Optional[str] = None,
) -> str:
    lines = [
        f"Kỹ năng: {skill}",
        "Trạng thái: hoàn tất",
        f"Mục tiêu: {target}",
        f"Tiến trình: {progress}",
        f"Kết quả: {result}",
        f"Hiện tại: {current}",
    ]
    if extra:
        lines.append(f"Ghi chú: {extra}")
    return "\n".join(lines)


def format_error_report(skill: str, step: str, error: Exception | str) -> str:
    if isinstance(error, Exception):
        error_name = type(error).__name__
        error_text = str(error)
    else:
        error_name = "Lỗi"
        error_text = str(error)

    return "\n".join(
        [
            f"Kỹ năng: {skill}",
            "Trạng thái: lỗi",
            f"Bước lỗi: {step}",
            f"Nguyên nhân: {error_name}",
            f"Chi tiết: {error_text}",
        ]
    )
