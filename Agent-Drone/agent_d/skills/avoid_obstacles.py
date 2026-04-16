import asyncio
import math
from typing import Annotated, Iterable

from mavsdk.offboard import OffboardError, PositionNedYaw

from agent_d.skills.drone_session import (
    format_error_report,
    format_position,
    format_success_report,
    get_shared_drone,
    is_drone_in_air,
    read_current_yaw,
    read_local_position,
    sleep_with_cancel,
    stop_offboard_and_hold,
    wait_until_altitude_reached,
    wait_for_global_position_ready,
)
from agent_d.skills.get_objects import get_nearby_objects_data


def _vector_norm(vector: Iterable[float]) -> float:
    values = list(vector)
    return math.sqrt(sum(v * v for v in values))


def _normalize(vector: Iterable[float]) -> tuple[float, float, float]:
    values = tuple(vector)
    norm = _vector_norm(values)
    if norm < 1e-6:
        return (0.0, 0.0, 0.0)
    return tuple(v / norm for v in values)


def _compute_navigation_direction(
    current_n: float,
    current_e: float,
    current_u: float,
    target_n: float,
    target_e: float,
    target_u: float,
    obstacles: list[dict],
    safe_distance: float,
) -> tuple[tuple[float, float, float], int]:
    to_target = (
        target_n - current_n,
        target_e - current_e,
        target_u - current_u,
    )
    attractive = _normalize(to_target)

    repulsive = [0.0, 0.0, 0.0]
    close_count = 0

    for obstacle in obstacles:
        distance = max(obstacle["distance"], 0.25)
        if distance > safe_distance:
            continue

        close_count += 1
        away = (
            current_n - obstacle["x"],
            current_e - obstacle["y"],
            current_u - obstacle["z"],
        )
        away_unit = _normalize(away)
        strength = ((safe_distance - distance) / safe_distance) ** 2

        repulsive[0] += away_unit[0] * 2.8 * strength
        repulsive[1] += away_unit[1] * 2.8 * strength
        repulsive[2] += away_unit[2] * 0.8 * strength

    combined = [
        attractive[0] * 1.6 + repulsive[0],
        attractive[1] * 1.6 + repulsive[1],
        attractive[2] * 0.8 + repulsive[2],
    ]
    return _normalize(combined if _vector_norm(combined) > 1e-6 else to_target), close_count


async def fly_to_with_obstacle_avoidance(
    x: Annotated[float, "Target north offset in meters"] = 0.0,
    y: Annotated[float, "Target east offset in meters"] = 0.0,
    z: Annotated[float, "Target altitude in meters (positive up)"] = 5.0,
    detection_radius: Annotated[float, "Obstacle scan radius around the drone in meters"] = 10.0,
    safe_distance: Annotated[float, "Minimum desired clearance from detected obstacles in meters"] = 3.0,
    step_size: Annotated[float, "Maximum movement per planning step in meters"] = 1.5,
) -> Annotated[str, "Status message after navigating with obstacle avoidance"]:
    try:
        x = float(x) if x is not None else 0.0
        y = float(y) if y is not None else 0.0
        z = float(z) if z is not None else 5.0
        detection_radius = float(detection_radius) if detection_radius is not None else 10.0
        safe_distance = float(safe_distance) if safe_distance is not None else 3.0
        step_size = float(step_size) if step_size is not None else 1.5

        if z <= 0:
            return format_error_report("bay tránh vật cản", "kiểm tra đầu vào", "Độ cao phải lớn hơn 0.")
        if detection_radius <= 0 or safe_distance <= 0 or step_size <= 0:
            return format_error_report(
                "bay tránh vật cản",
                "kiểm tra đầu vào",
                "detection_radius, safe_distance và step_size phải lớn hơn 0.",
            )

        drone = await get_shared_drone()
        print("[Tránh vật cản] Đã kết nối với drone.")

        if not await is_drone_in_air(drone):
            print("[Tránh vật cản] Drone đang ở mặt đất. Tiến hành cất cánh trước...")
            await wait_for_global_position_ready(drone)
            await drone.action.arm()
            await drone.action.set_takeoff_altitude(max(z, 5.0))
            await drone.action.takeoff()
            print(f"[Tránh vật cản] Đang chờ drone đạt gần {max(z, 5.0):.1f} m...")
            await wait_until_altitude_reached(drone, max(z, 5.0))

        cur_n, cur_e, cur_u = await read_local_position(drone)
        cur_yaw = await read_current_yaw(drone)

        await drone.offboard.set_position_ned(PositionNedYaw(cur_n, cur_e, -cur_u, cur_yaw))
        try:
            await drone.offboard.start()
        except OffboardError as error:
            return f"Failed to start offboard mode: {error._result.result}"

        target_n, target_e, target_u = x, y, z
        avoidance_events = 0
        reached = False

        for _ in range(120):
            cur_n, cur_e, cur_u = await read_local_position(drone)
            delta = (target_n - cur_n, target_e - cur_e, target_u - cur_u)
            distance_to_target = _vector_norm(delta)
            if distance_to_target <= 0.75:
                reached = True
                break

            _, nearby_objects = await get_nearby_objects_data(
                max_distance=detection_radius,
                drone_position=(cur_n, cur_e, cur_u),
            )
            direction, close_count = _compute_navigation_direction(
                cur_n,
                cur_e,
                cur_u,
                target_n,
                target_e,
                target_u,
                nearby_objects,
                safe_distance,
            )
            if close_count > 0:
                avoidance_events += 1

            travel = min(step_size, distance_to_target)
            next_n = cur_n + direction[0] * travel
            next_e = cur_e + direction[1] * travel
            next_u = max(0.8, cur_u + direction[2] * travel)

            horizontal_norm = math.sqrt(direction[0] ** 2 + direction[1] ** 2)
            if horizontal_norm > 1e-6:
                yaw = math.degrees(math.atan2(direction[1], direction[0]))
            else:
                yaw = await read_current_yaw(drone)

            print(
                f"[Tránh vật cản] Đang di chuyển tới N={next_n:.2f}, E={next_e:.2f}, "
                f"cao độ={next_u:.2f} m với {len(nearby_objects)} vật thể gần drone."
            )
            await drone.offboard.set_position_ned(PositionNedYaw(next_n, next_e, -next_u, yaw))
            await sleep_with_cancel(0.35)

        await stop_offboard_and_hold(drone)
        hold_n, hold_e, hold_u = await read_local_position(drone)

        if reached:
            return format_success_report(
                "bay tránh vật cản",
                f"N={x:.2f} | E={y:.2f} | U={z:.2f}m",
                f"đã tránh vật cản {avoidance_events} lần",
                "đã hoàn thành lệnh bay",
                format_position(hold_n, hold_e, hold_u),
            )

        return format_success_report(
            "bay tránh vật cản",
            f"N={x:.2f} | E={y:.2f} | U={z:.2f}m",
            f"đã tránh vật cản {avoidance_events} lần",
            "đã dừng ở vị trí an toàn gần mục tiêu",
            format_position(hold_n, hold_e, hold_u),
        )

    except Exception as e:
        return format_error_report("bay tránh vật cản", "thực thi lệnh", e)


if __name__ == "__main__":
    import sys

    x = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
    y = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    z = float(sys.argv[3]) if len(sys.argv) > 3 else 5.0
    detection_radius = float(sys.argv[4]) if len(sys.argv) > 4 else 10.0
    safe_distance = float(sys.argv[5]) if len(sys.argv) > 5 else 3.0
    step_size = float(sys.argv[6]) if len(sys.argv) > 6 else 1.5
    asyncio.run(
        fly_to_with_obstacle_avoidance(
            x,
            y,
            z,
            detection_radius,
            safe_distance,
            step_size,
        )
    )
