import asyncio
import math
from typing import Annotated

from mavsdk.offboard import OffboardError, PositionNedYaw

from agent_d.skills.drone_session import (
    format_error_report,
    format_position,
    format_success_report,
    get_shared_drone,
    is_drone_in_air,
    read_local_position,
    sleep_with_cancel,
    stop_offboard_and_hold,
    wait_until_altitude_reached,
    wait_until_position_reached,
    wait_for_global_position_ready,
)

async def circle_a_point(
    radius: Annotated[float, "Radius of the circle in meters. Default is 5.0"] = 5.0,
    x_center: Annotated[float, "North coordinate of the center point in meters"] = 0.0,
    y_center: Annotated[float, "East coordinate of the center point in meters"] = 0.0,
    altitude: Annotated[float, "Altitude to maintain during circling in meters. Default is 5.0"] = 5.0,
) -> Annotated[str, "A message indicating the status"]:
    try:
        radius = float(radius) if radius is not None else 5.0
        x_center = float(x_center) if x_center is not None else 0.0
        y_center = float(y_center) if y_center is not None else 0.0
        altitude = float(altitude) if altitude is not None else 5.0

        if radius <= 0:
            return format_error_report("bay vòng tròn", "kiểm tra đầu vào", "Bán kính phải lớn hơn 0.")
        if altitude <= 0:
            altitude = 5.0

        entry_x = x_center + radius
        entry_y = y_center

        drone = await get_shared_drone()
        print("[Bay vòng tròn] Đã kết nối với drone.")

        if not await is_drone_in_air(drone):
            print("[Bay vòng tròn] Drone đang ở mặt đất. Tiến hành cất cánh trước...")
            await wait_for_global_position_ready(drone)
            await drone.action.arm()
            await drone.action.set_takeoff_altitude(altitude)
            await drone.action.takeoff()
            print(f"[Bay vòng tròn] Đang chờ drone đạt gần {altitude:.1f} m...")
            await wait_until_altitude_reached(drone, altitude)

        cur_n, cur_e, cur_u = await read_local_position(drone)
        await drone.offboard.set_position_ned(PositionNedYaw(cur_n, cur_e, -cur_u, 0.0))

        print("[Bay vòng tròn] Đang bật chế độ offboard...")
        try:
            await drone.offboard.start()
        except OffboardError as error:
            return f"Failed to start offboard: {error._result.result}"

        entry_yaw = math.degrees(math.atan2(y_center - entry_y, x_center - entry_x))
        print("[Bay vòng tròn] Đang di chuyển tới điểm vào quỹ đạo...")
        await drone.offboard.set_position_ned(
            PositionNedYaw(entry_x, entry_y, -altitude, entry_yaw)
        )

        print("[Bay vòng tròn] Đang chờ drone tới điểm vào quỹ đạo...")
        await wait_until_position_reached(drone, entry_x, entry_y, altitude)

        print(f"[Bay vòng tròn] Đang bay vòng quanh tâm=({x_center},{y_center}), bán kính={radius} m...")
        steps = 72
        step_delay = 0.5

        for i in range(steps + 1):
            angle = (2 * math.pi / steps) * i
            nx = x_center + radius * math.cos(angle)
            ny = y_center + radius * math.sin(angle)
            yaw = math.degrees(math.atan2(y_center - ny, x_center - nx))
            await drone.offboard.set_position_ned(PositionNedYaw(nx, ny, -altitude, yaw))
            await sleep_with_cancel(step_delay)

        await stop_offboard_and_hold(drone)
        hold_n, hold_e, hold_u = await read_local_position(drone)
        return format_success_report(
            "bay vòng tròn",
            f"Tâm=({x_center:.2f}, {y_center:.2f}) | R={radius:.2f}m | U={altitude:.2f}m",
            f"đã vào quỹ đạo và bay đủ 1 vòng",
            "hoàn thành bay vòng tròn",
            format_position(hold_n, hold_e, hold_u),
        )

    except Exception as e:
        return format_error_report("bay vòng tròn", "thực thi lệnh", e)


if __name__ == "__main__":
    import sys

    radius = float(sys.argv[1]) if len(sys.argv) > 1 else 5.0
    x_center = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    y_center = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
    altitude = float(sys.argv[4]) if len(sys.argv) > 4 else 5.0
    asyncio.run(circle_a_point(radius, x_center, y_center, altitude))
