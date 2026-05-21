import asyncio
from typing import Annotated

from mavsdk.offboard import OffboardError, PositionNedYaw

from agent_d.skills.drone_session import (
    format_error_report,
    format_position,
    format_success_report,
    get_shared_drone,
    is_drone_in_air,
    read_local_position,
    stop_offboard_and_hold,
    wait_until_altitude_reached,
    wait_until_position_reached,
    wait_for_global_position_ready,
)


async def hover_at_location(
    x: Annotated[float, "North coordinate to hover at"] = 0.0,
    y: Annotated[float, "East coordinate to hover at"] = 0.0,
    z: Annotated[float, "Altitude to hover at"] = 5.0,
) -> Annotated[str, "A message indicating the status"]:
    try:
        x = float(x) if x is not None else 0.0
        y = float(y) if y is not None else 0.0
        z = float(z) if z is not None else 5.0
        if z <= 0:
            z = 5.0

        drone = await get_shared_drone()
        print("[Hover] Đã kết nối với drone.")

        if not await is_drone_in_air(drone):
            print("[Hover] Drone đang ở mặt đất. Tiến hành cất cánh trước...")
            await wait_for_global_position_ready(drone)
            await drone.action.arm()
            await drone.action.set_takeoff_altitude(z)
            await drone.action.takeoff()
            print(f"[Hover] Đang chờ drone đạt gần {z:.1f} m...")
            await wait_until_altitude_reached(drone, z)

        cur_n, cur_e, cur_u = await read_local_position(drone)

        print("[Hover] Đang đặt điểm offboard ban đầu...")
        await drone.offboard.set_position_ned(
            PositionNedYaw(cur_n, cur_e, -cur_u, 0.0)
        )

        print("[Hover] Đang bật chế độ offboard...")
        try:
            await drone.offboard.start()
        except OffboardError as error:
            return f"Failed to start offboard: {error._result.result}"

        print(f"[Hover] Đang di chuyển tới N={x}, E={y}, cao độ={z} m...")
        await drone.offboard.set_position_ned(PositionNedYaw(x, y, -z, 0.0))

        print("[Hover] Đang chờ drone ổn định tại vị trí mục tiêu...")
        _, _, _, elapsed = await wait_until_position_reached(drone, x, y, z)

        await stop_offboard_and_hold(drone)
        hold_n, hold_e, hold_u = await read_local_position(drone)
        return format_success_report(
            "hover",
            f"N={x:.2f} | E={y:.2f} | U={z:.2f}m",
            f"đã ổn định gần mục tiêu sau {elapsed:.1f} giây",
            "đang giữ vị trí",
            format_position(hold_n, hold_e, hold_u),
        )

    except Exception as e:
        return format_error_report("hover", "thực thi lệnh", e)


if __name__ == "__main__":
    import sys

    x = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
    y = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    z = float(sys.argv[3]) if len(sys.argv) > 3 else 5.0
    asyncio.run(hover_at_location(x, y, z))
