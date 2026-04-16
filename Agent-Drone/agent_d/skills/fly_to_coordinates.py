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


async def fly_to(
    x: Annotated[float, "North coordinate to fly to"] = 0.0,
    y: Annotated[float, "East coordinate to fly to"] = 0.0,
    z: Annotated[float, "Altitude to fly to"] = 5.0,
) -> Annotated[str, "A message indicating the status"]:
    try:
        x = float(x) if x is not None else 0.0
        y = float(y) if y is not None else 0.0
        z = float(z) if z is not None else 5.0
        if z <= 0:
            return format_error_report("bay tới điểm", "kiểm tra đầu vào", "Độ cao phải lớn hơn 0.")

        drone = await get_shared_drone()
        print("[Bay tới điểm] Đã kết nối với drone.")

        if not await is_drone_in_air(drone):
            print("[Bay tới điểm] Drone đang ở mặt đất. Tiến hành cất cánh trước...")
            await wait_for_global_position_ready(drone)
            await drone.action.arm()
            await drone.action.set_takeoff_altitude(max(z, 5.0))
            await drone.action.takeoff()
            print(f"[Bay tới điểm] Đang chờ drone đạt gần {max(z, 5.0):.1f} m...")
            await wait_until_altitude_reached(drone, max(z, 5.0))

        cur_n, cur_e, cur_u = await read_local_position(drone)

        print("[Bay tới điểm] Đang đặt điểm offboard ban đầu...")
        await drone.offboard.set_position_ned(
            PositionNedYaw(cur_n, cur_e, -cur_u, 0.0)
        )

        print("[Bay tới điểm] Đang bật chế độ offboard...")
        try:
            await drone.offboard.start()
        except OffboardError as error:
            return f"Failed to start offboard mode: {error._result.result}"

        print(f"[Bay tới điểm] Đang bay tới N={x}, E={y}, cao độ={z} m...")
        await drone.offboard.set_position_ned(PositionNedYaw(x, y, -z, 0.0))

        print("[Bay tới điểm] Đang chờ drone tới gần mục tiêu...")
        _, _, _, elapsed = await wait_until_position_reached(drone, x, y, z)

        await stop_offboard_and_hold(drone)
        hold_n, hold_e, hold_u = await read_local_position(drone)
        return format_success_report(
            "bay tới điểm",
            f"N={x:.2f} | E={y:.2f} | U={z:.2f}m",
            f"đã tới gần mục tiêu sau {elapsed:.1f} giây",
            "đã hoàn thành lệnh bay",
            format_position(hold_n, hold_e, hold_u),
        )

    except Exception as e:
        return format_error_report("bay tới điểm", "thực thi lệnh", e)


if __name__ == "__main__":
    import sys

    x = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
    y = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    z = float(sys.argv[3]) if len(sys.argv) > 3 else 5.0
    asyncio.run(fly_to(x, y, z))
