import asyncio
from typing import Annotated

from agent_d.skills.drone_session import (
    format_error_report,
    format_position,
    format_success_report,
    get_shared_drone,
    is_drone_in_air,
    read_local_position,
    stop_offboard_and_hold,
    wait_until_altitude_reached,
    wait_for_global_position_ready,
)


async def takeoff(
    height: Annotated[float, "Altitude to reach after takeoff"] = 5.0
) -> Annotated[str, "A message indicating the status"]:
    try:
        height = float(height) if height is not None else 5.0
        if height <= 0:
            return format_error_report("cất cánh", "kiểm tra đầu vào", "Độ cao phải lớn hơn 0.")

        drone = await get_shared_drone()
        print("[Cất cánh] Đã kết nối với Drone")

        if await is_drone_in_air(drone):
            north, east, altitude = await read_local_position(drone)
            return format_success_report(
                "cất cánh",
                f"U={height:.1f}m",
                "drone đã ở trên không",
                "không cần cất cánh thêm",
                format_position(north, east, altitude),
            )

        print("[Cất cánh] Đang chờ ước lượng vị trí toàn cục...")
        gps_wait = await wait_for_global_position_ready(drone)

        print("[Cất cánh] Đang arm drone...")
        await drone.action.arm()

        print(f"[Cất cánh] Đang cất cánh lên {height:.1f} m...")
        await drone.action.set_takeoff_altitude(height)
        await drone.action.takeoff()

        print(f"[Cất cánh] Đang chờ drone đạt gần {height:.1f} m...")
        _, _, _, elapsed = await wait_until_altitude_reached(drone, height)

        await stop_offboard_and_hold(drone)
        north, east, altitude = await read_local_position(drone)
        return format_success_report(
            "cất cánh",
            f"độ cao={height:.1f}m",
            f"GPS sẵn sàng sau {gps_wait:.1f} giây, đạt gần mục tiêu sau {elapsed:.1f} giây",
            "cất cánh thành công",
            format_position(north, east, altitude),
        )

    except Exception as e:
        return format_error_report("cất cánh", "thực thi lệnh", e)


if __name__ == "__main__":
    import sys

    height = float(sys.argv[1]) if len(sys.argv) > 1 else 5.0
    asyncio.run(takeoff(height))
