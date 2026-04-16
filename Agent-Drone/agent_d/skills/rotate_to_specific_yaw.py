import asyncio
from typing import Annotated

from mavsdk.offboard import OffboardError, PositionNedYaw

from agent_d.skills.drone_session import (
    estimate_yaw_sleep,
    format_error_report,
    format_pose,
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


async def rotate_to_yaw(
    yaw: Annotated[float, "Yaw angle in degrees (0=North, 90=East, 180=South, 270=West)"] = 0.0
) -> Annotated[str, "A message indicating the status"]:
    try:
        yaw = float(yaw) if yaw is not None else 0.0
        drone = await get_shared_drone()
        print("[Yaw] Đã kết nối với drone.")

        if not await is_drone_in_air(drone):
            print("[Yaw] Drone đang ở mặt đất. Tiến hành cất cánh trước...")
            await wait_for_global_position_ready(drone)
            await drone.action.arm()
            await drone.action.set_takeoff_altitude(5.0)
            await drone.action.takeoff()
            print("[Yaw] Đang chờ drone đạt gần 5.0 m...")
            await wait_until_altitude_reached(drone, 5.0)

        cur_n, cur_e, cur_u = await read_local_position(drone)
        cur_yaw = await read_current_yaw(drone)

        print("[Yaw] Đang đặt điểm offboard ban đầu...")
        await drone.offboard.set_position_ned(
            PositionNedYaw(cur_n, cur_e, -cur_u, cur_yaw)
        )

        print("[Yaw] Đang bật chế độ offboard...")
        try:
            await drone.offboard.start()
        except OffboardError as error:
            return f"Failed to start offboard: {error._result.result}"

        print(f"[Yaw] Đang xoay drone đến yaw={yaw:.1f} độ...")
        await drone.offboard.set_position_ned(PositionNedYaw(cur_n, cur_e, -cur_u, yaw))

        sleep_time = estimate_yaw_sleep(cur_yaw, yaw)
        print(f"[Yaw] Chờ khoảng {sleep_time:.1f} giây để hoàn thành xoay...")
        await sleep_with_cancel(sleep_time)

        await stop_offboard_and_hold(drone)
        hold_n, hold_e, hold_u = await read_local_position(drone)
        hold_yaw = await read_current_yaw(drone)
        return format_success_report(
            "xoay yaw",
            f"Yaw={yaw:.1f}°",
            f"đã chờ khoảng {sleep_time:.1f} giây để drone xoay",
            "đã hoàn thành lệnh xoay",
            format_pose(hold_n, hold_e, hold_u, hold_yaw),
        )

    except Exception as e:
        return format_error_report("xoay yaw", "thực thi lệnh", e)


if __name__ == "__main__":
    import sys

    yaw = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
    asyncio.run(rotate_to_yaw(yaw))
