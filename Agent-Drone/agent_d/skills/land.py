import asyncio
from typing import Annotated

from agent_d.skills.drone_session import (
    format_error_report,
    format_position,
    format_success_report,
    get_shared_drone,
    read_local_position,
    stop_offboard,
    wait_until_landed,
)

async def land() ->  Annotated[str, "A message indicating the status"]:
    """
    Lands the drone at its current location.

    Returns:
    bool: True if landing is successful, False otherwise.
    """
    try:
        drone = await get_shared_drone()
        await stop_offboard(drone)
        print("[Hạ cánh] Đã kết nối với drone.")
        
        async for in_air in drone.telemetry.in_air():
            if not in_air:
                north, east, altitude = await read_local_position(drone)
                return format_success_report(
                    "hạ cánh",
                    "hạ xuống vị trí hiện tại",
                    "drone đã ở mặt đất",
                    "không cần hạ cánh thêm",
                    format_position(north, east, altitude),
                )
            break

        print("[Hạ cánh] Đang hạ cánh...")
        start_n, start_e, start_u = await read_local_position(drone)
        await drone.action.land()
        landed, elapsed = await wait_until_landed(drone, timeout_sec=60.0)
        if landed:
            end_n, end_e, end_u = await read_local_position(drone)
            return format_success_report(
                "hạ cánh",
                "hạ xuống vị trí hiện tại",
                f"đã gửi lệnh và chờ {elapsed:.1f} giây để drone đáp",
                "hạ cánh thành công",
                format_position(end_n, end_e, end_u),
                extra=f"Vị trí trước khi hạ cánh: {format_position(start_n, start_e, start_u)}",
            )

        return format_success_report(
            "hạ cánh",
            "hạ xuống vị trí hiện tại",
            f"đã chờ {elapsed:.1f} giây sau khi gửi lệnh hạ cánh",
            "chưa xác nhận hoàn tất tuyệt đối",
            format_position(start_n, start_e, start_u),
        )
    except Exception as e:
        return format_error_report("hạ cánh", "thực thi lệnh", e)
 

if __name__ == "__main__":
    asyncio.run(land())
