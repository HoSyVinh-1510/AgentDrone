import asyncio
from typing import Annotated

from agent_d.skills.drone_session import (
    format_error_report,
    format_success_report,
    get_shared_drone,
    stop_offboard,
    wait_until_landed,
)


async def return_to_launch(
    dummy: Annotated[int, "Ignore this. Always pass 1."] = 1
) -> Annotated[str, "A message indicating the status"]:
    """Returns the drone to its launch/home position and lands."""
    try:
        drone = await get_shared_drone()
        await stop_offboard(drone)
        print("[RTL] Đã kết nối với drone.")

        # Check if already on the ground
        async for in_air in drone.telemetry.in_air():
            if not in_air:
                return format_success_report(
                    "quay về điểm cất cánh",
                    "về home và hạ cánh",
                    "drone đã ở mặt đất",
                    "không cần thực hiện RTL",
                    "mặt đất",
                )
            break

        print("[RTL] Đang gửi lệnh quay về điểm cất cánh...")
        await drone.action.return_to_launch()

        landed, elapsed = await wait_until_landed(drone, timeout_sec=30.0)
        if landed:
            return format_success_report(
                "quay về điểm cất cánh",
                "về home và hạ cánh",
                f"đã gửi lệnh RTL và chờ {elapsed:.1f} giây",
                "đã về điểm cất cánh và hạ cánh",
                "mặt đất",
            )

        return format_success_report(
            "quay về điểm cất cánh",
            "về home và hạ cánh",
            "đã gửi lệnh RTL",
            "đang tiếp tục thực hiện",
            "đang chờ cập nhật",
        )
    except Exception as e:
        return format_error_report("quay về điểm cất cánh", "thực thi lệnh", e)


if __name__ == "__main__":
    asyncio.run(return_to_launch())
