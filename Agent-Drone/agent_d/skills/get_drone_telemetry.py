import asyncio
import math
from typing import Annotated
from agent_d.skills.drone_session import get_shared_drone


async def get_drone_telemetry(
    dummy: Annotated[int, "Ignore this. Always pass 1."] = 1
) -> Annotated[str, "Trả về full telemetry hiện tại của drone"]:
    try:
        drone = await get_shared_drone()
        async for ned in drone.telemetry.position_velocity_ned():
            ned_data = ned
            break
        async for att in drone.telemetry.attitude_euler():
            attitude = att
            break
        async for gps in drone.telemetry.gps_info():
            gps_info = gps
            break
        async for health in drone.telemetry.health():
            health_info = health
            break
        async for in_air in drone.telemetry.in_air():
            is_in_air = in_air
            break
        async for flight_mode in drone.telemetry.flight_mode():
            mode = flight_mode
            break
        speed = math.sqrt(
            ned_data.velocity.north_m_s ** 2 +
            ned_data.velocity.east_m_s ** 2 +
            ned_data.velocity.down_m_s ** 2
        )
        gps_ready = health_info.is_global_position_ok and health_info.is_home_position_ok
        telemetry_str = (
            "Kỹ năng: telemetry\n"
            "Trạng thái: sẵn sàng\n"
            f"Chế độ: {mode}\n"
            f"Bay: {'Có' if is_in_air else 'Không'}\n"
            f"Vị trí: N={ned_data.position.north_m:.2f} | "
            f"E={ned_data.position.east_m:.2f} | U={-ned_data.position.down_m:.2f}m\n"
            f"Tốc độ: {speed:.2f} m/s | Yaw={attitude.yaw_deg:.1f}°\n"
            f"{gps_info.num_satellites} vệ tinh | "
            f"{'sẵn sàng' if gps_ready else 'chưa sẵn sàng'}"
        )
        return telemetry_str 
    except Exception as e:
        return (
            "Kỹ năng: telemetry\n"
            "Trạng thái: lỗi\n"
            "Bước lỗi: đọc dữ liệu telemetry\n"
            "Nguyên nhân: Exception\n"
            f"Chi tiết: {e}"
        )
if __name__ == "__main__":
    print(asyncio.run(get_drone_telemetry()))
