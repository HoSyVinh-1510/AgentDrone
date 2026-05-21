import asyncio
import os
import threading
import time
from concurrent.futures import CancelledError, Future
from pathlib import Path
from typing import Optional

import streamlit as st
import streamlit.components.v1 as st_components
from dotenv import load_dotenv

from agent_d.drone_control_agent import DroneControlAgent
from agent_d.skills.drone_session import (
    capture_drone_snapshot,
    clear_command_cancel,
    close_shared_drone,
    request_command_cancel,
    restore_drone_snapshot,
)
from agent_d.skills.get_drone_telemetry import get_drone_telemetry

load_dotenv()

# ── Register voice input custom component ─────────────────
_voice_component = st_components.declare_component(
    "voice_input",
    path=str(Path(__file__).parent / "agent_d" / "components" / "voice_input"),
)


def _check_drone_connection() -> bool:
    """Try a quick telemetry ping to see if drone is reachable."""
    try:
        result = _run_async(get_drone_telemetry())
        return "Trạng thái: sẵn sàng" in result
    except Exception:
        return False


def _build_export_log() -> str:
    """Serialize chat history to plain text for download."""
    lines = []
    for msg in st.session_state.get("messages", []):
        role = "[Người dùng]" if msg["role"] == "user" else "[Drone Agent]"
        lines.append(f"{role}\n{msg['content']}\n{'-'*40}")
    return "\n".join(lines)


def _start_background_loop() -> tuple[asyncio.AbstractEventLoop, threading.Thread]:
    loop = asyncio.new_event_loop()
    ready = threading.Event()

    def _run() -> None:
        asyncio.set_event_loop(loop)
        ready.set()
        loop.run_forever()

    thread = threading.Thread(
        target=_run,
        name="streamlit-drone-loop",
        daemon=True,
    )
    thread.start()
    ready.wait()
    return loop, thread


def _get_background_loop() -> asyncio.AbstractEventLoop:
    loop = st.session_state.get("async_loop")
    thread = st.session_state.get("async_thread")

    if loop is None or thread is None or not thread.is_alive() or loop.is_closed():
        loop, thread = _start_background_loop()
        st.session_state.async_loop = loop
        st.session_state.async_thread = thread
        asyncio.run_coroutine_threadsafe(close_shared_drone(), loop).result()

    return loop


def _run_async(coro):
    loop = _get_background_loop()
    future = asyncio.run_coroutine_threadsafe(coro, loop)
    return future.result()


def _get_agent() -> DroneControlAgent:
    if "drone_agent" not in st.session_state:
        st.session_state.drone_agent = DroneControlAgent(config_list=[], user_proxy_agent=None)
    return st.session_state.drone_agent


def _init_messages() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Xin chào Tiểu ban, nhóm em là Drone AI Agent \.\n\n"
                ),
            }
        ]
    if "is_processing" not in st.session_state:
        st.session_state.is_processing = False
    if "current_prompt" not in st.session_state:
        st.session_state.current_prompt = None
    if "command_future" not in st.session_state:
        st.session_state.command_future = None
    if "command_snapshot" not in st.session_state:
        st.session_state.command_snapshot = None
    if "cancel_result" not in st.session_state:
        st.session_state.cancel_result = None
    if "command_started_at" not in st.session_state:
        st.session_state.command_started_at = None
    if "mission_queue" not in st.session_state:
        st.session_state.mission_queue = []
    if "mission_running" not in st.session_state:
        st.session_state.mission_running = False
    if "mission_total" not in st.session_state:
        st.session_state.mission_total = 0
    if "mission_stop_on_error" not in st.session_state:
        st.session_state.mission_stop_on_error = True


def _append_message(role: str, content: str) -> None:
    if not content:
        return
    st.session_state.messages.append({"role": role, "content": content})


_THINKING_PLACEHOLDER = "__thinking__"


def _set_thinking_placeholder() -> None:
    """Append a temporary 'thinking' message that gets replaced when done."""
    st.session_state.messages.append({"role": "assistant", "content": _THINKING_PLACEHOLDER})


def _remove_thinking_placeholder() -> None:
    """Remove the placeholder before appending real result."""
    st.session_state.messages = [
        m for m in st.session_state.messages
        if m.get("content") != _THINKING_PLACEHOLDER
    ]


def _reset_command_state() -> None:
    st.session_state.is_processing = False
    st.session_state.current_prompt = None
    st.session_state.command_future = None
    st.session_state.command_snapshot = None
    st.session_state.cancel_result = None
    st.session_state.command_started_at = None
    clear_command_cancel()


def _reset_mission_state() -> None:
    st.session_state.mission_queue = []
    st.session_state.mission_running = False
    st.session_state.mission_total = 0


def _start_next_in_queue() -> None:
    queue: list = st.session_state.mission_queue
    if not queue:
        _reset_mission_state()
        return
    next_cmd = queue.pop(0)
    _start_command(next_cmd)


def _start_command(prompt: str) -> None:
    if not prompt or st.session_state.is_processing:
        return
    _append_message("user", prompt)
    _set_thinking_placeholder()   # ← instant feedback

    if not os.getenv("OPENAI_API_KEY"):
        _remove_thinking_placeholder()
        reply = "Chưa tìm thấy OPENAI_API_KEY. Hãy kiểm tra file .env trước khi dùng giao diện web."
        _append_message("assistant", reply)
        st.rerun()
        return

    clear_command_cancel()
    st.session_state.current_prompt = prompt
    st.session_state.command_snapshot = _run_async(capture_drone_snapshot())
    st.session_state.command_started_at = time.time()

    loop = _get_background_loop()
    agent = _get_agent()
    future = asyncio.run_coroutine_threadsafe(agent.process_command(prompt), loop)
    st.session_state.command_future = future
    st.session_state.is_processing = True
    st.rerun()


def _build_completion_notice(reply: str) -> str:
    if not reply:
        return "Đã kết thúc lần xử lý này.\nBạn có thể nhập lệnh tiếp theo."
    if "Kỹ năng: huỷ lệnh" in reply and "Trạng thái: hoàn tất" in reply:
        return "Lệnh hiện tại đã được huỷ.\nDrone đã được đưa về trạng thái an toàn hoặc trạng thái trước đó."
    if "Trạng thái: lỗi" in reply or reply.startswith("Không thể thực thi lệnh."):
        return "Đã kết thúc lần xử lý này.\nBạn có thể kiểm tra lại và nhập lệnh tiếp theo."
    return "Drone đã hoàn thành lệnh trước.\nBạn có thể nhập lệnh tiếp theo."


def _build_status_snapshot(raw_snapshot: str) -> str:
    return f"Trạng thái drone sau lệnh:\n{raw_snapshot}"


def _read_status_snapshot() -> Optional[str]:
    try:
        return _run_async(get_drone_telemetry())
    except Exception as e:
        return (
            "Kỹ năng: telemetry\n"
            "Trạng thái: lỗi\n"
            "Bước lỗi: đọc trạng thái sau lệnh\n"
            f"Chi tiết: {e}"
        )


def _finalize_command(reply: str) -> None:
    _remove_thinking_placeholder()   # ← remove "thinking" before real result
    _append_message("assistant", reply)

    # Run snapshot in background thread — don’t block UI
    def _bg_snapshot():
        try:
            snap = _run_async(get_drone_telemetry())
            if snap:
                _append_message("assistant", _build_status_snapshot(snap))
        except Exception:
            pass

    threading.Thread(target=_bg_snapshot, daemon=True).start()

    _append_message("assistant", _build_completion_notice(reply))
    _reset_command_state()

    # Auto-advance mission queue if running
    if st.session_state.mission_running:
        has_error = "Trạng thái: lỗi" in reply or reply.startswith("Không thể thực thi lệnh.")
        if has_error and st.session_state.mission_stop_on_error:
            remaining = len(st.session_state.mission_queue)
            _append_message(
                "assistant",
                f"⚠️ **Mission dừng do lỗi.** Còn {remaining} lệnh chưa chạy.\n"
                "Bạn có thể tắt tùy chọn 'Dừng nếu gặp lỗi' và chạy lại.",
            )
            _reset_mission_state()
        elif st.session_state.mission_queue:
            remaining = len(st.session_state.mission_queue)
            done = st.session_state.mission_total - remaining
            _append_message(
                "assistant",
                f"⏩ **Mission [{done}/{st.session_state.mission_total}]:** Đang thực hiện lệnh tiếp theo...",
            )
            _start_next_in_queue()
            return
        else:
            _append_message(
                "assistant",
                f"✅ **Mission hoàn thành!** Đã thực hiện xong {st.session_state.mission_total} lệnh.",
            )
            _reset_mission_state()


def _finalize_from_current_future() -> None:
    reply = st.session_state.cancel_result
    future: Optional[Future] = st.session_state.command_future

    if reply is None and future is not None:
        try:
            reply = future.result()
        except CancelledError:
            reply = (
                "Kỹ năng: huỷ lệnh\n"
                "Trạng thái: hoàn tất\n"
                "Mục tiêu: dừng lệnh hiện tại\n"
                "Kết quả: lệnh nền đã được huỷ\n"
                "Hiện tại: đang chờ phục hồi trạng thái drone"
            )
        except Exception as e:
            reply = f"Không thể thực thi lệnh.\nChi tiết: {e}"

    _finalize_command(reply or "Đã kết thúc lần xử lý này.")
    st.rerun()


def _cancel_current_command() -> None:
    if not st.session_state.is_processing:
        return

    future: Optional[Future] = st.session_state.command_future
    request_command_cancel()
    if future is not None:
        future.cancel()

    try:
        st.session_state.cancel_result = _run_async(
            restore_drone_snapshot(st.session_state.command_snapshot)
        )
    except Exception as e:
        st.session_state.cancel_result = (
            "Kỹ năng: huỷ lệnh\n"
            "Trạng thái: lỗi\n"
            "Bước lỗi: phục hồi trạng thái drone\n"
            f"Chi tiết: {e}"
        )


@st.fragment(run_every="0.5s")
def _command_monitor() -> None:
    if not st.session_state.is_processing:
        return

    future: Optional[Future] = st.session_state.command_future
    elapsed = 0.0
    if st.session_state.command_started_at:
        elapsed = time.time() - st.session_state.command_started_at

    if st.session_state.mission_running and st.session_state.mission_total > 0:
        done = st.session_state.mission_total - len(st.session_state.mission_queue) - 1
        total = st.session_state.mission_total
        pct = (done + 1) / total
        st.progress(pct, text=f"📍 Mission Bước {done + 1}/{total} — `{st.session_state.current_prompt}` ({elapsed:.1f}s)")
    else:
        st.caption(
            f"Drone đang xử lý lệnh: `{st.session_state.current_prompt}`. "
            f"Thời gian chạy: {elapsed:.1f}s."
        )

    if st.session_state.cancel_result is not None:
        _finalize_from_current_future()
        return

    if future is not None and future.done():
        _finalize_from_current_future()
        return


st.set_page_config(
    page_title="Drone AI Agent",
    page_icon="🚁",
    layout="wide",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: "Manrope", "Segoe UI", sans-serif;
    }

    .stApp {
        background:
            radial-gradient(circle at top left, rgba(118, 227, 211, 0.16), transparent 28%),
            radial-gradient(circle at top right, rgba(255, 194, 102, 0.14), transparent 24%),
            linear-gradient(180deg, #f7fbff 0%, #eef4f7 100%);
    }

    .hero-card {
        background: rgba(255, 255, 255, 0.86);
        border: 1px solid rgba(25, 50, 70, 0.10);
        border-radius: 22px;
        padding: 24px 26px 18px 26px;
        box-shadow: 0 18px 45px rgba(23, 49, 63, 0.08);
        margin-bottom: 16px;
    }

    .hero-title {
        font-size: 2.2rem;
        font-weight: 800;
        color: #1d2f45;
        margin-bottom: 6px;
    }

    .hero-subtitle {
        font-size: 1rem;
        color: #5e7084;
    }

    .chip-row {
        display: flex;
        gap: 10px;
        flex-wrap: wrap;
        margin-top: 14px;
    }

    .chip {
        background: #f2f7f8;
        color: #335066;
        border: 1px solid #d8e4e8;
        border-radius: 999px;
        padding: 8px 12px;
        font-size: 0.9rem;
        font-weight: 600;
    }

    .sidebar-note {
        background: rgba(255,255,255,0.84);
        border-radius: 18px;
        padding: 14px 16px;
        border: 1px solid rgba(31, 55, 68, 0.10);
        color: #31465a;
        line-height: 1.55;
    }
    
    /* Chat layout styling for 2-way conversation */
    [data-testid="stChatMessage"]:has(.assistant-bubble) {
        background-color: rgba(255, 255, 255, 0.95);
        border-radius: 16px 16px 16px 4px;
        padding: 16px;
        margin-bottom: 16px;
        border: 1px solid rgba(25, 50, 70, 0.08);
        box-shadow: 0 4px 15px rgba(0,0,0,0.04);
        margin-right: 15%;
    }

    [data-testid="stChatMessage"]:has(.user-bubble) {
        flex-direction: row-reverse;
        background-color: #e3f2fd;
        border-radius: 16px 16px 4px 16px;
        padding: 16px;
        margin-bottom: 16px;
        border: 1px solid #bbdefb;
        box-shadow: 0 2px 5px rgba(0,0,0,0.05);
        margin-left: 15%;
    }
    
    /* Reverse the avatar margin for user */
    [data-testid="stChatMessage"]:has(.user-bubble) [data-testid="stChatAvatar"] {
        margin-left: 1rem;
        margin-right: 0;
    }
    
    [data-testid="stChatMessageContent"] {
        font-size: 1.15rem !important;
        color: #162436 !important;
        line-height: 1.8 !important;
        font-weight: 500;
    }

    .quick-actions-title {
        font-size: 1.15rem;
        font-weight: 800;
        color: #1d2f45;
        margin-top: 15px;
        margin-bottom: 12px;
        display: flex;
        align-items: center;
        gap: 8px;
    }

    .conn-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 6px 14px;
        border-radius: 999px;
        font-size: 0.85rem;
        font-weight: 700;
        margin-bottom: 12px;
        width: 100%;
        justify-content: center;
    }
    .conn-badge.connected {
        background: #d4edda;
        color: #155724;
        border: 1px solid #c3e6cb;
    }
    .conn-badge.disconnected {
        background: #f8d7da;
        color: #721c24;
        border: 1px solid #f5c6cb;
    }
    .conn-badge .dot {
        width: 8px; height: 8px;
        border-radius: 50%;
        display: inline-block;
    }
    .conn-badge.connected .dot { background: #28a745; }
    .conn-badge.disconnected .dot { background: #dc3545; }

    /* Thinking animation */
    .thinking-bubble {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        padding: 4px 2px;
    }
    .thinking-bubble .dot {
        width: 9px;
        height: 9px;
        border-radius: 50%;
        background: #90adc0;
        animation: thinking-bounce 1.2s ease-in-out infinite;
    }
    .thinking-bubble .dot:nth-child(2) { animation-delay: 0.2s; }
    .thinking-bubble .dot:nth-child(3) { animation-delay: 0.4s; }
    @keyframes thinking-bounce {
        0%, 80%, 100% { transform: translateY(0);   opacity: 0.5; }
        40%            { transform: translateY(-7px); opacity: 1;   }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

_init_messages()

with st.sidebar:
    st.markdown("### 🚁 Drone AI Agent")

    # --- Connection Status Badge ---
    if st.button("🔄 Kiểm tra kết nối", use_container_width=True, disabled=st.session_state.is_processing):
        with st.spinner("Đang ping drone..."):
            is_connected = _check_drone_connection()
        st.session_state.drone_connected = is_connected

    connected = st.session_state.get("drone_connected", None)
    if connected is True:
        st.markdown('<div class="conn-badge connected"><span class="dot"></span> Drone: Đã kết nối</div>', unsafe_allow_html=True)
    elif connected is False:
        st.markdown('<div class="conn-badge disconnected"><span class="dot"></span> Drone: Mất kết nối</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="conn-badge disconnected"><span class="dot"></span> Drone: Chưa kiểm tra</div>', unsafe_allow_html=True)

    st.divider()
    st.markdown("##### Điều khiển")
    if st.button("🗑️ Làm mới hội thoại", use_container_width=True, disabled=st.session_state.is_processing):
        st.session_state.messages = [st.session_state.messages[0]]
        st.rerun()

    if st.button("⛔ Huỷ lệnh hiện tại", use_container_width=True, disabled=not st.session_state.is_processing):
        with st.spinner("Đang huỷ lệnh và phục hồi trạng thái drone..."):
            _cancel_current_command()
        st.rerun()

    if st.button("🔌 Đóng kết nối drone", use_container_width=True, disabled=st.session_state.is_processing):
        agent = _get_agent()
        _run_async(agent.shutdown())
        st.session_state.drone_connected = False
        st.success("Đã đóng kết nối drone.")

    st.divider()
    # --- Export Log ---
    st.markdown("##### 📥 Xuất lịch sử")
    log_text = _build_export_log()
    st.download_button(
        label="⬇️ Tải xuống log (.txt)",
        data=log_text,
        file_name="drone_chat_log.txt",
        mime="text/plain",
        use_container_width=True,
    )

    st.divider()
    st.markdown(
        """
        <div class="sidebar-note">
        <strong>Lưu ý:</strong><br>
        Hãy bật PX4 SITL và Gazebo trước khi gửi lệnh.<br><br>
        </div>
        """,
        unsafe_allow_html=True,
    )

@st.dialog("🎛️ Bảng Điều Khiển Drone", width="large")
def _show_control_panel() -> None:
    tab1, tab2, tab3 = st.tabs(["⚡ Điều khiển nhanh", "🎯 Follow Me & Hover", "📋 Mission Planner"])

    # ── TAB 1: Quick controls ──────────────────────────
    with tab1:
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("##### 🛫 Cất Cánh / Hạ Cánh")
            takeoff_alt = st.number_input("Độ cao cất cánh (m)", value=5.0, step=1.0, key="tk_alt")
            if st.button("🛫 Thực hiện cất cánh", use_container_width=True, disabled=st.session_state.is_processing):
                _start_command(f"Cất cánh lên độ cao {takeoff_alt} mét")
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("🛬 Hạ cánh ngay lập tức", use_container_width=True, disabled=st.session_state.is_processing):
                _start_command("Hạ cánh ngay lập tức")
            if st.button("🏠 Quay về Home", use_container_width=True, disabled=st.session_state.is_processing):
                _start_command("Quay về điểm xuất phát và hạ cánh")

        with col2:
            st.markdown("##### 🚀 Bay Tới Tọa Độ")
            col_x, col_y = st.columns(2)
            with col_x: fly_x = st.number_input("X (m)", value=5.0, step=1.0, key="f_x")
            with col_y: fly_y = st.number_input("Y (m)", value=5.0, step=1.0, key="f_y")
            fly_z = st.number_input("Độ cao Z (m)", value=5.0, step=1.0, key="f_z")
            avoid_obs = st.checkbox("Tự động tránh vật cản", value=True, key="avoid_obs_ck")
            if st.button("🚀 Thực hiện bay tới tọa độ", use_container_width=True, disabled=st.session_state.is_processing):
                obs_str = "và tự động tránh vật cản" if avoid_obs else "bằng đường bay thẳng"
                _start_command(f"Bay tới tọa độ X={fly_x}, Y={fly_y}, Z={fly_z} {obs_str}")

        with col3:
            st.markdown("##### 🔄 Kỹ Năng Khác")
            circ_r = st.number_input("Bán kính bay vòng (m)", value=5.0, step=1.0, key="c_r")
            if st.button("🔄 Bay vòng tròn", use_container_width=True, disabled=st.session_state.is_processing):
                _start_command(f"Bay vòng tròn quanh vị trí hiện tại với bán kính {circ_r} mét")
            st.markdown("<br>", unsafe_allow_html=True)
            yaw_angle = st.number_input("Góc quay Yaw (độ)", value=90.0, step=15.0, key="yaw_ang")
            if st.button("↩️ Quay Drone (Yaw)", use_container_width=True, disabled=st.session_state.is_processing):
                _start_command(f"Quay drone đến góc {yaw_angle} độ")
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("🔍 Quét vật thể xung quanh", use_container_width=True, disabled=st.session_state.is_processing):
                _start_command("Tìm và báo cáo các vật thể xung quanh drone trong bán kính 15 mét")
            if st.button("📡 Xem telemetry ngay", use_container_width=True, disabled=st.session_state.is_processing):
                _start_command("Lấy thông tin telemetry đầy đủ của drone hiện tại")

    # ── TAB 2: Follow Me & Hover ───────────────────────
    with tab2:
        col_fm, col_hov = st.columns(2)

        with col_fm:
            st.markdown("##### 🎯 Bám theo mục tiêu (Follow Me)")
            fm_model = st.text_input("Tên model Gazebo (target)", value="target_0", key="fm_model",
                                      help="Tên model trong Gazebo cần bám theo. Ví dụ: target_0")
            fm_alt  = st.number_input("Độ cao khi bám (m)", value=5.0, step=1.0, key="fm_alt")
            fm_dist = st.number_input("Khoảng cách bám (m)", value=3.0, step=0.5, key="fm_dist")
            fm_dur  = st.number_input("Thời lượng bám (giây)", value=30.0, step=5.0, key="fm_dur")
            fm_face = st.checkbox("Hướng camera về mục tiêu", value=True, key="fm_face")
            if st.button("▶️ Bắt đầu Follow Me", use_container_width=True, disabled=st.session_state.is_processing, type="primary"):
                face_str = "và hướng mặt về phía mục tiêu" if fm_face else ""
                _start_command(
                    f"Bám theo model '{fm_model}' trong Gazebo ở độ cao {fm_alt} mét, "
                    f"giữ khoảng cách {fm_dist} mét, trong {fm_dur:.0f} giây {face_str}"
                )

        with col_hov:
            st.markdown("##### 🛸 Giữ nguyên vị trí (Hover)")
            hov_alt = st.number_input("Độ cao hover (m)", value=5.0, step=1.0, key="hov_alt",
                                       help="Để 0 để giữ nguyên độ cao hiện tại")
            hov_dur = st.number_input("Thời lượng hover (giây)", value=30.0, step=5.0, key="hov_dur")
            if st.button("⏸️ Hover tại vị trí hiện tại", use_container_width=True, disabled=st.session_state.is_processing, type="primary"):
                alt_str = f"ở độ cao {hov_alt} mét" if hov_alt > 0 else "ở độ cao hiện tại"
                _start_command(f"Giữ nguyên vị trí hiện tại (hover) {alt_str} trong {hov_dur:.0f} giây")

    # ── TAB 3: Mission Planner ─────────────────────────
    with tab3:
        st.markdown("Thêm các lệnh vào hàng đợi, sau đó nhấn **▶️ Chạy toàn bộ Mission**.")

        mp_col1, mp_col2 = st.columns([4, 1])
        with mp_col1:
            new_step = st.text_input("Lệnh mới", placeholder="Ví dụ: Cất cánh lên 5 mét",
                                      key="mp_new_step", label_visibility="collapsed")
        with mp_col2:
            if st.button("➕ Thêm", use_container_width=True, disabled=not new_step.strip()):
                st.session_state.mission_queue.append(new_step.strip())
                st.rerun()

        st.markdown("**📦 Mission mẫu nhanh:**")
        p1, p2, p3 = st.columns(3)
        with p1:
            if st.button("🚀 Cất cánh & hạ cánh", use_container_width=True, disabled=st.session_state.is_processing):
                st.session_state.mission_queue += [
                    "Cất cánh lên độ cao 5 mét",
                    "Giữ nguyên vị trí hiện tại (hover) trong 5 giây",
                    "Hạ cánh ngay lập tức",
                ]
                st.rerun()
        with p2:
            if st.button("📐 Khảo sát chu vi", use_container_width=True, disabled=st.session_state.is_processing):
                st.session_state.mission_queue += [
                    "Cất cánh lên độ cao 8 mét",
                    "Bay tới tọa độ X=10, Y=0, Z=8",
                    "Bay tới tọa độ X=10, Y=10, Z=8",
                    "Bay tới tọa độ X=0, Y=10, Z=8",
                    "Bay tới tọa độ X=0, Y=0, Z=8",
                    "Quay về điểm xuất phát và hạ cánh",
                ]
                st.rerun()
        with p3:
            if st.button("🔍 Quét & báo cáo", use_container_width=True, disabled=st.session_state.is_processing):
                st.session_state.mission_queue += [
                    "Cất cánh lên độ cao 6 mét",
                    "Tìm và báo cáo các vật thể xung quanh drone trong bán kính 15 mét",
                    "Bay vòng tròn quanh vị trí hiện tại với bán kính 5 mét",
                    "Quay về điểm xuất phát và hạ cánh",
                ]
                st.rerun()

        st.markdown("---")
        mission_queue: list = st.session_state.get("mission_queue", [])
        if mission_queue:
            st.markdown(f"**📋 Hàng đợi ({len(mission_queue)} lệnh):**")
            for i, step in enumerate(mission_queue):
                qc1, qc2, qc3 = st.columns([1, 9, 1])
                with qc1: st.markdown(f"**`{i+1}`**")
                with qc2: st.markdown(step)
                with qc3:
                    if st.button("❌", key=f"del_step_{i}", disabled=st.session_state.is_processing):
                        st.session_state.mission_queue.pop(i)
                        st.rerun()

            st.markdown("<br>", unsafe_allow_html=True)
            cc1, cc2, cc3 = st.columns(3)
            with cc1:
                st.session_state.mission_stop_on_error = st.checkbox(
                    "🛑 Dừng nếu gặp lỗi",
                    value=st.session_state.get("mission_stop_on_error", True),
                )
            with cc2:
                if st.button("▶️ Chạy toàn bộ Mission", use_container_width=True, type="primary",
                             disabled=st.session_state.is_processing or not mission_queue):
                    st.session_state.mission_running = True
                    st.session_state.mission_total = len(mission_queue)
                    _start_next_in_queue()
            with cc3:
                if st.button("🗑️ Xóa hàng đợi", use_container_width=True, disabled=st.session_state.is_processing):
                    _reset_mission_state()
                    st.rerun()
        else:
            st.info("📂 Hàng đợi trống. Hãy thêm lệnh hoặc chọn mission mẫu ở trên!")


# ══════════════════════════════════════════════════════
# MAIN PAGE LAYOUT
# ══════════════════════════════════════════════════════

# ── Hero header: button left, title right ──────────────
hero_left, hero_right = st.columns([1, 3])

with hero_left:
    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
    if st.button("🎛️ Bảng Điều Khiển", use_container_width=True, type="primary", key="ctrl_panel_btn"):
        _show_control_panel()
    mission_queue_len = len(st.session_state.get("mission_queue", []))
    if st.session_state.mission_running:
        done = st.session_state.mission_total - mission_queue_len
        pct = done / max(st.session_state.mission_total, 1)
        st.progress(pct, text=f"Bước {done}/{st.session_state.mission_total}")
    elif mission_queue_len > 0:
        st.caption(f"📋 **{mission_queue_len} lệnh** đang chờ trong hàng đợi.")

with hero_right:
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-title">🚁 Drone AI Agent</div>
            <div class="hero-subtitle">Điều khiển drone bằng ngôn ngữ tự nhiên qua giao diện chatbot.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<br>", unsafe_allow_html=True)

# ── Chat history ───────────────────────────────────
for message in st.session_state.messages:
    if message.get("content") == _THINKING_PLACEHOLDER:
        with st.chat_message("assistant"):
            st.markdown(
                '<span class="assistant-bubble"></span>\n\n'
                '<div class="thinking-bubble">'
                '<span class="dot"></span><span class="dot"></span><span class="dot"></span>'
                '</div>',
                unsafe_allow_html=True,
            )
        continue
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(f'<span class="user-bubble"></span>\n\n{message["content"]}', unsafe_allow_html=True)
        else:
            st.markdown(f'<span class="assistant-bubble"></span>\n\n{message["content"]}', unsafe_allow_html=True)

if st.session_state.is_processing:
    st.caption("Drone đang thực hiện lệnh trước. Bạn có thể chờ hoàn tất hoặc bấm `Huỷ lệnh hiện tại`.")

_command_monitor()

# ── Input row: mic button  |  chat input ───────────────
# Voice dialog (opened by mic button)
@st.dialog("🎙️ Điều khiển Giọng nói", width="small")
def _show_voice_dialog() -> None:
    st.markdown(
        "<small>Nhấn mic, nói lệnh, rồi nhấn <b>Gửi lệnh cho Drone</b>.<br>"
        "Yêu cầu Chrome/Edge và quyền microphone.</small>",
        unsafe_allow_html=True,
    )
    voice_result = _voice_component(key="voice_input_dialog", default=None)
    if voice_result and isinstance(voice_result, str) and voice_result.strip():
        # Dedup: only process if different from last submitted voice command
        last_cmd = st.session_state.get("_last_voice_cmd", "")
        if voice_result.strip() != last_cmd:
            st.session_state["_last_voice_cmd"] = voice_result.strip()
            if not st.session_state.is_processing:
                _start_command(voice_result.strip())
            else:
                st.warning("⚠️ Drone đang xử lý lệnh khác. Hãy chờ hoàn tất.")

input_col, mic_col = st.columns([9, 1])
with mic_col:
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    if st.button("🎙️", use_container_width=True, help="Điều khiển bằng giọng nói", key="mic_open_btn"):
        _show_voice_dialog()

with input_col:
    user_prompt = st.chat_input(
        "Nhập lệnh... ví dụ: cất cánh lên 5 mét",
        disabled=st.session_state.is_processing,
    )

if user_prompt:
    _start_command(user_prompt)

