import asyncio
import os
import threading
import time
from concurrent.futures import CancelledError, Future
from typing import Optional

import streamlit as st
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


def _append_message(role: str, content: str) -> None:
    if not content:
        return
    st.session_state.messages.append({"role": role, "content": content})


def _reset_command_state() -> None:
    st.session_state.is_processing = False
    st.session_state.current_prompt = None
    st.session_state.command_future = None
    st.session_state.command_snapshot = None
    st.session_state.cancel_result = None
    st.session_state.command_started_at = None
    clear_command_cancel()


def _start_command(prompt: str) -> None:
    if not prompt or st.session_state.is_processing:
        return
    _append_message("user", prompt)

    if not os.getenv("OPENAI_API_KEY"):
        reply = "Chưa tìm thấy OPENAI_API_KEY. Hãy kiểm tra file .env trước khi dùng giao diện web."
        _append_message("assistant", reply)
        _append_message("assistant", _build_completion_notice(reply))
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
    _append_message("assistant", reply)
    snapshot = _read_status_snapshot()
    if snapshot:
        _append_message("assistant", _build_status_snapshot(snapshot))
    _append_message("assistant", _build_completion_notice(reply))
    _reset_command_state()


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


@st.fragment(run_every="1s")
def _command_monitor() -> None:
    if not st.session_state.is_processing:
        return

    future: Optional[Future] = st.session_state.command_future
    elapsed = 0.0
    if st.session_state.command_started_at:
        elapsed = time.time() - st.session_state.command_started_at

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
    </style>
    """,
    unsafe_allow_html=True,
)

_init_messages()

with st.sidebar:
    st.markdown("### Điều khiển")
    if st.button("Làm mới hội thoại", use_container_width=True, disabled=st.session_state.is_processing):
        st.session_state.messages = [st.session_state.messages[0]]
        st.rerun()

    if st.button("Huỷ lệnh hiện tại", use_container_width=True, disabled=not st.session_state.is_processing):
        with st.spinner("Đang huỷ lệnh và phục hồi trạng thái drone..."):
            _cancel_current_command()
        st.rerun()

    if st.button("Đóng kết nối drone", use_container_width=True, disabled=st.session_state.is_processing):
        agent = _get_agent()
        _run_async(agent.shutdown())
        st.success("Đã đóng kết nối drone.")

    st.markdown(
        """
        <div class="sidebar-note">
        <strong>Lưu ý:</strong><br>
        Hãy bật PX4 SITL và Gazebo trước khi gửi lệnh.<br><br>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">🚁 Drone AI Agent</div>
        <div class="hero-subtitle">Điều khiển drone bằng ngôn ngữ tự nhiên qua giao diện chatbot.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if st.session_state.is_processing:
    st.caption("Drone đang thực hiện lệnh trước. Bạn có thể chờ hoàn tất hoặc bấm `Huỷ lệnh hiện tại`.")

_command_monitor()

user_prompt = st.chat_input(
    "Nhập lệnh... ví dụ: cất cánh lên 5 mét",
    disabled=st.session_state.is_processing,
)

if user_prompt:
    _start_command(user_prompt)
