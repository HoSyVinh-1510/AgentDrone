import asyncio
import contextlib
from string import Template
import autogen
from dotenv import load_dotenv
import logging
import os
import sys
from agent_d.skills import (
    takeoff, land, fly_to_coordinates, circle_a_point,
    follow_me, return_to_launch, rotate_to_specific_yaw, hover_at_location,
    avoid_obstacles
)
from agent_d.utils.prompts import LLM_PROMPTS
from agent_d.skills import get_objects, get_drone_telemetry
from agent_d.skills.drone_session import close_shared_drone, get_shared_drone, stop_offboard_and_hold


load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL")
OPENAI_DRONE_MODEL = os.getenv("OPENAI_DRONE_MODEL") or os.getenv("OPENAI_MODEL") or "gpt-4o-mini"


def _sanitize_user_input(text: str) -> str:
    if not text:
        return ""
    if any(0xD800 <= ord(ch) <= 0xDFFF for ch in text):
        raw = text.encode("utf-8", errors="surrogateescape")
        return raw.decode("utf-8", errors="replace")
    return text


try:
    # Prevent surrogate chars from keyboard/IME input from crashing the chat loop.
    sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

logging.getLogger("autogen").setLevel(logging.ERROR)
logging.getLogger("autogen.oai.client").setLevel(logging.ERROR)


def _extract_structured_reports(chat_history) -> list[str]:
    reports: list[str] = []
    seen = set()

    for message in chat_history or []:
        content = message.get("content")
        if not isinstance(content, str):
            continue

        normalized = content.strip().replace("##TERMINATE##", "").strip()
        if not normalized:
            continue
        if "Kỹ năng:" not in normalized or "Trạng thái:" not in normalized:
            continue
        if normalized in seen:
            continue

        seen.add(normalized)
        reports.append(normalized)

    return reports


def _extract_last_text_message(chat_history) -> str:
    for message in reversed(chat_history or []):
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            return content.strip().replace("##TERMINATE##", "").strip()
    return ""


def _suppress_background_task_error(task: asyncio.Task) -> None:
    with contextlib.suppress(asyncio.CancelledError, Exception):
        task.exception()

class DroneControlAgent:
    def __init__(self, config_list, user_proxy_agent): # type: ignore
        self.user_proxy_agent = user_proxy_agent
        user_ltm = self.__get_ltm()
        system_message = LLM_PROMPTS["DRONE_AGENT_PROMPT"]

        if user_ltm:
            user_ltm = "\n" + user_ltm
            system_message = Template(system_message).substitute(basic_user_information=user_ltm)
        
        model_config = {"model": OPENAI_DRONE_MODEL, "api_key": OPENAI_API_KEY}
        if OPENAI_BASE_URL:
            model_config["base_url"] = OPENAI_BASE_URL

        self.agent = autogen.AssistantAgent(
            name="drone_control_agent",
            system_message=system_message,
            
            llm_config={
                "config_list": [model_config],
                "cache_seed": None,   # disable caching — avoids stale-cache delays
                "temperature": 0.0
            },
        )

        self.user_proxy_agent = autogen.UserProxyAgent(
            name="user_proxy_agent",
            is_termination_msg=lambda x: x.get("content", "") and x.get("content", "").rstrip().endswith("##TERMINATE##"),
            human_input_mode="NEVER",
            max_consecutive_auto_reply=6,
            code_execution_config={
                "work_dir": "coding",
                "use_docker": False,
            },
        )

        self.__register_skills()


    def __get_ltm(self):
        return None

    def __register_skills(self):
        self.user_proxy_agent.register_for_execution()(takeoff.takeoff)
        self.agent.register_for_llm(description="Take off the drone.")(takeoff.takeoff)

        self.user_proxy_agent.register_for_execution()(land.land)
        self.agent.register_for_llm(description="Land the drone.")(land.land)

        self.user_proxy_agent.register_for_execution()(fly_to_coordinates.fly_to)
        self.agent.register_for_llm(description="Fly the drone to specified coordinates.")(fly_to_coordinates.fly_to)

        self.user_proxy_agent.register_for_execution()(circle_a_point.circle_a_point)
        self.agent.register_for_llm(description="Circle the drone around a specific point.")(circle_a_point.circle_a_point)

        self.user_proxy_agent.register_for_execution()(follow_me.follow_me)
        self.agent.register_for_llm(description="Follow a moving object.")(follow_me.follow_me)

        self.user_proxy_agent.register_for_execution()(return_to_launch.return_to_launch)
        self.agent.register_for_llm(description="Return the drone to the launch point.")(return_to_launch.return_to_launch)

        self.user_proxy_agent.register_for_execution()(rotate_to_specific_yaw.rotate_to_yaw)
        self.agent.register_for_llm(description="Rotate the drone to a specific yaw angle.")(rotate_to_specific_yaw.rotate_to_yaw)

        self.user_proxy_agent.register_for_execution()(hover_at_location.hover_at_location)
        self.agent.register_for_llm(description="Hover the drone at a specific location.")(hover_at_location.hover_at_location)

        self.user_proxy_agent.register_for_execution()(avoid_obstacles.fly_to_with_obstacle_avoidance)
        self.agent.register_for_llm(
            description="Fly to a target coordinate while automatically avoiding nearby obstacles using local replanning."
        )(avoid_obstacles.fly_to_with_obstacle_avoidance)
        
        self.user_proxy_agent.register_for_execution()(get_objects.get_objects)
        self.agent.register_for_llm(
            description="Detect nearby Gazebo objects within a given max_distance radius from the drone and return their coordinates plus relative offsets."
        )(get_objects.get_objects)

        self.user_proxy_agent.register_for_execution()(get_drone_telemetry.get_drone_telemetry)
        self.agent.register_for_llm(description="Get full drone telemetry.")(get_drone_telemetry.get_drone_telemetry)
                

    def print_message_from_user_proxy(self, *args, **kwargs):
        pass

    def print_message_from_agent(self, *args, **kwargs):
        pass

    async def process_command(self, user_input: str) -> str:
        user_input = _sanitize_user_input(user_input).strip()
        if not user_input:
            return "Vui lòng nhập một lệnh hợp lệ."

        warmup_task = asyncio.create_task(get_shared_drone())
        warmup_task.add_done_callback(_suppress_background_task_error)

        result = await self.user_proxy_agent.a_initiate_chat(
            self.agent,
            message=user_input,
            clear_history=True,
            silent=True,
            cache=None,
        )

        structured_reports = _extract_structured_reports(result.chat_history)
        if structured_reports:
            return "\n\n".join(structured_reports)

        summary = (result.summary or "").replace("##TERMINATE##", "").strip()
        if summary:
            return summary

        return _extract_last_text_message(result.chat_history) or "Không nhận được phản hồi từ agent."

    async def shutdown(self) -> None:
        try:
            drone = await get_shared_drone()
            await stop_offboard_and_hold(drone)
        except Exception:
            pass
        await close_shared_drone()

    async def run_conversation(self):
        while True:
            user_input = _sanitize_user_input(input("Đưa ra lệnh điều khiển Drone: "))
            if user_input.lower() == "exit":
                await self.shutdown()
                break
            print(await self.process_command(user_input))
