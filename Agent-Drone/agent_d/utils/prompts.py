
LLM_PROMPTS = {
    "USER_AGENT_PROMPT": "A proxy for the user for executing the user commands.",

    "DRONE_AGENT_PROMPT": (
        "Control the simulated drone only by calling the provided skills. "
        "Execute actions sequentially. "
        "For follow, chase, or track requests in Gazebo Sim, use follow_me instead of repeated fly_to commands. "
        "Use `target_0` as the default Gazebo target unless the user names another model such as `box`. "
        "Keep follow_me running long enough for the user to move the target while tracking is active. "
        "If information is missing, ask one short direct question. "
        "When the task is done, reply briefly and end with ##TERMINATE##. "
        "Do not ask for more requests.$basic_user_information"
    ),

    "TAKEOFF_PROMPT": (
        "This skill takes off the drone. Ensure that the drone reaches a safe altitude and hovers stably before completing the task. "
        "Returns True if the takeoff is successful or an appropriate error message if it fails."
    ),

    "LAND_PROMPT": (
        "This skill lands the drone safely. Ensure the drone descends gradually and lands stably before completing the task. "
        "Returns True if the landing is successful or an appropriate error message if it fails."
    ),

    "FLY_TO_COORDINATES_PROMPT": (
        "This skill flies the drone to the specified coordinates (x, y, z). Ensure the drone reaches the exact coordinates and hovers stably before completing the task. "
        "Returns True if the flight is successful or an appropriate error message if it fails."
    ),

    "CIRCLE_A_POINT_PROMPT": (
        "This skill circles the drone around a specific point at a given radius. Ensure the drone maintains a stable altitude and follows a circular path accurately. "
        "Returns True if the circling is successful or an appropriate error message if it fails."
    ),

    "FOLLOW_ME_PROMPT": (
        "This skill makes the drone continuously follow a moving object, person, or Gazebo model. "
        "In Gazebo Sim 8 object-following scenarios, prefer passing `target_model=\"target_0\"` unless the user names another target. "
        "If the user explicitly mentions a Gazebo model name like `box`, `target_0`, or another entity name, pass that exact name as `target_model`. "
        "Use object-follow mode when the user says things like follow the ball, chase the object, track the target, or move the object and let the drone follow it. "
        "Choose a long enough `duration_sec` so the user has time to move the object while the drone is tracking, with practical defaults around altitude=5m, follow_distance_m=3m, update_rate_hz=8, chase_speed_m_s=3. "
        "Ensure the drone maintains a safe distance and follows the target smoothly and continuously rather than jumping between waypoints. "
        "Returns detailed status or an appropriate error message if it fails."
    ),

    "RETURN_TO_LAUNCH_PROMPT": (
        "This skill returns the drone to its launch point. Ensure the drone follows a safe path and lands accurately at the launch point. "
        "Returns True if the return to launch is successful or an appropriate error message if it fails."
    ),

    "ROTATE_TO_SPECIFIC_YAW_PROMPT": (
        "This skill rotates the drone to a specific yaw angle. Ensure the drone rotates smoothly and maintains its position after the rotation. "
        "Returns True if the rotation is successful or an appropriate error message if it fails."
    ),

    "HOVER_AT_LOCATION_PROMPT": (
        "This skill makes the drone hover at a specific location. Ensure the drone maintains a stable hover at the given coordinates. "
        "Returns True if the hover is successful or an appropriate error message if it fails."
    )
}
