"""项目三：桌边取放的二维几何仿真，单位为米和秒。

使用颜色指令、理想物体观测和脚本技能。只验证模块衔接，不模拟接触力学或训练 VLA。
"""

from math import ceil, hypot, isfinite

STATION = (0.21, 0.27)  # 桌边站位 0.24 ± 0.03 m
GOAL_X = 0.58
GOAL_RADIUS = 0.025
SCENE = (("red", 0.36), ("blue", 0.45))
COMMANDS = {"把红色物体放入目标区": "red", "把蓝色物体放入目标区": "blue"}


def _in_goal(point: tuple[float, float]) -> bool:
    x, z = point
    return abs(x - GOAL_X) <= GOAL_RADIUS and z == 0.0


def run_task(
    base_path: list[float],
    *,
    fault: str = "none",
    max_retries: int = 1,
    color: str = "red",
    command: str | None = None,
    objects: list[tuple[str, float]] | None = None,
    dt: float = 0.02,
) -> dict:
    """单个 x 值表示固定基座，多帧表示按 dt 采样的实际行走轨迹。

    command 优先于 color，只按 COMMANDS 中的两条模板精确匹配。
    once 和 always 分别使首次或每次抓取偏离物体，misplace 使第一次释放偏离目标。
    日志中的 frame 对应基座样本，站稳后的离散技能按事件顺序执行。
    """
    if fault not in ("none", "once", "always", "misplace"):
        raise ValueError("unknown fault")
    if max_retries < 0 or not isfinite(dt) or dt <= 0:
        raise ValueError("invalid retry budget or sample period")

    if command is None:
        command = next((text for text, value in COMMANDS.items() if value == color), "")
    color = COMMANDS.get(command, "")
    scene = SCENE if objects is None else objects
    if not all(isfinite(x) for _, x in scene):
        raise ValueError("non-finite object position")
    positions = [(x, 0.0) for _, x in scene]
    matches = [i for i, (label, _) in enumerate(scene) if label == color]
    target = matches[0] if len(matches) == 1 else None
    events = [
        {"event": "command", "command": command, "color": color, "goal_x": GOAL_X, "frame": 0}
    ]
    holding = None
    closed = False
    retries = 0

    def finish(reason: str) -> dict:
        return {
            "success": reason == "placed",
            "reason": reason,
            "retries": retries,
            "events": events,
            "target_id": target,
            "objects": [
                {"id": i, "color": label, "position": list(positions[i])}
                for i, (label, _) in enumerate(scene)
            ],
            "holding": holding,
            "closed": closed,
        }

    if not color:
        return finish("unknown_command")
    if target is None:
        if matches:
            events.append({"event": "request_clarification", "candidate_ids": matches})
        return finish("ambiguous_target" if matches else "target_missing")
    if not base_path or not all(isfinite(x) for x in base_path):
        return finish("invalid_path")

    # 站位与停稳分别验收，不能只看最后一帧是否恰好经过桌边。
    frame = len(base_path) - 1
    base = base_path[-1]
    events.append({"event": "base", "start_x": base_path[0], "x": base, "frame": frame})
    if not STATION[0] <= base <= STATION[1]:
        return finish("not_at_table")
    if frame:
        window = ceil(0.1 / dt)
        tail = base_path[-window - 1 :]
        if frame < window or max(tail) - min(tail) > 0.003:
            return finish("not_settled")

    def move(x: float, z: float) -> None:
        if holding is not None:
            positions[holding] = (x, z)
        events.append({"event": "move", "gripper": [x, z], "holding": holding})

    for retries in range(max_retries + 1):
        # 每次都重新观测。偏放后，原来的拾取坐标已经失效。
        x, _ = positions[target]
        events.append({"event": "observe", "id": target, "x_world": x, "x_base": x - base})
        miss = fault == "always" or (fault == "once" and retries == 0)
        pick = x + (0.03 if miss else 0.0)
        drop = GOAL_X - (0.05 if fault == "misplace" and retries == 0 else 0.0)
        # 肩部高于桌面 0.22 m，最大臂展 0.47 m。提起 0.10 m 后沿直线平移。
        if not all(hypot(px - base, 0.22) <= 0.47 for px in (pick, drop)):
            return finish("unreachable")
        move(pick, 0.10)
        move(pick, 0.0)
        closed = True
        holding = target if abs(pick - x) <= 0.01 else None
        events.append({"event": "grasp", "closed": closed, "holding": holding})
        move(pick, 0.10)
        lifted = positions[target][1] > 0.0
        if lifted:
            move(drop, 0.10)
            move(drop, 0.0)
        closed = False
        holding = None
        events.append({"event": "release", "closed": closed})

        # 读取场景内目标的位置与夹爪状态，不用动作是否已发送来判成功。
        released = holding is None and not closed
        placed = lifted and _in_goal(positions[target]) and released
        events.append(
            {
                "event": "verify",
                "position": list(positions[target]),
                "lifted": lifted,
                "released": released,
                "placed": placed,
            }
        )
        if placed:
            return finish("placed")
        if retries < max_retries:
            events.append({"event": "retry", "attempt": retries + 2})
    events.append({"event": "stop", "request_takeover": True})
    return finish("retry_exhausted")
