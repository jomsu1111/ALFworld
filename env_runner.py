import re
from typing import Dict, List, Protocol, Tuple

from alfworld.agents.environment import get_environment

from alfworld_utils import map_split_name


def _patch_textworld_evalsymbol() -> None:
    """Patch TextWorld eval scoping so ALFWorld grammar works on Python 3.13+."""
    try:
        from textworld.envs.pddl.textgen import EvalSymbol, TerminalSymbol
    except Exception:
        return

    if getattr(EvalSymbol, "_alfworld_eval_patch", False):
        return

    def _derive(self, context=None):
        context = context or self.context
        variables = dict(context.get("variables", {}))
        value = eval(self.expression, {"__builtins__": __builtins__}, variables)
        return [TerminalSymbol(value)]

    EvalSymbol.derive = _derive
    EvalSymbol._alfworld_eval_patch = True


_patch_textworld_evalsymbol()


class ActionPolicy(Protocol):
    def select_action(
        self,
        observation: str,
        admissible_commands,
        trajectory,
        task_type: str = "pick_and_place_simple",
        goal_text: str | None = None,
    ) -> Tuple[str, str]:
        ...


def _infer_task_type(infos: Dict, observation: str) -> str:
    gamefile_candidates = []
    if "extra.gamefile" in infos and infos["extra.gamefile"]:
        gamefile_candidates.extend([str(x) for x in infos["extra.gamefile"] if x])
    if "gamefile" in infos and infos["gamefile"]:
        gamefile_candidates.extend([str(x) for x in infos["gamefile"] if x])

    joined = " ".join(gamefile_candidates).lower() + " " + observation.lower()
    task_types = [
        "pick_and_place_simple",
        "look_at_obj_in_light",
        "pick_clean_then_place_in_recep",
        "pick_heat_then_place_in_recep",
        "pick_cool_then_place_in_recep",
        "pick_two_obj_and_place",
    ]
    for task in task_types:
        if task in joined:
            return task

    if re.search(r"\bclean\b", joined):
        return "pick_clean_then_place_in_recep"
    if re.search(r"\bheat|hot\b", joined):
        return "pick_heat_then_place_in_recep"
    if re.search(r"\bcool|cold|chill\b", joined):
        return "pick_cool_then_place_in_recep"
    if re.search(r"\blight|lamp\b", joined):
        return "look_at_obj_in_light"
    if re.search(r"\btwo\b", joined):
        return "pick_two_obj_and_place"
    return "pick_and_place_simple"


def _norm_action(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _same_observation(a: str, b: str) -> bool:
    return re.sub(r"\s+", " ", a.strip().lower()) == re.sub(r"\s+", " ", b.strip().lower())


def _repeat_streak(trajectory: List[Tuple[str, str]], action_norm: str) -> int:
    streak = 0
    for past_action, _ in reversed(trajectory):
        if _norm_action(past_action) == action_norm:
            streak += 1
        else:
            break
    return streak


def build_env(config: Dict, split: str):
    split_name = map_split_name(split)
    env = get_environment(config["env"]["type"])(config, train_eval=split_name)
    return env.init_env(batch_size=1)


def run_episodes(
    *,
    env,
    policy: ActionPolicy,
    episodes: int,
    max_steps: int,
) -> Dict:
    results = []
    successes = 0
    total_score = 0.0
    total_steps = 0
    total_loops_broken = 0

    for ep in range(episodes):
        obs, infos = env.reset()
        observation = obs[0]
        task_type = _infer_task_type(infos, observation)

        goal_match = re.search(
            r"your task is to:?\s*(.+?)(?:[.\n]|$)",
            observation,
            flags=re.IGNORECASE,
        )
        episode_goal_text = goal_match.group(1).strip() if goal_match else "unknown"

        done = False
        step_count = 0
        trajectory: List[Tuple[str, str]] = []
        last_score = 0.0
        won = False
        episode_loops_broken = 0

        print(f"[episode {ep + 1:03d} start] task={episode_goal_text} task_type={task_type}")

        while not done and step_count < max_steps:
            admissible = list(infos["admissible_commands"][0])

            # Detect whether we are currently in a likely local loop:
            # same action repeated and observation unchanged.
            loop_candidate = False
            blocked_norm = ""
            if len(trajectory) >= 2:
                blocked_norm = _norm_action(trajectory[-1][0])
                repeated = _repeat_streak(trajectory, blocked_norm) >= 2
                unchanged_obs = _same_observation(trajectory[-1][1], trajectory[-2][1])
                loop_candidate = repeated and unchanged_obs

            action, thought = policy.select_action(
                observation=observation,
                admissible_commands=admissible,
                trajectory=trajectory,
                task_type=task_type,
                goal_text=episode_goal_text,
            )
            if loop_candidate and _norm_action(action) != blocked_norm:
                episode_loops_broken += 1

            obs, scores, dones, infos = env.step([action])
            next_observation = obs[0]
            done = bool(dones[0])
            last_score = float(scores[0])
            won = bool(infos.get("won", [False])[0]) or won

            trajectory.append((action, next_observation))
            observation = next_observation
            step_count += 1

            print(
                f"[episode {ep + 1:03d} step {step_count:02d}] "
                f"action={action!r} score={last_score:.3f} done={done} won={won}"
            )
            print(f"  thought={thought}")

        success = bool(won or last_score >= 1.0)
        successes += int(success)
        total_score += last_score
        total_steps += step_count
        total_loops_broken += episode_loops_broken

        results.append(
            {
                "episode": ep + 1,
                "success": success,
                "won": bool(won),
                "score": float(last_score),
                "steps": int(step_count),
                "loops_broken": int(episode_loops_broken),
            }
        )

        print(
            f"[episode {ep + 1:03d} done] "
            f"success={success} score={last_score:.3f} steps={step_count} loops_broken={episode_loops_broken}"
        )

    return {
        "results": results,
        "successes": successes,
        "total_score": total_score,
        "total_steps": total_steps,
        "total_loops_broken": total_loops_broken,
    }
