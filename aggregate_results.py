#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple


DEFAULT_AGENT_METHODS: List[Tuple[str, str]] = [
    ("ZeroShot", "zero_shot"),
    ("FewShot", "few_shot"),
    ("ReAct", "few_shot_react"),
    ("Reflexion", "few_shot_react_reflexion"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate ALFWorld experiment results into a markdown table.")
    parser.add_argument("--output-dir", default="outputs", help="Directory containing experiment JSON files.")
    parser.add_argument(
        "--agent-method",
        action="append",
        default=[],
        help="Override mapping in form AgentName=method_key. Can be repeated.",
    )
    parser.add_argument(
        "--show-source",
        action="store_true",
        help="Include source filename column in output table.",
    )
    return parser.parse_args()


def parse_agent_methods(values: List[str]) -> List[Tuple[str, str]]:
    if not values:
        return DEFAULT_AGENT_METHODS

    pairs: List[Tuple[str, str]] = []
    for raw in values:
        if "=" not in raw:
            raise ValueError(f"Invalid --agent-method format: {raw!r}. Expected Agent=method.")
        agent, method = raw.split("=", 1)
        agent = agent.strip()
        method = method.strip()
        if not agent or not method:
            raise ValueError(f"Invalid --agent-method value: {raw!r}")
        pairs.append((agent, method))
    return pairs


def load_json(path: Path) -> Optional[Dict]:
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def infer_method_key(payload: Dict) -> Optional[str]:
    if "method" in payload and isinstance(payload["method"], str):
        return payload["method"]

    prompting_mode = payload.get("prompting_mode")
    use_reflexion = payload.get("use_reflexion")

    if prompting_mode == "react" and use_reflexion is True:
        return "few_shot_react_reflexion"
    if prompting_mode == "react" and use_reflexion is False:
        return "few_shot_react"
    if prompting_mode == "direct" and use_reflexion is True:
        return "few_shot_reflexion"
    if prompting_mode == "direct" and use_reflexion is False:
        return "few_shot"
    return None


def latest_result_for_method(output_dir: Path, method_key: str) -> Tuple[Optional[Path], Optional[Dict]]:
    latest_path: Optional[Path] = None
    latest_payload: Optional[Dict] = None
    latest_mtime = -1.0

    for path in sorted(output_dir.glob("*.json")):
        payload = load_json(path)
        if not payload:
            continue
        if infer_method_key(payload) != method_key:
            continue
        mtime = path.stat().st_mtime
        if mtime > latest_mtime:
            latest_mtime = mtime
            latest_path = path
            latest_payload = payload

    return latest_path, latest_payload


def summarize(payload: Dict) -> Tuple[int, int, float, int]:
    episodes = int(payload.get("episodes", 0))
    results = payload.get("results", [])

    if isinstance(results, list) and results:
        successes = sum(1 for row in results if bool(row.get("success", False)))
        avg_steps = sum(float(row.get("steps", 0)) for row in results) / max(len(results), 1)
        loops_broken = int(payload.get("loops_broken", sum(int(row.get("loops_broken", 0)) for row in results)))
    else:
        sr = float(payload.get("success_rate", 0.0))
        successes = int(round(sr * episodes))
        avg_steps = float(payload.get("avg_steps", 0.0))
        loops_broken = int(payload.get("loops_broken", 0))

    return episodes, successes, avg_steps, loops_broken


def main() -> None:
    args = parse_args()
    mappings = parse_agent_methods(args.agent_method)
    output_dir = Path(args.output_dir)

    if not output_dir.exists():
        raise SystemExit(f"Output directory not found: {output_dir}")

    if args.show_source:
        print("| Agent | SR | Successes | Avg Steps | Loops Broken | Source |")
        print("|---|---:|---:|---:|---:|---|")
    else:
        print("| Agent | SR | Successes | Avg Steps | Loops Broken |")
        print("|---|---:|---:|---:|---:|")

    for agent, method_key in mappings:
        path, payload = latest_result_for_method(output_dir, method_key)
        if not payload:
            if args.show_source:
                print(f"| {agent} | - | - | - | - | - |")
            else:
                print(f"| {agent} | - | - | - | - |")
            continue

        episodes, successes, avg_steps, loops_broken = summarize(payload)
        sr = (successes / max(episodes, 1)) * 100.0
        if args.show_source:
            print(
                f"| {agent} | {sr:.1f}% | {successes} / {episodes} | {avg_steps:.1f} | "
                f"{loops_broken} | {path.name} |"
            )
        else:
            print(f"| {agent} | {sr:.1f}% | {successes} / {episodes} | {avg_steps:.1f} | {loops_broken} |")


if __name__ == "__main__":
    main()
