import argparse
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from collections import deque

from google import genai
from google.genai import types

from prover_store import ProofPyramidStore, load_api_key

class RateLimiter:
    """Enforces a maximum number of requests per 60-second window."""

    def __init__(self, rpm: int | None) -> None:
        self.rpm = rpm if (rpm and rpm > 0) else None
        self._timestamps: deque[float] = deque()

    def acquire(self) -> None:
        if not self.rpm:
            return

        window = 60.0
        now = time.monotonic()

        # Drop timestamps older than 60 seconds
        while self._timestamps and now - self._timestamps[0] >= window:
            self._timestamps.popleft()

        if len(self._timestamps) >= self.rpm:
            sleep_for = window - (now - self._timestamps[0]) + 0.05
            if sleep_for > 0:
                time.sleep(sleep_for)

        # Refresh after any sleep so timestamps stay accurate
        now = time.monotonic()
        while self._timestamps and now - self._timestamps[0] >= window:
            self._timestamps.popleft()

        self._timestamps.append(now)

BASE_DIR = Path(__file__).parent
LOG_PATH = BASE_DIR / "log.txt"
MD_LOG_PATH = BASE_DIR / "log.md"
DEFAULT_MODEL_ID = "gemini-3.5-flash-lite"


def load_env_setting(env_path: Path, var_name: str, default: str) -> str:
    """Loads an optional setting from OS env, then .env, else returns default."""
    if os.environ.get(var_name):
        return os.environ[var_name].strip()
    if env_path.exists():
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == var_name:
                val = v.strip().strip('"').strip("'")
                if val:
                    return val
    return default


def format_markdown_entry(entry: dict[str, Any]) -> str:
    """Formats a single step record as clean, unescaped Markdown for human reading."""
    step = entry.get("step", "?")
    role = str(entry.get("role", "proposer")).capitalize()
    model = entry.get("model", "unknown")
    ts = entry.get("timestamp", "")
    tokens = entry.get("tokens_used", 0)
    exec_res = entry.get("exec_result", {}) or {}
    ok = exec_res.get("ok")
    status_label = "OK" if ok else "ERROR"
    stdout = exec_res.get("stdout") or []
    error = exec_res.get("error")
    raw_body = (entry.get("model_output") or "").strip()

    lines = [
        f"## Step {step} — {role} (`{model}`) · {ts}",
        f"- **Status:** `{status_label}` | **Tokens:** `{tokens}`",
    ]
    if stdout:
        lines.append(f"- **Stdout:** `{' | '.join(str(s) for s in stdout)}`")
    if error:
        lines.append(f"- **Error:** `{error}`")
    lines.extend(["", raw_body, "", "---", ""])
    return "\n".join(lines)


_FORMATTED_PROOF_RE = re.compile(
    r"\n*###\s+Formatted Proof\s*/\s*Notes\b[\s\S]*$", flags=re.IGNORECASE
)


def strip_formatted_proof_section(text: str) -> str:
    """Removes the human-only `### Formatted Proof / Notes` tail for lean log.txt storage."""
    return _FORMATTED_PROOF_RE.sub("", text).strip()


def append_log(
    log_path: Path, entry: dict[str, Any], md_path: Path | None = None
) -> None:
    """Appends lean JSONL to `log_path` (for Gemini) and full Markdown to `md_path` (for humans)."""
    if md_path is not None:
        needs_header = not md_path.exists() or md_path.stat().st_size == 0
        with md_path.open("a", encoding="utf-8") as mf:
            if needs_header:
                mf.write("# Proof Pyramid Run Log\n\n")
            mf.write(format_markdown_entry(entry))

    lean_entry = dict(entry)
    if "model_output" in lean_entry and lean_entry["model_output"]:
        lean_entry["model_output"] = strip_formatted_proof_section(lean_entry["model_output"])

    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(lean_entry, ensure_ascii=False) + "\n")


def get_next_step(store: ProofPyramidStore, log_path: Path) -> int:
    """Returns the next sequential step number across runs using DB meta + log tail."""
    try:
        meta_step = int(store.get_meta("last_step", "0") or 0)
    except ValueError:
        meta_step = 0

    log_step = 0
    for rec in read_recent_logs(log_path):
        step_val = rec.get("step")
        if isinstance(step_val, int) and step_val > log_step:
            log_step = step_val

    return max(meta_step, log_step) + 1


def read_recent_logs(
    log_path: Path, limit: int = 3, max_tail_bytes: int = 65536
) -> list[dict[str, Any]]:
    """Reads the last `limit` step records via tail-seek so large logs stay O(1)."""
    if not log_path.exists():
        return []

    file_size = log_path.stat().st_size
    if file_size == 0:
        return []

    with log_path.open("rb") as f:
        if file_size > max_tail_bytes:
            f.seek(file_size - max_tail_bytes)
            f.readline()  # discard partial first line after mid-file seek
        tail_text = f.read().decode("utf-8", errors="replace")

    lines = [ln.strip() for ln in tail_text.splitlines() if ln.strip()]
    recent: list[dict[str, Any]] = []
    for ln in lines[-limit:]:
        try:
            rec = json.loads(ln)
            exec_res = rec.get("exec_result", {})
            model_out = rec.get("model_output", "")
            first_line = model_out.splitlines()[0][:240] if model_out else ""
            recent.append(
                {
                    "step": rec.get("step"),
                    "role": rec.get("role", "proposer"),
                    "ok": exec_res.get("ok"),
                    "error": exec_res.get("error"),
                    "stdout": exec_res.get("stdout", [])[:5],
                    "summary": first_line,
                }
            )
        except json.JSONDecodeError:
            recent.append({"raw": ln[:240]})
    return recent


def build_turn_payload(
    store: ProofPyramidStore, log_path: Path, role: str, extra_context: str = ""
) -> str:
    overview = store.get_overview()
    validation = store.validate_dag("n_0001")
    recent_logs = read_recent_logs(log_path)

    payload = {
        "dag_overview": overview,
        "dag_validation": validation,
        "recent_logs": recent_logs,
    }
    if role == "critic":
        instruction = (
            "Audit the most recent proposals, candidate proofs, or open leaf nodes. "
            "Check logical soundness and complexity barriers, then record reviews and "
            "promote/flag/prune via a ```python``` block using `store`."
        )
    else:
        instruction = (
            "Propose the next smallest verifiable step (subgoal, strategy, lemma, or "
            "candidate proof on an actionable node) and write a ```python``` block using `store`."
        )

    parts = [
        "Current Proof Pyramid State & Recent Log Tail (JSON):",
        json.dumps(payload, indent=2),
    ]
    if extra_context:
        parts.append(f"Additional Turn Context:\n{extra_context}")
    parts.append(instruction)
    return "\n\n".join(parts)


def run_agent_turn(
    client: genai.Client,
    model_id: str,
    system_prompt: str,
    user_msg: str,
    store: ProofPyramidStore,
    temperature: float = 0.2,
    max_retries: int = 1,
) -> tuple[str, dict[str, Any], int]:
    """Calls Gemini and executes the returned ```python``` block, retrying once on code error."""
    total_tokens = 0
    prompt_text = user_msg
    last_text = ""
    last_exec: dict[str, Any] = {"ok": False, "error": "No attempt made"}

    for attempt in range(max_retries + 1):
        try:
            response = client.models.generate_content(
                model=model_id,
                contents=prompt_text,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=temperature,
                ),
            )
        except Exception as exc:
            return (
                last_text,
                {"ok": False, "error": f"APIError: {type(exc).__name__}: {exc}"},
                total_tokens,
            )

        last_text = response.text or ""
        if response.usage_metadata and response.usage_metadata.total_token_count:
            total_tokens += int(response.usage_metadata.total_token_count)

        last_exec = store.run_model_code(last_text)
        if last_exec.get("ok") or attempt == max_retries:
            break

        prompt_text = (
            f"{user_msg}\n\n"
            f"Your previous ```python``` block failed with:\n{json.dumps(last_exec, indent=2)}\n"
            "Fix the Python code and return a valid ```python``` block using only allowed `store` methods."
        )

    return last_text, last_exec, total_tokens


SUMMARY_SYSTEM_PROMPT = (
    "You maintain a bounded, high-signal strategic summary of a Proof Pyramid DAG. "
    "Merge the previous rolling summary with the exact DAG delta and top-level skeleton. "
    "Never contradict the SQLite top_skeleton or level_histogram. Keep total length under 350 words "
    "using four concise sections: Active Strategies, Proven Toolbox, Dead Ends & Barriers, Next Focus. "
    "Preserve exact node IDs (e.g. n_0004) for key lemmas and pruned branches."
)


def update_rolling_summary(
    client: genai.Client,
    model_id: str,
    store: ProofPyramidStore,
) -> tuple[str, int, bool]:
    """Updates summary_new = f(summary_old, dag_changes, top_skeleton) in pyramid_meta."""
    prev = store.get_rolling_summary()
    changes = store.get_changes_since(prev["last_summary_at"], limit=40)
    if not (changes["nodes"] or changes["edges"] or changes["reviews"]):
        return prev["summary"], 0, False

    snapshot = store.get_dag_snapshot(frontier_limit=10)
    payload = {
        "previous_summary": prev["summary"] or "(none yet)",
        "dag_changes_since_last_summary": changes,
        "level_histogram": snapshot["level_histogram"],
        "top_skeleton": snapshot["top_skeleton"],
        "recent_pruned": snapshot["recent_pruned"],
    }
    watermark = utc_watermark(changes)
    try:
        response = client.models.generate_content(
            model=model_id,
            contents=json.dumps(payload, indent=2),
            config=types.GenerateContentConfig(
                system_instruction=SUMMARY_SYSTEM_PROMPT,
                temperature=0.1,
            ),
        )
        new_summary = (response.text or "").strip()
        tokens = 0
        if response.usage_metadata and response.usage_metadata.total_token_count:
            tokens = int(response.usage_metadata.total_token_count)
        if new_summary:
            store.save_rolling_summary(new_summary, last_summary_at=watermark)
            return new_summary, tokens, True
    except Exception:
        pass
    return prev["summary"], 0, False


def utc_watermark(changes: dict[str, Any]) -> str:
    """Returns the latest timestamp present in a delta batch (or current UTC)."""
    stamps = (
        [n["updated_at"] for n in changes.get("nodes", [])]
        + [e["created_at"] for e in changes.get("edges", [])]
        + [r["created_at"] for r in changes.get("reviews", [])]
    )
    return max(stamps) if stamps else datetime.now(timezone.utc).isoformat()


def print_inspection(store: ProofPyramidStore) -> None:
    overview = store.get_overview()
    validation = store.validate_dag("n_0001")
    print("=== DAG Validation ===")
    print(json.dumps(validation, indent=2))
    print("\n=== DAG Overview ===")
    print(json.dumps(overview, indent=2))


def parse_args() -> argparse.Namespace:
    DEFAULT_PROBLEM = (
        "Determine whether P = NP: whether every decision problem whose solution "
        "can be verified in deterministic polynomial time (NP) can also be solved "
        "by a deterministic Turing machine in polynomial time (P)."
    )

    parser = argparse.ArgumentParser(description="Proof Pyramid DAG Theorem Prover")
    parser.add_argument("--steps", type=int, default=1, help="Number of proposer/critic cycles to run")
    parser.add_argument(
        "--problem",
        type=str,
        default=DEFAULT_PROBLEM,
        help="Target problem statement to prove (used as apex node n_0001 if DB is empty)",
    )
    parser.add_argument(
        "--problem-file",
        type=Path,
        default=None,
        help="Path to a text/markdown file containing a detailed problem statement or focus",
    )
    parser.add_argument(
        "--project",
        type=str,
        default="PNP",
        help="Project/run name used for default DB and log filenames when not explicitly overridden",
    )
    parser.add_argument("--model", type=str, default=None, help="Gemini model ID override")
    parser.add_argument("--inspect", action="store_true", help="Inspect DAG state & validation and exit")
    parser.add_argument("--no-critic", action="store_true", help="Skip the critic/verifier turn each step")
    parser.add_argument(
        "--summary-every",
        type=int,
        default=1,
        help="Update recursive strategic summary every N steps (0 disables)",
    )
    return parser.parse_args()


def ensure_root_node(store: ProofPyramidStore, problem_text: str) -> None:
    """Creates apex node `n_0001` from `problem_text` if the DB has no root yet."""
    if store.get_node("n_0001") or not problem_text:
        return
    summary = problem_text.splitlines()[0][:140]
    store.insert_node(
        node_id="n_0001",
        kind="theorem",
        level=10,
        status="open",
        statement=problem_text,
        summary=f"Apex theorem: {summary}",
    )


def main() -> None:
    rpm_raw = load_env_setting(BASE_DIR / ".env", "GEMINI_RPM", "15")
    rpm = int(rpm_raw) if str(rpm_raw).strip() else 15
    rate_limiter = RateLimiter(rpm)

    args = parse_args()

    project = args.project
    db_path = BASE_DIR / f"proof_dag_{project}.db"
    log_path = BASE_DIR / f"log_{project}.txt"
    md_path = BASE_DIR / f"log_{project}.md"

    if args.problem_file and not args.problem_file.exists():
        raise FileNotFoundError(f"Problem file not found: {args.problem_file}")

    problem_text = (
        args.problem_file.read_text(encoding="utf-8").strip()
        if args.problem_file
        else (args.problem or "").strip()
    )

    store = ProofPyramidStore(
        db_path=db_path,
        schema_path=BASE_DIR / "schema.json",
    )

    try:
        ensure_root_node(store, problem_text)

        proposer_prompt = (BASE_DIR / "prompt.txt").read_text(encoding="utf-8")
        critic_path = BASE_DIR / "critic_prompt.txt"
        critic_prompt = (
            critic_path.read_text(encoding="utf-8") if critic_path.exists() else proposer_prompt
        )

        if problem_text:
            problem_block = (
                "\n\nTarget Problem:\n"
                f"{problem_text}\n"
                "Focus decompositions, definitions, strategies, lemmas, and pruning on this target."
            )
            proposer_prompt = proposer_prompt + problem_block
            critic_prompt = critic_prompt + problem_block

        api_key = load_api_key(BASE_DIR / ".env", "GEMINI_API_KEY")
        model_id = args.model or load_env_setting(
            BASE_DIR / ".env", "GEMINI_MODEL", DEFAULT_MODEL_ID
        )
        client = genai.Client(api_key=api_key)

        start_step = get_next_step(store, log_path)
        for step in range(start_step, start_step + args.steps):
            if store.validate_dag("n_0001")["root_proven"]:
                print(f"Root theorem n_0001 is proven! Stopping before step {step}.")
                break

            # 1. Proposer Turn
            proposer_msg = build_turn_payload(store, log_path, role="proposer")
            rate_limiter.acquire()
            p_text, p_exec, p_tokens = run_agent_turn(
                client, model_id, proposer_prompt, proposer_msg, store, temperature=0.55
            )
            append_log(
                log_path,
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "step": step,
                    "role": "proposer",
                    "model": model_id,
                    "tokens_used": p_tokens,
                    "exec_result": p_exec,
                    "model_output": p_text,
                },
                md_path=md_path,
            )
            print(f"=== Step {step} [Proposer] ===")
            print("Execution result:", json.dumps(p_exec, indent=2))
            print("Tokens used:", p_tokens)

            # 2. Critic / Verifier Turn
            if not args.no_critic:
                critic_context = (
                    f"Proposer just ran with result: {json.dumps(p_exec)}\n"
                    f"Proposer summary:\n{p_text[:1500]}"
                )
                rate_limiter.acquire()
                critic_msg = build_turn_payload(
                    store, log_path, role="critic", extra_context=critic_context
                )
                c_text, c_exec, c_tokens = run_agent_turn(
                    client, model_id, critic_prompt, critic_msg, store, temperature=0.1
                )
                append_log(
                    log_path,
                    {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "step": step,
                        "role": "critic",
                        "model": model_id,
                        "tokens_used": c_tokens,
                        "exec_result": c_exec,
                        "model_output": c_text,
                    },
                    md_path=md_path,
                )
                print(f"=== Step {step} [Critic] ===")
                print("Execution result:", json.dumps(c_exec, indent=2))
                print("Tokens used:", c_tokens)

            # 3. Recursive Strategic Summary Update
            if args.summary_every > 0 and step % args.summary_every == 0:
                rate_limiter.acquire()
                summary_text, s_tokens, updated = update_rolling_summary(
                    client, model_id, store
                )
                if updated:
                    append_log(
                        log_path,
                        {
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                            "step": step,
                            "role": "summarizer",
                            "model": model_id,
                            "tokens_used": s_tokens,
                            "exec_result": {"ok": True, "stdout": []},
                            "model_output": summary_text,
                        },
                        md_path=md_path,
                    )
                    print(f"=== Step {step} [Summarizer] ===")
                    print("Updated rolling summary. Tokens used:", s_tokens)

            store.set_meta("last_step", str(step))

        print_inspection(store)
    finally:
        store.close()


if __name__ == "__main__":
    main()
