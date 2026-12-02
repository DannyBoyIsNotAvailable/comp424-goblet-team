"""Experiments for the COMP 424 report: alpha-beta (main) vs baseline-evaluation, and both vs greedy_agent.

This script only CALLS the official simulator and READS its records. It does not change
agents/student_agent.py or any other project file, and it is not part of the submission.

Steps (all run by default, in this order):
  h2h      1. main student_agent vs the baseline-evaluation version: N seeds, each seed played twice
              with the seats swapped (simulator --autoplay --autoplay_runs 2 --seed S), so 2N games.
  greedy   2. main vs greedy_agent and baseline vs greedy_agent on the SAME seeds and rules.
  report   3a. results.md / results.csv: W/D/L, as P1 / as P2, mean and max step time, strikes,
              forfeits, peak memory of the agent process (strict mode), plus a per-seed table.
  diverge  3b. divergences.md: positions from the head-to-head games where the two versions choose
              different moves, with the board, both moves and a short tactical note for each move.
  validate 3c. validate_submission.py on the final agent; on Linux with /usr/bin/time, also the
              README's peak-memory measurement.

Everything is written to experiments/results/: commands.txt (every command run), raw/*.jsonl (one
GameRecord per game, enough to replay each game), logs/*.log (the simulator's output), and the reports.

Get the baseline file first (from the repo root):
    git show origin/baseline-evaluation:agents/student_agent.py > experiments/baseline_agent.py
or download agents/student_agent.py from the baseline-evaluation branch on GitHub and save it as
experiments/baseline_agent.py.

Usage (from the repo root, with the course's Python 3.11 environment active):
    python experiments/run_experiments.py                       # everything, 10 seeds
    python experiments/run_experiments.py --steps report,diverge # only rebuild the reports
    python experiments/run_experiments.py --seeds 3 17 42        # your own seeds
Finished (experiment, seed) pairs are skipped when the script is run again; --force replays them.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

MAIN_SPEC = "agents/student_agent.py"
DEFAULT_BASELINE = "experiments/baseline_agent.py"
GREEDY_SPEC = "greedy_agent"
SIZE_NAMES = {0: "S", 1: "M", 2: "L"}
ALL_STEPS = ["h2h", "greedy", "report", "diverge", "validate"]


# --------------------------------------------------------------------------- setup

def get_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--baseline", default=DEFAULT_BASELINE,
                   help="path of the baseline-evaluation student_agent.py (default: %(default)s)")
    p.add_argument("--seeds", type=int, nargs="*", default=None,
                   help="seeds to play; default: the first --n_seeds seeds from 0 up that give distinct "
                        "(obstacle, removed size) configurations")
    p.add_argument("--n_seeds", type=int, default=10)
    p.add_argument("--steps", default=",".join(ALL_STEPS),
                   help=f"comma-separated subset of {ALL_STEPS} (default: all)")
    p.add_argument("--out", default=os.path.join(HERE, "results"))
    p.add_argument("--no_strict", action="store_true",
                   help="run agents in-process instead of the tournament harness (--strict). Faster to "
                        "start, but no peak-memory numbers and no tournament limits.")
    p.add_argument("--force", action="store_true", help="replay seeds that already have results")
    p.add_argument("--max_divergences", type=int, default=3,
                   help="stop the divergence search after this many positions (default: %(default)s)")
    p.add_argument("--diverge_start", type=int, default=4,
                   help="skip the opening: look for divergences from this ply on (default: %(default)s)")
    p.add_argument("--diverge_plies", type=int, default=20,
                   help="...up to this ply of each game (default: %(default)s)")
    p.add_argument("--memory_runs", type=int, default=10,
                   help="games for the /usr/bin/time -v memory run; the README's command uses 100")
    args = p.parse_args()
    args.steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    bad = [s for s in args.steps if s not in ALL_STEPS]
    if bad:
        p.error(f"unknown step(s) {bad}; choose from {ALL_STEPS}")
    return args


def configure_rules():
    """Use the tournament's rule flags, exactly as simulator.main() does, before any agent import."""
    import constants
    constants.configure_rules(allow_moves=constants.ALLOW_MOVES, win_length=constants.WIN_LENGTH)
    return constants


def distinct_seeds(n):
    """The first n seeds from 0 up whose (obstacle, removed size) configurations are all different."""
    from helpers import new_game
    seen, seeds = set(), []
    seed = 0
    while len(seeds) < n:
        _, _, obstacle, removed = new_game(seed)
        cfg = (tuple(int(x) for x in obstacle), int(removed))
        if cfg not in seen:
            seen.add(cfg)
            seeds.append(seed)
        seed += 1
    return seeds


def seed_config(seed):
    from helpers import new_game
    _, _, obstacle, removed = new_game(seed)
    return tuple(int(x) for x in obstacle), int(removed)


class Paths:
    def __init__(self, out):
        self.out = out
        self.raw = os.path.join(out, "raw")
        self.logs = os.path.join(out, "logs")
        self.commands = os.path.join(out, "commands.txt")
        for d in (self.out, self.raw, self.logs):
            os.makedirs(d, exist_ok=True)

    def jsonl(self, exp, seed):
        return os.path.join(self.raw, f"{exp}_seed{seed}.jsonl")

    def log(self, exp, seed):
        return os.path.join(self.logs, f"{exp}_seed{seed}.log")


def log_command(paths, cmd, note=""):
    with open(paths.commands, "a", encoding="utf-8") as f:
        f.write(f"# {time.strftime('%Y-%m-%d %H:%M:%S')} {note}\n{' '.join(cmd)}\n\n")


def relpath(path):
    return os.path.relpath(path, REPO).replace("\\", "/")


# --------------------------------------------------------------------------- experiments

def experiments(args):
    """(name, label_A, spec_A, label_B, spec_B) of every experiment."""
    return {
        "h2h": [("h2h_main_vs_baseline", "main", MAIN_SPEC, "baseline", args.baseline)],
        "greedy": [("main_vs_greedy", "main", MAIN_SPEC, "greedy", GREEDY_SPEC),
                   ("baseline_vs_greedy", "baseline", args.baseline, "greedy", GREEDY_SPEC)],
    }


def read_records(path):
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def play_pair(paths, exp, spec_a, spec_b, seed, strict, force):
    """Play the seat-swapped pair of one seed with the official simulator. Returns its 2 records."""
    out_json, out_log = paths.jsonl(exp, seed), paths.log(exp, seed)
    if not force and len(read_records(out_json)) == 2:
        return read_records(out_json), True
    if os.path.exists(out_json):
        os.remove(out_json)
    cmd = [sys.executable, "simulator.py", "--player_1", spec_a, "--player_2", spec_b,
           "--seed", str(seed), "--autoplay", "--autoplay_runs", "2", "--json", relpath(out_json)]
    if strict:
        cmd.append("--strict")
    log_command(paths, cmd, f"{exp} seed {seed}")
    proc = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, encoding="utf-8", errors="replace")
    with open(out_log, "w", encoding="utf-8") as f:
        f.write("$ " + " ".join(cmd) + "\n\n" + proc.stdout + proc.stderr)
    records = read_records(out_json)
    if proc.returncode != 0 or len(records) != 2:
        tail = (proc.stdout + proc.stderr)[-2000:]
        raise SystemExit(f"simulator failed for {exp} seed {seed} (exit {proc.returncode}). "
                         f"Log: {out_log}\n{tail}")
    return records, False


def run_experiments(args, paths, seeds, which):
    for exp, label_a, spec_a, label_b, spec_b in experiments(args)[which]:
        print(f"\n== {exp}: {label_a} ({spec_a}) vs {label_b} ({spec_b}), {len(seeds)} seeds, "
              f"{2 * len(seeds)} games ==")
        for i, seed in enumerate(seeds, 1):
            t0 = time.perf_counter()
            records, cached = play_pair(paths, exp, spec_a, spec_b, seed, not args.no_strict, args.force)
            results = ", ".join(f"g{k + 1}: {describe_result(r)}" for k, r in enumerate(records))
            took = "cached" if cached else f"{time.perf_counter() - t0:.0f} s"
            print(f"  [{i}/{len(seeds)}] seed {seed}: {results}  ({took})", flush=True)


def describe_result(rec):
    if rec["winner"] == 0:
        return f"draw ({rec['reason']}, {rec['plies']} plies)"
    return f"P{rec['winner']} wins ({rec['reason']}, {rec['plies']} plies)"


# --------------------------------------------------------------------------- report

FORFEIT_REASONS = ("hard_timeout", "crash", "too_many_strikes", "init_failed", "init_timeout")


def seat_label(rec, seat, label_a, label_b, name_a):
    """Which of the two experiment agents sat in `seat` of this record."""
    return label_a if rec["players"][str(seat)]["agent"] == name_a else label_b


def summarize(args, paths, seeds):
    from runners import agent_display_name
    rows, per_game, per_seed = [], [], {}
    for group in ("h2h", "greedy"):
        for exp, label_a, spec_a, label_b, spec_b in experiments(args)[group]:
            name_a, name_b = agent_display_name(spec_a), agent_display_name(spec_b)
            if name_a == name_b:
                raise SystemExit(f"{spec_a} and {spec_b} have the same display name {name_a!r}; "
                                 f"rename the baseline file (e.g. experiments/baseline_agent.py)")
            stats = {lab: {"W": 0, "D": 0, "L": 0, "P1": [0, 0, 0], "P2": [0, 0, 0], "times": [],
                           "strikes": defaultdict(int), "forfeits": 0, "rss": []}
                     for lab in (label_a, label_b)}
            n_games = 0
            seed_rows = []
            for seed in seeds:
                recs = read_records(paths.jsonl(exp, seed))
                if len(recs) != 2:
                    continue
                cells = []
                for g, rec in enumerate(recs, 1):
                    n_games += 1
                    labels = {s: seat_label(rec, s, label_a, label_b, name_a) for s in (1, 2)}
                    for seat in (1, 2):
                        st = stats[labels[seat]]
                        res = 0 if rec["winner"] == seat else (1 if rec["winner"] == 0 else 2)  # W/D/L index
                        st["WDL"[res]] += 1
                        st[f"P{seat}"][res] += 1
                        if res == 2 and rec["reason"] in FORFEIT_REASONS:
                            st["forfeits"] += 1
                        for m in rec["moves"]:
                            if m.get("player") == seat and "agent_time" in m:
                                st["times"].append(m["agent_time"])
                                for flag in m["flags"]:
                                    st["strikes"][flag] += 1
                        rss = rec.get("max_rss_mb", {}).get(str(seat))
                        if rss is not None:
                            st["rss"].append(rss)
                    winner = "draw" if rec["winner"] == 0 else labels[rec["winner"]]
                    cells.append((labels[1], winner, rec["reason"], rec["plies"]))
                    per_game.append({"experiment": exp, "seed": seed, "game": g, "P1": labels[1],
                                     "P2": labels[2], "winner": winner, "reason": rec["reason"],
                                     "plies": rec["plies"],
                                     "P1_max_step_s": rec["time"]["1"]["max"],
                                     "P2_max_step_s": rec["time"]["2"]["max"],
                                     "P1_strikes": rec["strikes"]["1"], "P2_strikes": rec["strikes"]["2"],
                                     "raw_file": relpath(paths.jsonl(exp, seed))})
                obstacle, removed = seed_config(seed)
                seed_rows.append((seed, obstacle, SIZE_NAMES[removed], cells))
            for lab, st in stats.items():
                rows.append((exp, lab, n_games, st))
            per_seed[exp] = seed_rows
    return rows, per_game, per_seed


def fmt_wdl(triple):
    return f"{triple[0]}/{triple[1]}/{triple[2]}"


def write_report(args, paths, seeds):
    rows, per_game, per_seed = summarize(args, paths, seeds)
    if not per_game:
        print("No results yet: run the h2h and greedy steps first.")
        return
    lines = ["# Experiment results", "",
             f"Generated {time.strftime('%Y-%m-%d %H:%M')} on {platform.platform()}, "
             f"Python {platform.python_version()}, numpy {__import__('numpy').__version__}.",
             f"Harness: {'in-process (--no_strict)' if args.no_strict else 'tournament harness (--strict)'}; "
             f"each seed is played twice with the seats swapped (`--autoplay --autoplay_runs 2 --seed S`).",
             f"Seeds: {', '.join(map(str, seeds))}", "",
             "## Summary", "",
             "| Experiment | Agent | Games | W | D | L | Score | As P1 W/D/L | As P2 W/D/L | "
             "Mean step (s) | Max step (s) | Strikes (timeout/illegal/exception) | Forfeits | Peak RSS (MB) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    csv_summary = []
    for exp, lab, n, st in rows:
        times = st["times"] or [0.0]
        s = st["strikes"]
        strikes = (s.get("soft_timeout", 0), s.get("illegal_move", 0) + s.get("move_not_allowed", 0),
                   s.get("exception", 0))
        score = 100.0 * (st["W"] + 0.5 * st["D"]) / n if n else 0.0
        rss = f"{max(st['rss']):.1f}" if st["rss"] else "n/a"
        lines.append(f"| {exp} | {lab} | {n} | {st['W']} | {st['D']} | {st['L']} | {score:.1f}% | "
                     f"{fmt_wdl(st['P1'])} | {fmt_wdl(st['P2'])} | {sum(times) / len(times):.3f} | "
                     f"{max(times):.3f} | {strikes[0]}/{strikes[1]}/{strikes[2]} | {st['forfeits']} | {rss} |")
        csv_summary.append({"experiment": exp, "agent": lab, "games": n, "W": st["W"], "D": st["D"],
                            "L": st["L"], "score_pct": round(score, 1), "as_P1_WDL": fmt_wdl(st["P1"]),
                            "as_P2_WDL": fmt_wdl(st["P2"]),
                            "mean_step_s": round(sum(times) / len(times), 4), "max_step_s": round(max(times), 4),
                            "soft_timeouts": strikes[0], "illegal": strikes[1], "exceptions": strikes[2],
                            "forfeits": st["forfeits"], "peak_rss_mb": rss})
    for exp, seed_rows in per_seed.items():
        lines += ["", f"## Per seed: {exp}", "",
                  "| Seed | Obstacle | Removed | Game 1 (P1) | Game 1 result | Game 2 (P1) | Game 2 result |",
                  "|---|---|---|---|---|---|---|"]
        for seed, obstacle, removed, cells in seed_rows:
            parts = []
            for p1, winner, reason, plies in cells:
                result = "draw" if winner == "draw" else f"{winner} wins"
                parts += [p1, f"{result} ({reason}, {plies} plies)"]
            lines.append(f"| {seed} | {obstacle} | {removed} | " + " | ".join(parts) + " |")
    lines += ["", "## Reproduce", "",
              "Every command that produced these games is in `commands.txt`; the raw GameRecords "
              "(seed + full move list, enough to replay each game) are in `raw/`, the simulator output in `logs/`.",
              "", "```", f"python experiments/run_experiments.py --baseline {args.baseline} "
              f"--seeds {' '.join(map(str, seeds))}" + (" --no_strict" if args.no_strict else ""), "```", ""]
    with open(os.path.join(paths.out, "results.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    for name, data in (("results.csv", csv_summary), ("games.csv", per_game)):
        with open(os.path.join(paths.out, name), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0].keys()))
            w.writeheader()
            w.writerows(data)
    print("\n".join(lines[:10 + len(rows)]))
    print(f"\nWrote {relpath(os.path.join(paths.out, 'results.md'))}, results.csv and games.csv")


# --------------------------------------------------------------------------- divergences

def move_text(mv):
    size = SIZE_NAMES[mv.size]
    if mv.src is None:
        return f"place {size} at {tuple(mv.dest)}"
    return f"move {size} {tuple(mv.src)} -> {tuple(mv.dest)}"


def tactical_note(board, reserves, player, mv, constants):
    """Facts a reader can check by hand: immediate win, the opponent's immediate winning replies,
    and the open 3-in-a-lines of each side after the move."""
    from helpers import LINES, check_winner, copy_state, execute_move, get_valid_moves, top_view
    opp = 3 - player
    b, r = copy_state(board, reserves)
    execute_move(b, r, player, mv)
    w = check_winner(b, player)
    if w == player:
        return "wins immediately"
    if w == opp:
        return "LOSES immediately (uncovers the opponent's line)"
    opp_wins = 0
    for om in get_valid_moves(b, r, opp):
        b2, r2 = copy_state(b, r)
        execute_move(b2, r2, opp, om)
        if check_winner(b2, opp) == opp:
            opp_wins += 1
    owners, _ = top_view(b)
    k = constants.WIN_LENGTH
    open3 = {player: 0, opp: 0}
    for line in LINES[k]:
        tops = [int(owners[rr, cc]) for rr, cc in line]
        if constants.OBSTACLE in tops:
            continue
        for who in (player, opp):
            if tops.count(who) == k - 1 and tops.count(constants.EMPTY) == 1:
                open3[who] += 1
    return (f"opponent winning replies: {opp_wins}; open {k - 1}-in-a-line: own {open3[player]}, "
            f"opponent {open3[opp]}")


def choose(agent_cls, board, reserves, player, ply):
    """A fresh agent's move in this position, with the agent's own 2 s budget."""
    agent = agent_cls()
    if hasattr(agent, "turn_count"):          # main's agent derives the ply from how often step() ran
        agent.turn_count = ply // 2
    t0 = time.perf_counter()
    mv = agent.step(board.copy(), reserves.copy(), player, 3 - player)
    info = {"time": time.perf_counter() - t0}
    for attr in ("completed_depth", "last_score", "nodes_searched"):
        if hasattr(agent, attr):
            info[attr] = getattr(agent, attr)
    return mv, info


def find_divergences(args, paths, seeds):
    constants = configure_rules()
    from helpers import Move, execute_move, new_game, render_text, state_key
    from runners import agent_display_name, load_agent_class
    if not os.path.isfile(os.path.join(REPO, args.baseline)) and not os.path.isfile(args.baseline):
        raise SystemExit(f"baseline file not found: {args.baseline}")
    main_cls = load_agent_class(os.path.join(REPO, MAIN_SPEC))
    base_cls = load_agent_class(os.path.join(REPO, args.baseline) if not os.path.isabs(args.baseline)
                                else args.baseline)
    name_main = agent_display_name(MAIN_SPEC)
    found, checked, seen = [], 0, set()
    print(f"\n== divergences: plies {args.diverge_start}..{args.diverge_plies - 1} of the head-to-head games, "
          f"up to {args.max_divergences} positions (about 4 s per position checked) ==")
    for seed in seeds:
        if len(found) >= args.max_divergences:
            break
        hit_in_seed = False
        for g, rec in enumerate(read_records(paths.jsonl("h2h_main_vs_baseline", seed)), 1):
            if len(found) >= args.max_divergences or hit_in_seed:   # one example per seed
                break
            board, reserves, _, _ = new_game(seed)
            hit_in_game = False
            for m in rec["moves"][:args.diverge_plies]:
                if m.get("pass"):
                    continue
                player, ply = m["player"], m["ply"]
                key = state_key(board, reserves, player)
                if ply >= args.diverge_start and key not in seen:
                    seen.add(key)
                    checked += 1
                    mv_main, info_main = choose(main_cls, board, reserves, player, ply)
                    mv_base, info_base = choose(base_cls, board, reserves, player, ply)
                    if mv_main != mv_base:
                        mover = "main" if rec["players"][str(player)]["agent"] == name_main else "baseline"
                        found.append({"seed": seed, "game": g, "ply": ply, "player": player, "mover": mover,
                                      "board": render_text(board, reserves),
                                      "main": (mv_main, info_main,
                                               tactical_note(board, reserves, player, mv_main, constants)),
                                      "baseline": (mv_base, info_base,
                                                   tactical_note(board, reserves, player, mv_base, constants)),
                                      "result": describe_result(rec)})
                        print(f"  seed {seed} game {g} ply {ply}: main {move_text(mv_main)} | "
                              f"baseline {move_text(mv_base)}", flush=True)
                        hit_in_game = hit_in_seed = True
                played = Move(None if m["src"] is None else tuple(m["src"]), tuple(m["dest"]), m["size"])
                execute_move(board, reserves, player, played)
                if hit_in_game:            # one position per game, so the examples come from different games
                    break
    lines = ["# Positions where main and baseline choose different moves", "",
             f"Checked {checked} distinct positions from plies {args.diverge_start}..{args.diverge_plies - 1} of the "
             f"head-to-head games; each agent was asked once, fresh, with its normal 2 s budget. "
             f"Search is time-bounded, so a rerun on another machine can differ slightly.", ""]
    if not found:
        lines.append("No differing move found in the positions checked: raise --diverge_plies or lower --diverge_start.")
    for i, d in enumerate(found, 1):
        lines += [f"## {i}. Seed {d['seed']}, game {d['game']}, ply {d['ply']}: P{d['player']} to move "
                  f"(in the game, {d['mover']} was P{d['player']}); game result: {d['result']}", "",
                  "```", d["board"].rstrip(), "```", "",
                  "| Version | Move | Search info | Tactical note after the move |", "|---|---|---|---|"]
        for lab in ("main", "baseline"):
            mv, info, note = d[lab]
            info_txt = ", ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in info.items())
            lines.append(f"| {lab} | {move_text(mv)} | {info_txt} | {note} |")
        lines += ["", "Explanation: _(fill in: what the deeper search sees here, or why the game "
                      "still ended in a draw)_", ""]
    with open(os.path.join(paths.out, "divergences.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Wrote {relpath(os.path.join(paths.out, 'divergences.md'))} ({len(found)} positions)")


# --------------------------------------------------------------------------- validator and memory

def run_validation(args, paths):
    cmd = [sys.executable, "validate_submission.py", MAIN_SPEC]
    log_command(paths, cmd, "validator")
    print("\n== validator ==")
    proc = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = proc.stdout + proc.stderr
    with open(os.path.join(paths.logs, "validator.log"), "w", encoding="utf-8") as f:
        f.write("$ " + " ".join(cmd) + "\n\n" + out)
    result = [l for l in out.splitlines() if l.startswith("RESULT")]
    print(result[-1] if result else out[-1500:])
    if sys.version_info[:2] != (3, 11):
        print(f"NOTE: this ran on Python {platform.python_version()}; the tournament uses 3.11. "
              f"Run the validator once more in a Python 3.11 environment.")

    print("\n== peak memory ==")
    gnu_time = "/usr/bin/time"
    if not sys.platform.startswith("linux") or not os.path.exists(gnu_time):
        print("Skipped: needs Linux with /usr/bin/time. The strict games' 'Peak RSS (MB)' column in "
              "results.md is the peak memory of each agent process.")
        return
    cmd = [gnu_time, "-v", sys.executable, "simulator.py", "--player_1", "random_agent",
           "--player_2", "student_agent", "--autoplay", "--autoplay_runs", str(args.memory_runs)]
    log_command(paths, cmd, "peak memory (README command, fewer games)")
    proc = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = proc.stdout + proc.stderr
    with open(os.path.join(paths.logs, "memory.log"), "w", encoding="utf-8") as f:
        f.write("$ " + " ".join(cmd) + "\n\n" + out)
    m = re.search(r"Maximum resident set size \(kbytes\): (\d+)", out)
    print(f"Maximum resident set size: {int(m.group(1)) / 1024:.1f} MB (limit 500 MB)" if m
          else "Could not read the peak memory; see logs/memory.log")


# --------------------------------------------------------------------------- main

def main():
    args = get_args()
    configure_rules()
    paths = Paths(args.out)
    seeds = args.seeds if args.seeds else distinct_seeds(args.n_seeds)
    needs_baseline = {"h2h", "greedy", "diverge"} & set(args.steps)
    base_path = args.baseline if os.path.isabs(args.baseline) else os.path.join(REPO, args.baseline)
    if needs_baseline and not os.path.isfile(base_path):
        raise SystemExit(f"Baseline agent not found at {args.baseline}.\nFrom the repo root run:\n"
                         f"  git show origin/baseline-evaluation:agents/student_agent.py > {DEFAULT_BASELINE}")
    if os.path.abspath(base_path).startswith(os.path.join(REPO, "agents") + os.sep):
        raise SystemExit("Keep the baseline file outside agents/ (the agents package would register "
                         "two student_agent classes). Use experiments/baseline_agent.py.")
    print("Seeds and configurations:")
    for s in seeds:
        obstacle, removed = seed_config(s)
        print(f"  seed {s}: obstacle {obstacle}, removed {SIZE_NAMES[removed]}")
    t0 = time.perf_counter()
    if "h2h" in args.steps:
        run_experiments(args, paths, seeds, "h2h")
    if "greedy" in args.steps:
        run_experiments(args, paths, seeds, "greedy")
    if "report" in args.steps:
        write_report(args, paths, seeds)
    if "diverge" in args.steps:
        find_divergences(args, paths, seeds)
    if "validate" in args.steps:
        run_validation(args, paths)
    print(f"\nDone in {(time.perf_counter() - t0) / 60:.1f} min. Output: {relpath(paths.out)}/")


if __name__ == "__main__":
    main()
