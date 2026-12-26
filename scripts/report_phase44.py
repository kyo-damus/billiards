"""Aggregate-only output. No usernames, raw game logs, paths or device inventory."""

import json
import sys
from pathlib import Path


def report(root):
    def load(path):
        return json.loads(path.read_text())

    first = root / "initial_dev.json"
    if not first.is_file():
        print("No initial development audit yet.")
        return

    def show(label, dev):
        print(label, "boards", dev["boards"])
        for key in (
            "all",
            "macro_top",
            "DIRECT_ATTACK/0",
            "DIRECT_ATTACK/kick",
            "POSITION_ATTACK/0",
            "POSITION_ATTACK/kick",
            "SAFETY/0",
            "SAFETY/kick",
        ):
            items = [
                v
                for k, v in dev["metrics"].items()
                if k == key
                or (
                    key.endswith("/kick")
                    and k.startswith(key[:-4])
                    and not k.endswith("/0")
                )
            ]

            def total(field, rows=items):
                return sum(v.get(field, 0) for v in rows)

            n = total("attempted")
            e = total("executed")
            if n:
                print(
                    key,
                    "n",
                    n,
                    "rejected",
                    n - e,
                    "cue",
                    total("cue_obstructions"),
                    "foul",
                    f"{total('fouls')}/{e}",
                    "route",
                    total("matched"),
                    "route+goal",
                    total("matched_success"),
                )

    show("parent", load(first))
    rounds = [
        load(p)
        for p in sorted(root.glob("round_*/summary.json"))
        if p.with_name("model.pt").is_file()
    ]
    if rounds:
        print(
            "rounds",
            len(rounds),
            "completed",
            sum(r["completed"] for r in rounds),
            "shots",
            sum(r["shots"] for r in rounds),
        )
        show(f"round {rounds[-1]['round']}", rounds[-1]["dev"])
        m = rounds[-1]["dev"]["metrics"]["all"]
        print(
            "chosen mode counts",
            [m.get(f"mode_{i}", 0) for i in range(5)],
            "selector Brier",
            m.get("selector_brier"),
        )
    if (root / "summary.json").exists():
        summary = load(root / "summary.json")
        print(summary["status"], summary["partition"])
        for name, v in summary["comparisons"].items():
            print(
                name,
                "pairs",
                v["pairs"],
                "incomplete",
                v["counts"].get("incomplete_pairs", 0),
                "win rate",
                v["win_rate_complete_pairs"],
                "95% CI",
                v["pair_bootstrap_95"],
            )
    else:
        print("Paired evaluation pending.")


if __name__ == "__main__":
    report(Path(sys.argv[1]))
