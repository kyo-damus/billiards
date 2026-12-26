"""Warm-start from the final Phase43 proposal. See docs/PHASE44.md."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch

from scripts import phase43 as old
from src.game.route_v4.audit import audit, cases
from src.game.route_v4.experiment import digest, partition
from src.game.route_v4.learning import Replay, examples
from src.game.route_v4.models import VERSION as PARENT
from src.game.route_v4.models import Model
from src.game.route_v4.refinement import VERSION, RefinedModel, RefinementTrainer
from src.pipelines.experiment_io import lock_run
from src.pipelines.experiment_io import write_experiment_json as write

PARENT_ROOT = Path("artifacts/runs/phase43_main_v1/proposal")
BUDGET = (
    "race_to",
    "max_shots",
    "max_rails",
    "per_depth",
    "simulations",
    "depth",
    "probes",
)


def read(path):
    return json.loads(path.read_text())


def settings(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["pilot", "winter", "evaluate"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--parent-root", type=Path, default=PARENT_ROOT)
    p.add_argument("--device", default="cpu", choices=["cuda", "cpu"])
    p.add_argument("--workers", type=int)
    p.add_argument("--keep-training-games", action="store_true")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--partition", choices=["dev", "test"], default="dev")
    p.add_argument(
        "--modes",
        nargs="+",
        choices=["phase43", "phase43_micro", *old.MODES[:-1]],
        default=["phase43", "phase43_micro", "direct"],
    )
    for key, default in dict(
        rounds=48,
        matches=32,
        updates=1000,
        batch=128,
        warmup=500,
        capacity=4096,
        audit_boards=128,
        explore=6,
        pairs=64,
        seed=6000000,
    ).items():
        p.add_argument("--" + key.replace("_", "-"), type=int, default=default)
    a = p.parse_args(argv)
    root = a.parent_root
    prior = read(root / "manifest.json")
    prev = prior["settings"]
    if prev["stage"] != "proposal":
        p.error("Require an independent Phase43 proposal run")
    a.parent = root / "proposal" / f"round_{prev['rounds'] - 1:03d}" / "model.pt"
    a.split = prev["split"]
    if digest(a.split) != prior["files"]["split"]:
        p.error("Layout split differs from Phase43")
    for k in BUDGET:
        setattr(a, k, prev[k])
    if a.workers is None:
        a.workers = prev["workers"]
    a.pp_samples, a.pp_breadth, a.pp_replies = 8, 12, 4
    if a.stage == "pilot":
        vars(a).update(
            rounds=1,
            matches=2,
            updates=8,
            warmup=4,
            batch=16,
            simulations=8,
            depth=1,
            probes=1,
            per_depth=1,
            audit_boards=4,
            explore=2,
            pairs=1,
            modes=["phase43"],
            seed=5800000,
            workers=min(a.workers, 2),
        )
    if a.stage == "evaluate":
        if not a.checkpoint:
            p.error("Evaluation requires --checkpoint")
    elif a.checkpoint or a.partition != "dev":
        p.error("Training can only use dev diagnostics and the fixed parent")
    if a.device == "cuda" and (
        not torch.cuda.is_available() or torch.cuda.device_count() != 1
    ):
        p.error("Expose one GPU using CUDA_VISIBLE_DEVICES")
    if (
        min(
            a.workers,
            a.rounds,
            a.matches,
            a.updates,
            a.batch,
            a.capacity,
            a.audit_boards,
            a.explore,
            a.pairs,
        )
        < 1
        or a.warmup < 0
        or a.race_to < 2
        or len(a.modes) != len(set(a.modes))
    ):
        p.error("Invalid training or evaluation settings")
    if a.stage == "winter" and not (
        6000000 <= a.seed and a.seed + 2 * a.race_to * a.matches * a.rounds <= 7000000
    ):
        p.error("Training seeds must be within [6000000, 7000000)")
    old.search(a)
    return a


def identity(a):
    root = Path(__file__).resolve().parents[1]
    files = [root / "cpp_simulator.cpp", root / "CMakeLists.txt"]
    for sub in ["src", "scripts"]:
        files.extend(sorted((root / sub).rglob("*.py")))
    files.extend(sorted((root / "libs/fastfiz/FastFiz-0.2/FastFiz").glob("*.[ch]pp")))
    files.extend(sorted((root / "libs/fastfiz/FastFiz-0.2/FastFiz").glob("*.h")))
    source = hashlib.sha256(
        "".join(str(f.relative_to(root)) + digest(f) for f in files).encode()
    ).hexdigest()
    inputs = dict(split=digest(a.split), parent=digest(a.parent))
    if a.checkpoint:
        inputs["checkpoint"] = digest(a.checkpoint)
    return dict(
        source=source,
        files=inputs,
        version=VERSION,
        torch=str(torch.__version__),
        settings={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
    )


def lineage(a, run, parent):
    info = parent["meta"]
    prev = read(a.parent_root / "manifest.json")
    if (
        parent["kind"] != PARENT
        or info["smoke"]
        or info["rules"] != "alternate-wpa"
        or info["split"] != run["files"]["split"]
        or info["micro"] != prev["files"]["micro"]
        or info["race_to"] != a.race_to
        or info["max_rails"] != a.max_rails
        or parent["round"] + 1 != prev["settings"]["rounds"]
    ):
        raise ValueError("Incompatible Phase43 parent")
    end = a.seed + a.rounds * a.matches * 2 * a.race_to
    lo, hi = info["seed_range"]
    if a.stage != "evaluate" and lo < end and a.seed < hi:
        raise ValueError("Training ranges overlap")
    return dict(
        info,
        parent=run["files"]["parent"],
        parent_seeds=[lo, hi],
        seed_range=[a.seed, end],
        smoke=a.stage == "pilot",
        search={k: getattr(a, k) for k in BUDGET},
    )


def train(a, net, meta, dev):
    trainer = RefinementTrainer(net)
    stride = 2 * a.race_to
    info = {}
    present = [
        (a.out / f"round_{j:03d}" / "model.pt").is_file() for j in range(a.rounds)
    ]
    if present != sorted(present, reverse=True):
        raise ValueError("Gap in saved rounds. Refusing to mix different trajectories.")
    for i in range(a.rounds):
        root = a.out / f"round_{i:03d}"
        ckpt = root / "model.pt"
        stats = root / "summary.json"
        if ckpt.exists():
            info = read(stats)
            if (
                info["round"] != i
                or info["meta"] != meta
                or digest(ckpt) != info["sha256"]
            ):
                raise ValueError("Round checkpoint mismatch")
            if (
                i + 1 < a.rounds
                and (a.out / f"round_{i + 1:03d}" / "model.pt").exists()
            ):
                continue
            saved = old.load(ckpt)
            if saved["round"] != i or saved["meta"] != meta or saved["kind"] != VERSION:
                raise ValueError("Wrong round on resume")
            net.load_state_dict(saved["weights"])
            for name, opt in trainer.opts.items():
                opt.load_state_dict(saved["optimizers"][name])
            del saved
            continue
        root.mkdir(exist_ok=True)
        estimate = info["temporary_bytes"] + 2 * info["model_bytes"] if i else 0
        if shutil.disk_usage(root).free < 2**30 + estimate:
            raise RuntimeError(
                "Insufficient space for another round. Free space and resume."
            )
        start = a.seed + i * a.matches * stride
        jobs = [
            (root / f"train_{s}.json.gz", s, m % 2, None, 0)
            for m in range(a.matches)
            for s in [start + m * stride]
        ]
        print(f"Round {i + 1}/{a.rounds}, {a.matches} self-play matches", flush=True)
        replay = Replay(start, a.capacity)
        completed = shots = stops = 0
        for game in old.games(a, net.eval(), None, partition(a.split, "dev"), jobs):
            completed += int(game["match_finished"])
            shots += game["shots"]
            for key, data in examples(game, grouped=True):
                replay.add(key, data)
                if key != "macro":
                    stops += len(data[-1])
        if not completed or (a.stage == "pilot" and completed != a.matches):
            raise RuntimeError("Check incomplete training games")
        torch.manual_seed(start + stride * a.matches - 1)
        net.train()
        if i == 0:
            for _ in range(a.warmup):
                trainer.fit_scorers(replay.sample(a.batch, natural=True))
        history = []
        for j in range(1, a.updates + 1):
            row = trainer.macro(replay.sample(a.batch, macro=True))
            row.update(trainer.fit_scorers(replay.sample(a.batch, natural=True)))
            row.update(trainer.fit_modes(replay.sample(a.batch), replay.rng))
            if j in (1, a.updates) or j % 100 == 0:
                history.append(dict(step=j, **row))
                print(i, history[-1], flush=True)
        if not bool(net.actor.ready):
            raise RuntimeError("No verified action available to train proposals")
        scores = audit(net, dev)
        seen = {str(k): v for k, v in replay.seen.items()}
        del replay
        payload = dict(
            **net.pack(),
            round=i,
            meta=meta,
            optimizers={k: o.state_dict() for k, o in trainer.opts.items()},
        )
        # Publish checkpoint last. A failed write leaves all generated games for replay.
        pending = root / "model.pending"
        if pending.exists():
            pending.unlink()
        old.save(pending, payload)
        info = dict(
            round=i,
            meta=meta,
            shots=shots,
            completed=completed,
            matches=a.matches,
            history=history,
            dev=scores,
            achieved_stops=stops,
            seen=seen,
            temporary_bytes=sum(job[0].stat().st_size for job in jobs),
            model_bytes=pending.stat().st_size,
            sha256=digest(pending),
        )
        write(stats, info, replace=True)
        pending.rename(ckpt)
        if not a.keep_training_games:
            for job in jobs:
                job[0].unlink()
        print("Saved", ckpt, "macro_top", scores["metrics"]["macro_top"], flush=True)
    return ckpt


def main(argv=None):
    torch.set_num_threads(1)
    a = settings(argv)
    run = identity(a)
    torch.manual_seed(a.seed)
    parent = old.load(a.parent)
    meta = lineage(a, run, parent)
    base = Model.unpack(parent, a.device)
    split = partition(a.split, a.partition)
    seed = (
        8000000 if a.partition == "test" else 7000000 if a.stage != "pilot" else 5900000
    )
    if seed + 2 * a.race_to * a.pairs > (
        seed + 1000000 if a.stage != "pilot" else 6000000
    ):
        raise ValueError("Evaluation seed budget exceeded")
    old.check_eval(a, parent, PARENT, split, seed)
    del parent
    if a.stage == "evaluate":
        ckpt = a.checkpoint
        saved = old.load(ckpt)
        old.check_eval(a, saved, VERSION, split, seed)
        if any(saved["meta"].get(k) != meta[k] for k in meta if k != "seed_range"):
            raise ValueError("Parent or comparison budget mismatch")
        net = RefinedModel.unpack(saved, a.device)
    else:
        net = RefinedModel.from_parent(base).to(a.device)
    a.out.mkdir(parents=True, exist_ok=True)
    with lock_run(a.out):
        path = a.out / "manifest.json"
        if path.exists():
            if read(path) != run:
                raise ValueError(
                    "Resume rejected. Code, environment, inputs or settings differ."
                )
        else:
            if any(p.name != ".run.lock" for p in a.out.iterdir()):
                raise ValueError("Will not reuse an unrelated output directory")
            write(path, run)
        if a.stage != "evaluate":
            dev = cases(a, a.out / "dev", base, split, per_game=8)
            if len(dev) != a.audit_boards:
                raise RuntimeError("Incomplete audit set")
            if not (a.out / "initial_dev.json").exists():
                write(a.out / "initial_dev.json", audit(base, dev))
            ckpt = train(a, net, meta, dev)
        print("Paired evaluation", a.partition, a.modes, flush=True)
        results = old.comparisons(a, split, net.eval(), base, seed)
        incomplete = any(m["counts"].get("incomplete_pairs") for m in results.values())
        summary = dict(
            checkpoint=str(ckpt),
            partition=a.partition,
            comparisons=results,
            status="incomplete_pairs" if incomplete else "completed",
        )
        write(a.out / "summary.json", summary, replace=True)
        for name, m in results.items():
            print(
                name, m["counts"], m["win_rate_complete_pairs"], m["pair_bootstrap_95"]
            )
        if incomplete:
            raise RuntimeError("Incomplete evaluation pairs. Inspect summary.json")
        return summary


if __name__ == "__main__":
    main()
