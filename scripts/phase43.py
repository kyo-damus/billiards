"""Proposal and independent Chen-Li training plus paired evaluations. See docs/PHASE43.md."""

import argparse
import io
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import torch

from src.game.nine_ball_learned_agent import NineBallMicroSACAgent
from src.game.route_v4.audit import audit, cases
from src.game.route_v4.chen import CHEN_VERSION, Chen, ChenCNN, train_batch
from src.game.route_v4.experiment import digest, game_at, new_file, partition, summarize
from src.game.route_v4.learning import Replay, Trainer, examples
from src.game.route_v4.models import VERSION, Model
from src.game.route_v4.opponents import Greedy, PickPocket
from src.game.route_v4.search import RouteAgent, SearchConfig
from src.pipelines.experiment_io import lock_run, write_experiment_json

RUN = "artifacts/runs/"
MODES = ("greedy", "uniform", "direct", "unguarded", "assisted", "pickpocket", "chen")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("proposal", "chen", "evaluate", "smoke"))
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--micro",
        default=RUN + "phase28a_micro_frozen_break_lr1e-4_100000_v1/micro_sac_5d.pt",
    )
    p.add_argument(
        "--policy",
        default=RUN
        + "phase28b_macro_fixed_micro100k_512_v1/iteration_000/macro_policy_v3.pt",
    )
    p.add_argument(
        "--value",
        default=RUN
        + "phase29_macro_fixed_micro100k_512x4_v1/iteration_003/qv/state_v_v3.pt",
    )
    p.add_argument(
        "--split", default="artifacts/rack_layout_splits/phase28a_micro_eval_v1.json"
    )
    p.add_argument("--partition", choices=("dev", "test"), default="dev")
    p.add_argument("--proposal")
    p.add_argument("--chen")
    p.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES[:-1]))
    for key, value in dict(
        workers=1,
        race_to=9,
        max_shots=160,
        rounds=4,
        matches=512,
        updates=10000,
        warmup=500,
        batch=64,
        capacity=8192,
        audit_boards=64,
        pairs=128,
        max_rails=3,
        per_depth=2,
        simulations=128,
        depth=3,
        probes=9,
        explore=6,
        width=192,
        blocks=4,
        chen_cap=1000,
        patience=200,
        chen_breadth=16,
        pp_samples=8,
        pp_breadth=12,
        pp_replies=4,
    ).items():
        p.add_argument("--" + key.replace("_", "-"), type=int, default=value)
    p.add_argument("--seed", type=int)
    a = p.parse_args(argv)
    if a.stage == "smoke":
        vars(a).update(
            race_to=2,
            rounds=1,
            matches=2,
            updates=3,
            warmup=2,
            batch=4,
            audit_boards=4,
            pairs=1,
            simulations=8,
            depth=1,
            probes=1,
            explore=2,
            width=32,
            blocks=1,
            per_depth=1,
            chen_cap=4,
            patience=3,
            chen_breadth=3,
            pp_samples=1,
            pp_breadth=2,
            pp_replies=1,
            partition="dev",
            modes=list(MODES),
        )
    if a.seed is None:
        a.seed = dict(
            proposal=4300000,
            chen=4600000,
            smoke=4900000,
            evaluate=5200000 if a.partition == "dev" else 5600000,
        )[a.stage]
    if (
        a.race_to < 2
        or a.seed < 0
        or a.width % 8
        or min(
            a.workers,
            a.rounds,
            a.matches,
            a.updates,
            a.batch,
            a.pairs,
            a.capacity,
            a.width,
            a.blocks,
            a.max_shots,
        )
        < 1
        or a.warmup < 0
        or a.audit_boards < 0
    ):
        p.error("Invalid settings. Race to at least 2, width divisible by 8.")
    if (
        len(set(a.modes)) != len(a.modes)
        or a.explore < 0
        or min(
            a.chen_cap,
            a.patience,
            a.chen_breadth,
            a.pp_samples,
            a.pp_breadth,
            a.pp_replies,
        )
        < 1
    ):
        p.error("Require distinct modes and valid exploration budgets")
    if a.stage == "evaluate" and (not a.proposal or "chen" in a.modes and not a.chen):
        p.error("Supply --proposal and, when evaluating chen, --chen")
    if a.device == "cuda" and (
        not torch.cuda.is_available() or torch.cuda.device_count() != 1
    ):
        p.error("Expose exactly one available GPU with CUDA_VISIBLE_DEVICES")
    return a


def search(a):
    return SearchConfig(a.max_rails, a.per_depth, a.simulations, a.depth, a.probes)


def chen_agent(a, net, breaker, seed, train=False):
    return Chen(
        breaker,
        a.max_rails,
        seed,
        net,
        cap=a.chen_cap,
        patience=a.patience,
        breadth=a.chen_breadth,
        train=train,
    )


def save(path, pack):
    with new_file(path) as tmp:
        torch.save(pack, tmp)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def play_job(a, net, other, split, job):
    """Use a fresh search tree and the same seed regardless of scheduling order."""
    path, s, first, mode, player = job
    evaluation = mode is not None
    if path.exists():
        return game_at(path, None, s, first, a, split, evaluation)
    torch.manual_seed(s)
    if not evaluation:
        agent = (
            chen_agent(a, net, other, s, True)
            if isinstance(net, ChenCNN)
            else RouteAgent(net, replace(search(a), explore=a.explore), split, s)
        )
        return game_at(path, (agent, agent), s, first, a, split, False)

    seed = a.seed + (20000 if a.stage == "smoke" else 0)
    config = search(a)
    cnn = other

    def opponent(mode):
        if mode == "phase43_micro":
            # Keep the current Macro and search budget. Change only the Micro.
            hybrid = torch.nn.Module()
            hybrid.macro, hybrid.actor, hybrid.breaker = (
                net.macro,
                other.actor,
                net.breaker,
            )
            return RouteAgent(hybrid, config, split)
        if mode == "phase43":
            return RouteAgent(other, config, split)
        if mode == "greedy":
            return Greedy(net)
        if mode == "chen":
            return chen_agent(a, cnn, net.breaker, seed)
        if mode == "pickpocket":
            return PickPocket(
                net.breaker,
                a.max_rails,
                seed,
                samples=a.pp_samples,
                breadth=a.pp_breadth,
                replies=a.pp_replies,
            )
        varied = dict(
            direct=dict(max_rails=0),
            uniform=dict(uniform=True),
            unguarded=dict(guard=False),
            assisted=dict(assist=True),
        )
        return RouteAgent(net, replace(config, **varied[mode]), split)

    main, base = RouteAgent(net, config, split), opponent(mode)
    agents = (base, main) if player else (main, base)
    return game_at(path, agents, s, first, a, split, True)


def init_worker(a, payload, split):
    # Spawned CPU processes never share a live native table or CUDA tensors.
    global _worker_state
    torch.set_num_threads(1)
    net, other = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    if net["kind"] == CHEN_VERSION:
        from src.micro.actor import GaussianActor

        model, aux = ChenCNN(), GaussianActor(108, 5, net["breaker_width"])
        model.load_state_dict(net["weights"])
        aux.load_state_dict(other)
    else:
        if net["kind"] == VERSION:
            model = Model.unpack(net)
        else:
            from src.game.route_v4.refinement import RefinedModel

            model = RefinedModel.unpack(net)
        aux = None
        if other is not None and other.get("kind") == VERSION:
            aux = Model.unpack(other)
        elif other is not None:
            aux = ChenCNN()
            aux.load_state_dict(other)
    _worker_state = a, model.eval(), aux.eval() if aux is not None else None, split


def cache_job(job):
    play_job(*_worker_state, job)
    return job[0]


def games(a, net, other, split, jobs):
    """Accumulate the same replay in seed order. Only file paths cross the result queue."""
    if a.workers == 1:
        for job in jobs:
            yield play_job(a, net, other, split, job)
        return
    pending = [job for job in jobs if not job[0].exists()]
    if pending:
        buffer = io.BytesIO()
        pack = (
            dict(
                kind=CHEN_VERSION,
                weights=net.state_dict(),
                breaker_width=other.fc1.out_features,
            )
            if isinstance(net, ChenCNN)
            else net.pack()
        )
        opponent = (
            other.pack()
            if isinstance(other, Model)
            else (other.state_dict() if other is not None else None)
        )
        torch.save((pack, opponent), buffer)
        with ProcessPoolExecutor(
            max_workers=min(a.workers, len(pending)),
            mp_context=multiprocessing.get_context("spawn"),
            initializer=init_worker,
            initargs=(a, buffer.getvalue(), split),
        ) as executor:
            for path in executor.map(cache_job, pending):
                if not path.is_file():
                    raise RuntimeError("Worker did not persist match")
    for path, s, first, mode, _ in jobs:
        yield game_at(path, None, s, first, a, split, mode is not None)


def training(a, kind, split, identity):
    folder = a.out / kind
    folder.mkdir(exist_ok=True)
    is_chen = kind == "chen"
    first = a.seed + (10000 if a.stage == "smoke" and is_chen else 0)
    stride = 2 * a.race_to
    meta = dict(
        split=identity["files"]["split"],
        micro=identity["files"]["micro"],
        seed_range=[first, first + a.matches * stride * a.rounds],
        smoke=a.stage == "smoke",
        rules="alternate-wpa",
        race_to=a.race_to,
        max_rails=a.max_rails,
    )
    torch.manual_seed(first)
    breaker = None
    if is_chen:
        breaker = NineBallMicroSACAgent(a.micro, device=a.device).frozen_break_actor
        if breaker is None:
            raise ValueError("Missing shared break actor")
        net = ChenCNN().to(a.device)
        opts = dict(chen=torch.optim.Adam(net.parameters(), lr=1.0e-4))
    else:
        net = Model.transfer(a.micro, a.policy, a.value, a.width, a.blocks).to(a.device)
        trainer = Trainer(net)
        opts = trainer.opts
        dev = cases(a, folder / "dev", net, partition(a.split, "dev"))
        if not (folder / "initial_dev.json").exists():
            write_experiment_json(folder / "initial_dev.json", audit(net, dev))
    for index in range(a.rounds):
        root = folder / f"round_{index:03d}"
        checkpoint = root / "model.pt"
        if checkpoint.exists():
            pack = load(checkpoint)
            if pack["meta"] != meta or pack["round"] != index:
                raise ValueError("Interrupted round checkpoint mismatch")
            net.load_state_dict(pack["weights"])
            for k, o in opts.items():
                o.load_state_dict(pack["optimizers"][k])
            continue
        start = first + index * a.matches * stride
        torch.manual_seed(start)
        replay = Replay(start, a.capacity)
        completed, shots, examples_count = 0, 0, 0
        jobs = []
        for match in range(a.matches):
            seed = start + match * stride
            jobs.append((root / f"train_{seed}.json.gz", seed, match % 2, None, 0))
        for data in games(a, net, breaker, split, jobs):
            completed += int(data["match_finished"])
            shots += data["shots"]
            if is_chen:
                for row in data["trajectory"]:
                    trace = row["chosen_action"].get("macro_search") or {}
                    if trace.get("chen_version") == CHEN_VERSION:
                        replay.add("chen", trace)
            else:
                for key, v in examples(data):
                    replay.add(key, v)
            examples_count = sum(replay.seen.values())
        if not completed or not examples_count:
            raise RuntimeError(
                "No completed matches or training examples. Inspect match files"
            )
        if a.stage == "smoke" and completed != a.matches:
            raise RuntimeError("Unfinished self-play during smoke. Inspect game files")
        torch.manual_seed(start + a.matches * stride - 1)
        net.train()
        if not is_chen and index == 0:
            for _ in range(a.warmup):
                trainer.micro(replay.sample(a.batch), warmup=True)
        history = []
        for i in range(a.updates):
            if is_chen:
                metrics = train_batch(net, opts["chen"], replay.sample(a.batch))
            else:
                metrics = trainer.macro(replay.sample(a.batch, macro=True))
                metrics.update(trainer.micro(replay.sample(a.batch)))
            if i == 0 or i == a.updates - 1 or (i + 1) % 100 == 0:
                history.append(dict(step=i + 1, **metrics))
                print(kind, index, history[-1], flush=True)
        summary = dict(
            kind=kind,
            round=index,
            completed=completed,
            matches=a.matches,
            shots=shots,
            seen={str(k): v for k, v in replay.seen.items()},
            history=history,
        )
        pack = (
            dict(kind=CHEN_VERSION, weights=net.state_dict()) if is_chen else net.pack()
        )
        pack.update(
            meta=meta,
            round=index,
            optimizers={k: o.state_dict() for k, o in opts.items()},
        )
        if not is_chen:
            summary["dev"] = audit(net, dev)
        write_experiment_json(root / "summary.json", summary, replace=True)
        save(checkpoint, pack)
    return checkpoint


def check_eval(a, pack, expected, split, seed):
    if pack.get("kind") != expected:
        raise ValueError("Prediction checkpoint type mismatch")
    meta = pack["meta"]
    if (
        meta["split"] != split.sha256
        or meta["race_to"] != a.race_to
        or meta["max_rails"] != a.max_rails
        or meta["smoke"] != (a.stage == "smoke")
    ):
        raise ValueError("Train/evaluation settings inconsistent")
    lo, hi = meta["seed_range"]
    if seed < hi and lo < seed + 2 * a.race_to * a.pairs:
        raise ValueError("Evaluation overlaps training seeds")


def evaluate(a, split, proposal, chen):
    seed = a.seed + (20000 if a.stage == "smoke" else 0)
    pack = load(proposal)
    check_eval(a, pack, VERSION, split, seed)
    net = Model.unpack(pack, a.device)
    cnn = None
    if "chen" in a.modes:
        ref = load(chen)
        check_eval(a, ref, CHEN_VERSION, split, seed)
        if ref["meta"]["micro"] != pack["meta"]["micro"]:
            raise ValueError("Inconsistent frozen break checkpoint")
        cnn = ChenCNN().to(a.device)
        cnn.load_state_dict(ref["weights"])

    return comparisons(a, split, net, cnn, seed)


def comparisons(a, split, net, cnn, seed):
    jobs = []
    for mode in a.modes:
        root = a.out / "evaluation" / mode
        for index in range(a.pairs):
            s = seed + index * 2 * a.race_to
            player = index % 2
            for first in (player, 1 - player):
                jobs.append((root / f"{s}_{first}.json.gz", s, first, mode, player))
    results = games(a, net, cnn, split, jobs)
    summary = {}
    for mode in a.modes:
        root = a.out / "evaluation" / mode

        def pairs():
            for index in range(a.pairs):
                yield [(next(results), index % 2) for _ in range(2)]

        summary[mode] = summarize(pairs())
        write_experiment_json(root / "summary.json", summary[mode], replace=True)
    # Exhaust the iterator to join the optional worker processes.
    if next(results, None) is not None:
        raise RuntimeError("Unexpected extra evaluation result")
    return summary


def main(argv=None):
    a = parse_args(argv)
    search(a)
    prefix = Path(__file__).resolve().parents[1]
    sources = [
        prefix / "cpp_simulator.cpp",
        *sorted((prefix / "src").rglob("*.py")),
        *sorted((prefix / "scripts").rglob("*.py")),
    ]
    import hashlib

    identity = dict(
        settings={
            k: str(v) if isinstance(v, Path) else v
            for k, v in vars(a).items()
            if k != "resume"
        },
        files={},
        source=hashlib.sha256("".join(digest(f) for f in sources).encode()).hexdigest(),
    )
    required = ["split"]
    if a.stage == "evaluate":
        required += ["proposal"] + (["chen"] if "chen" in a.modes else [])
    else:
        required += ["micro"] + ([] if a.stage == "chen" else ["policy", "value"])
    identity["files"] = {k: digest(getattr(a, k)) for k in required}
    split = partition(a.split, a.partition)
    if a.resume:
        if not a.out.is_dir():
            raise ValueError("Missing run")
    else:
        a.out.mkdir(exist_ok=False, parents=True)
    with lock_run(a.out):
        manifest = a.out / "manifest.json"
        if a.resume:
            if json.loads(manifest.read_text()) != identity:
                raise ValueError("Resume arguments, revision or inputs differ")
        else:
            write_experiment_json(manifest, identity)
        proposal, chen = a.proposal, a.chen
        if a.stage in ("proposal", "smoke"):
            proposal = training(a, "proposal", split, identity)
        if a.stage in ("chen", "smoke"):
            chen = training(a, "chen", split, identity)
        summary = dict(
            status="completed",
            proposal=str(proposal) if proposal else None,
            chen=str(chen) if chen else None,
            partition=a.partition,
        )
        if a.stage in ("evaluate", "smoke"):
            summary["comparisons"] = evaluate(a, split, proposal, chen)
            if any(
                r["counts"].get("incomplete_pairs")
                for r in summary["comparisons"].values()
            ):
                summary["status"] = "incomplete_pairs"
        write_experiment_json(a.out / "summary.json", summary, replace=True)
        print("Saved", a.out / "summary.json", flush=True)
        if a.stage == "smoke" and summary["status"] != "completed":
            raise RuntimeError("Smoke requires every pair to finish")
        return summary


if __name__ == "__main__":
    main()
