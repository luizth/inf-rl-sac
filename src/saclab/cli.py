"""saclab train | collect | ablation | baseline | finetune | plot"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from saclab.method.presets import PROFILES


def _parse_overrides(items: list[str]) -> dict:
    out = {}
    for item in items or []:
        key, value = item.split("=", 1)
        try:
            out[key] = json.loads(value)
        except json.JSONDecodeError:
            out[key] = value
    return out


def cmd_train(args: argparse.Namespace) -> None:
    from saclab.method.presets import make_run_config
    from saclab.training.factory import build_trainer

    cfg = make_run_config(
        args.env, args.variant, args.seed, args.profile, _parse_overrides(args.set)
    )
    out = Path(args.root) / args.name / args.variant / f"seed_{args.seed}"
    summary = build_trainer(cfg, out_dir=out, verbose=True).train()
    print(json.dumps(summary.__dict__, indent=2, default=str))


def cmd_collect(args: argparse.Namespace) -> None:
    from saclab.data.datasets import dataset_stats, load_or_collect
    from saclab.envs.registry import get_spec

    spec = get_spec(args.env)
    phases = list(range(spec.curriculum.n_phases)) + [None] if spec.curriculum else [None]
    n = args.episodes or spec.defaults["offline_episodes"]
    for phase in phases:
        buf = load_or_collect(spec, phase, n)
        print(f"{spec.key} phase={phase}: {len(buf)} transições {dataset_stats(spec, phase, n)}")


def cmd_ablation(args: argparse.Namespace) -> None:
    from saclab.experiments.runner import run_experiment
    from saclab.experiments.spec import PAPER_ABLATION, ExperimentSpec

    variants = PAPER_ABLATION if args.variants == ["paper"] else tuple(args.variants)
    spec = ExperimentSpec(
        name=args.name or f"{args.env}_ablation",
        env_key=args.env,
        variants=variants,
        seeds=tuple(args.seeds),
        profile=args.profile,
        overrides=_parse_overrides(args.set),
    )
    run_experiment(spec, workers=args.workers, root=args.root)


def cmd_baseline(args: argparse.Namespace) -> None:
    from saclab.experiments.baselines import get_baseline

    fn = get_baseline(args.lib)
    profile = PROFILES[args.profile]
    hparams = dict(
        hidden_sizes=profile["hidden_sizes"],
        lr=profile["lr"],
        batch_size=profile["batch_size"],
        gamma=profile.get("gamma", 0.99),
    )
    for seed in args.seeds:
        out = Path(args.root) / args.name / f"{args.lib}_sac" / f"seed_{seed}"
        if (out / "done").exists():
            continue
        fn(args.env, seed, args.steps, out, verbose=True, **hparams)


def _behavior_return(spec) -> float | None:
    """Retorno de π_o na distribuição de avaliação (fase final do currículo), se o dataset existir."""
    from saclab.config import MethodConfig
    from saclab.data.datasets import dataset_stats

    phase = len(spec.curriculum.phases) - 1 if spec.curriculum else None
    episodes = spec.defaults.get("offline_episodes", MethodConfig.offline_episodes)
    return dataset_stats(spec, phase, episodes).get("return_mean")


def cmd_plot(args: argparse.Namespace) -> None:
    from saclab.analysis import (
        load_experiment,
        plot_ablation_panels,
        plot_final_iqm,
        plot_learning_curves,
        save,
        summary_table,
    )
    from saclab.envs.registry import get_spec

    exp = Path(args.experiment)
    groups = load_experiment(exp)
    meta = (
        json.loads((exp / "experiment.json").read_text())
        if (exp / "experiment.json").exists()
        else {}
    )
    spec = get_spec(meta["env_key"]) if "env_key" in meta else None
    threshold = spec.success_threshold if spec else 0.0
    # Fine-tuning avalia num cenário fora do currículo: o retorno de π_o não se aplica.
    reference = _behavior_return(spec) if spec and "base_run" not in meta else None
    out = Path(args.out or exp / "figures")
    curves = plot_learning_curves(groups, title=exp.name, threshold=threshold, reference=reference)
    print(save(curves, out / "curves.png"))
    print(save(plot_final_iqm(groups), out / "final_iqm.png"))
    if "full" in groups and len(groups) > 2:
        print(save(plot_ablation_panels(groups, reference=reference), out / "ablation_panels.png"))
    table = summary_table(groups, threshold)
    (out / "summary.md").write_text(table + "\n")
    print(table)


def cmd_finetune(args: argparse.Namespace) -> None:
    from saclab.experiments.finetune import run_finetune_experiment

    results = run_finetune_experiment(
        args.base_run, args.scenario, tuple(args.seeds), args.steps, args.out, args.workers
    )
    print(json.dumps(results, indent=2))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="saclab")
    sub = parser.add_subparsers(dest="cmd", required=True)

    def common(p, seeds: bool = True):
        p.add_argument("--env", required=True)
        p.add_argument("--root", default="runs")
        p.add_argument("--profile", default="method", choices=list(PROFILES))
        p.add_argument("--set", nargs="*", default=[], help="overrides: train.total_steps=5000")
        if seeds:
            p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])

    p = sub.add_parser("train", help="uma execução")
    common(p, seeds=False)
    p.add_argument("--variant", default="full")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", default="single")
    p.set_defaults(fn=cmd_train)

    p = sub.add_parser("collect", help="coleta datasets offline da política comportamental")
    p.add_argument("--env", required=True)
    p.add_argument("--episodes", type=int)
    p.set_defaults(fn=cmd_collect)

    p = sub.add_parser("ablation", help="variantes × sementes em paralelo")
    common(p)
    p.add_argument("--variants", nargs="+", default=["paper"])
    p.add_argument("--workers", type=int)
    p.add_argument("--name")
    p.set_defaults(fn=cmd_ablation)

    p = sub.add_parser("baseline", help="SAC de biblioteca de referência")
    common(p)
    # Sem LayerNorm: as bibliotecas só expõem o SAC padrão (rede, lr, batch e γ do perfil).
    p.set_defaults(profile="validation")
    p.add_argument("--lib", choices=["sb3", "torchrl"], required=True)
    p.add_argument("--steps", type=int)
    p.add_argument("--name", required=True)
    p.set_defaults(fn=cmd_baseline)

    p = sub.add_parser("finetune", help="E4: fine-tuning RaE a partir de uma execução salva")
    p.add_argument("base_run", help="pasta de execução com agent.pt e buffer.npz")
    p.add_argument("--scenario", default="gale")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--out", default="runs/e4_finetune")
    p.add_argument("--workers", type=int, default=4)
    p.set_defaults(fn=cmd_finetune)

    p = sub.add_parser("plot", help="figuras e tabela de um experimento")
    p.add_argument("experiment")
    p.add_argument("--out")
    p.set_defaults(fn=cmd_plot)

    args = parser.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
