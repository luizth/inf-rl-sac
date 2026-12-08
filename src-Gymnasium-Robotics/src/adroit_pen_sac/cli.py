from __future__ import annotations

import argparse
import json
import math
from multiprocessing import freeze_support

from adroit_pen_sac.config import (
    DEFAULT_TOTAL_STEPS,
    DEFAULT_VARIANTS,
    VARIANTS,
    make_run_config,
)
from adroit_pen_sac.env import make_pen_env
from adroit_pen_sac.trainer import build_trainer, load_offline_buffer


def _validate_env() -> None:
    env = make_pen_env()
    try:
        observation, _ = env.reset(seed=123)
        if not env.observation_space.contains(observation):
            raise RuntimeError("reset retornou observação fora do observation_space")
        if observation.shape != (45,):
            raise RuntimeError(f"dimensão de observação inesperada: {observation.shape}")
        if env.action_space.shape != (24,):
            raise RuntimeError(f"dimensão de ação inesperada: {env.action_space.shape}")
        if env.spec.max_episode_steps != 200:
            raise RuntimeError(f"limite de episódio inesperado: {env.spec.max_episode_steps}")
        observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
        if not env.observation_space.contains(observation):
            raise RuntimeError("step retornou observação fora do observation_space")
        if not math.isfinite(float(reward)):
            raise RuntimeError("step retornou reward não finito")
        if terminated and truncated:
            raise RuntimeError("step não pode retornar terminated e truncated ao mesmo tempo")
        if "success" not in info or "episode_success" not in info:
            raise RuntimeError("info do Adroit Pen precisa informar sucesso")
    finally:
        env.close()
    print("AdroitHandPen-v1 validado: observação 45D, ação 24D, limite 200 e sucesso disponível.")


def main() -> None:
    parser = argparse.ArgumentParser(prog="adroit-pen")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("validate-env", help="valida reset, step e espaços do Adroit Pen")

    train_parser = subparsers.add_parser("train", help="treina uma variante SAC")
    train_parser.add_argument("--variant", choices=VARIANTS, required=True)
    train_parser.add_argument("--steps", type=int, default=DEFAULT_TOTAL_STEPS)
    train_parser.add_argument("--seed", type=int, default=0)
    train_parser.add_argument("--offline-dataset")
    train_parser.add_argument("--out", default="runs/adroit_pen")

    compare_parser = subparsers.add_parser(
        "compare", help="executa variantes SAC em múltiplas sementes e gera o relatório"
    )
    compare_parser.add_argument(
        "--variants", nargs="+", choices=VARIANTS, default=list(DEFAULT_VARIANTS)
    )
    compare_parser.add_argument("--steps", type=int, default=300_000)
    compare_parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    compare_parser.add_argument("--offline-dataset", default="datasets/adroit_pen_cloned.npz")
    compare_parser.add_argument(
        "--dataset-metadata",
        default="datasets/minari/D4RL/pen/cloned-v2/data/metadata.json",
    )
    compare_parser.add_argument("--dataset-id", default="D4RL/pen/cloned-v2")
    compare_parser.add_argument("--name", default="adroit_pen_300k_3seeds")
    compare_parser.add_argument("--out", default="runs/adroit_pen_300k_3seeds")
    compare_parser.add_argument("--report", default="reports/adroit_pen_300k_3seeds")
    compare_parser.add_argument("--workers", type=int, default=3)

    args = parser.parse_args()
    if args.command == "validate-env":
        _validate_env()
        return
    if args.command == "compare":
        from adroit_pen_sac.experiment import run_comparison

        report_path = run_comparison(
            name=args.name,
            total_steps=args.steps,
            seeds=tuple(args.seeds),
            offline_dataset=args.offline_dataset,
            dataset_metadata=args.dataset_metadata,
            dataset_id=args.dataset_id,
            out_dir=args.out,
            report_dir=args.report,
            workers=args.workers,
            variants=tuple(args.variants),
        )
        print(f"Relatório gerado em: {report_path}")
        return

    cfg = make_run_config(args.variant, seed=args.seed, total_steps=args.steps)
    offline_buffer = (
        load_offline_buffer(args.offline_dataset) if args.offline_dataset is not None else None
    )
    summary = build_trainer(
        cfg,
        out_dir=f"{args.out}/{args.variant}/seed_{args.seed}",
        verbose=True,
        offline_buffer=offline_buffer,
    ).train()
    print(json.dumps(summary.__dict__, indent=2))


if __name__ == "__main__":
    freeze_support()
    main()
