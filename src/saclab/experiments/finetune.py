"""E4: fine-tuning com Replay across Experiments num cenário fora do currículo (Seção 3.7, Fig. 4, Tab. 2).

Parte de uma execução principal salva com `train.save_artifacts=true` (agente + buffer D_π0).
Compara amostragem simétrica (paper) com buffer compartilhado e amostragem uniforme (ablação).
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from saclab.config import RunConfig


def _evaluate_on(agent, env_key: str, scenarios, episodes: int, seed: int) -> dict:
    from saclab.envs.registry import get_spec
    from saclab.training.evaluator import evaluate

    spec = get_spec(env_key)
    env = spec.make(scenarios, seed=seed)
    r = evaluate(agent, env, episodes, spec.success_threshold)
    env.close()
    return {"return_mean": r.return_mean, "success_rate": r.success_rate}


def run_finetune_seed(
    base_run: str,
    scenario_name: str,
    strategy: str,
    seed: int,
    total_steps: int,
    root: str,
    eval_episodes: int = 20,
) -> dict:
    import torch

    from saclab.core.agent import SACAgent
    from saclab.data.replay_buffer import ReplayBuffer
    from saclab.envs.registry import LUNAR_SCENARIOS, get_spec
    from saclab.method.fine_tuning import finetune, finetune_config

    torch.set_num_threads(1)
    base_dir = Path(base_run)
    base_cfg = RunConfig.from_dict(json.loads((base_dir / "config.json").read_text()))
    spec = get_spec(base_cfg.env_key)
    scenario = LUNAR_SCENARIOS[scenario_name]
    previous = ReplayBuffer.load(base_dir / "buffer.npz", seed=seed)

    cfg = finetune_config(base_cfg, total_steps=total_steps, seed=seed)
    out = Path(root) / strategy / f"seed_{seed}"
    result = finetune(previous, cfg, scenario, symmetric=strategy == "symmetric", out_dir=out)

    base_agent = SACAgent(
        previous.obs_dim, previous.act_dim, base_cfg.sac, device=base_cfg.train.device
    )
    base_agent.load_state_dict(torch.load(base_dir / "agent.pt"))
    final_phase = spec.scenarios
    return {
        "strategy": strategy,
        "seed": seed,
        "base_on_failed": _evaluate_on(base_agent, spec.key, [scenario], eval_episodes, 999),
        "base_on_final_phase": _evaluate_on(base_agent, spec.key, final_phase, eval_episodes, 999),
        "tuned_on_failed": _evaluate_on(result.agent, spec.key, [scenario], eval_episodes, 999),
        "tuned_on_final_phase": _evaluate_on(
            result.agent, spec.key, final_phase, eval_episodes, 999
        ),
    }


def run_finetune_experiment(
    base_run: str | Path,
    scenario: str = "storm",
    seeds: tuple[int, ...] = (0, 1, 2),
    total_steps: int = 30_000,
    root: str | Path = "runs/e4_finetune",
    workers: int = 4,
) -> list[dict]:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    (root / "experiment.json").write_text(
        json.dumps(
            {
                "name": root.name,
                "env_key": "lunarlander",
                "variants": ["symmetric", "shared"],
                "seeds": list(seeds),
                "base_run": str(base_run),
                "scenario": scenario,
                "total_steps": total_steps,
            },
            indent=2,
        )
    )
    jobs = [(s, strategy) for s in seeds for strategy in ("symmetric", "shared")]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(
                run_finetune_seed, str(base_run), scenario, strategy, s, total_steps, str(root)
            )
            for s, strategy in jobs
        ]
        results = [f.result() for f in futures]
    (root / "cross_eval.json").write_text(json.dumps(results, indent=2))
    return results
