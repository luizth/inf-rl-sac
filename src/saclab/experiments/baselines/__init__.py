"""Adaptadores para SAC de bibliotecas de referência. Importados sob demanda (extra `baselines`)."""

BASELINES = {
    "sb3": "saclab.experiments.baselines.sb3:run_sb3_sac",
    "torchrl": "saclab.experiments.baselines.torchrl:run_torchrl_sac",
}


def get_baseline(name: str):
    import importlib

    module, fn = BASELINES[name].split(":")
    return getattr(importlib.import_module(module), fn)
