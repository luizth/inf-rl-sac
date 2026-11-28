"""Fila de treinos do grupo, em `docs/fila-treinos.json`.

Feito para ser usado por agentes. O protocolo completo está em `docs/plano-treinos.md`.

    uv run python scripts/fila_treinos.py listar
    uv run python scripts/fila_treinos.py proxima
    uv run python scripts/fila_treinos.py pegar <id> --quem "<nome>" --maquina "<descrição>"
    uv run python scripts/fila_treinos.py comando <id> [--workers N] [--pouca-ram]
    uv run python scripts/fila_treinos.py progresso <id>
    uv run python scripts/fila_treinos.py concluir <id>
    uv run python scripts/fila_treinos.py liberar <id>
    uv run python scripts/fila_treinos.py estatisticas <pasta_docs>

Só usa a biblioteca padrão e o numpy, que já é dependência do projeto.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
FILA = RAIZ / "docs" / "fila-treinos.json"
RUNS = RAIZ / "runs"
PASSOS = 300_000
JANELA_FINAL = (270_000, 300_000)


def carregar() -> dict:
    return json.loads(FILA.read_text(encoding="utf-8"))


def salvar(fila: dict) -> None:
    FILA.write_text(json.dumps(fila, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def achar(fila: dict, ident: str) -> dict:
    for r in fila["rodadas"]:
        if r["id"] == ident:
            return r
    sys.exit(f"rodada '{ident}' não existe na fila")


def hoje() -> str:
    return dt.date.today().isoformat()


def pasta_execucao(r: dict, semente: int) -> Path:
    return RUNS / r["experimento"] / r["variante"] / f"seed_{semente}"


def nome_arquivo(variante: str) -> str:
    return "eval_por_semente_" + variante.replace("+", "_mais_") + ".csv"


def avaliacoes(arquivo: Path) -> dict[int, float]:
    """Média de `return_mean` por `env_step` (retomadas podem repetir linhas)."""
    soma: dict[int, list[float]] = {}
    with arquivo.open(encoding="utf-8") as f:
        for linha in csv.DictReader(f):
            soma.setdefault(int(float(linha["env_step"])), []).append(float(linha["return_mean"]))
    return {passo: float(np.mean(v)) for passo, v in sorted(soma.items())}


def escore_final(curva: dict[int, float]) -> float:
    a, b = JANELA_FINAL
    valores = [v for passo, v in curva.items() if a <= passo <= b]
    return float(np.mean(valores)) if valores else float("nan")


def _betacf(a: float, b: float, x: float) -> float:
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        for aa in (m * (b - m) * x / ((qam + m2) * (a + m2)), -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))):
            d = 1.0 + aa * d
            d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
            c = 1.0 + aa / c
            c = c if abs(c) > 1e-300 else 1e-300
            h *= d * c
        if abs(d * c - 1.0) < 3e-14:
            break
    return h


def _beta_regularizada(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def welch(x: list[float], y: list[float]) -> float:
    """p bilateral do teste t de Welch (variância amostral, como no scipy)."""
    if len(x) < 2 or len(y) < 2:
        return float("nan")
    vx, vy = np.var(x, ddof=1) / len(x), np.var(y, ddof=1) / len(y)
    if vx + vy == 0:
        return float("nan")
    t = (np.mean(x) - np.mean(y)) / math.sqrt(vx + vy)
    gl = (vx + vy) ** 2 / (vx**2 / (len(x) - 1) + vy**2 / (len(y) - 1))
    return _beta_regularizada(gl / 2.0, 0.5, gl / (gl + t * t))


def cmd_listar(fila: dict, _args) -> None:
    for r in sorted(fila["rodadas"], key=lambda r: (r["prioridade"], r["id"])):
        quem = f" | {r['quem']} ({r['maquina']})" if r["quem"] else ""
        print(f"[{r['prioridade']}] {r['id']:<22} {r['situacao']:<10} {r['tarefa']} {r['variante']} "
              f"sementes {r['sementes']}{quem}")
    for f in fila.get("fora_da_fila", []):
        print(f"[-] {f['tarefa']} | {f['quem']} | {f['nota']}")


def cmd_proxima(fila: dict, _args) -> None:
    livres = sorted((r for r in fila["rodadas"] if r["situacao"] == "livre"), key=lambda r: r["prioridade"])
    if not livres:
        print("nenhuma rodada livre")
        return
    r = livres[0]
    print(json.dumps(r, ensure_ascii=False, indent=2))


def cmd_pegar(fila: dict, args) -> None:
    r = achar(fila, args.id)
    if r["situacao"] != "livre":
        sys.exit(f"'{r['id']}' não está livre: {r['situacao']} por {r['quem']}")
    r.update(situacao="rodando", quem=args.quem, maquina=args.maquina, inicio=hoje(), atualizado=hoje())
    salvar(fila)
    print(f"'{r['id']}' reservada para {args.quem}. Faça commit e push de docs/fila-treinos.json agora.")


def cmd_comando(fila: dict, args) -> None:
    r = achar(fila, args.id)
    workers = min(args.workers or len(r["sementes"]), len(r["sementes"]))
    sets = [f"train.total_steps={PASSOS}", "train.checkpoint_every=5000"]
    if args.pouca_ram:
        sets.append(f"train.buffer_size={PASSOS}")
    sementes = " ".join(str(s) for s in r["sementes"])
    print("HF_HUB_DISABLE_XET=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run saclab ablation "
          f"--env {r['tarefa']} --name {r['experimento']} --variants '{r['variante']}' --profile table3 "
          f"--seeds {sementes} --workers {workers} --root runs --set {' '.join(sets)}")


def cmd_progresso(fila: dict, args) -> None:
    r = achar(fila, args.id)
    prog = {}
    for s in r["sementes"]:
        pasta = pasta_execucao(r, s)
        if (pasta / "done").exists():
            prog[f"seed_{s}"] = "concluída"
        elif (pasta / "eval.csv").exists():
            curva = avaliacoes(pasta / "eval.csv")
            prog[f"seed_{s}"] = max(curva) if curva else 0
        else:
            prog[f"seed_{s}"] = 0
    r.update(progresso=prog, atualizado=hoje())
    salvar(fila)
    print(json.dumps(prog, ensure_ascii=False))


def cmd_concluir(fila: dict, args) -> None:
    r = achar(fila, args.id)
    faltando = [s for s in r["sementes"] if not (pasta_execucao(r, s) / "done").exists()]
    if faltando:
        sys.exit(f"sementes sem 'done' em runs/{r['experimento']}/{r['variante']}: {faltando}")
    destino = RAIZ / r["pasta_docs"] / nome_arquivo(r["variante"])
    destino.parent.mkdir(parents=True, exist_ok=True)
    tabela: dict[str, dict[int, float]] = {}
    if destino.exists():
        with destino.open(encoding="utf-8") as f:
            for linha in csv.DictReader(f):
                passo = int(float(linha["env_step"]))
                for col, v in linha.items():
                    if col != "env_step" and v != "":
                        tabela.setdefault(col, {})[passo] = float(v)
    for s in r["sementes"]:
        tabela[f"seed_{s}"] = avaliacoes(pasta_execucao(r, s) / "eval.csv")
    colunas = sorted(tabela, key=lambda c: int(c.split("_")[1]))
    passos = sorted({p for c in colunas for p in tabela[c]})
    with destino.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["env_step", *colunas])
        for p in passos:
            w.writerow([p, *[f"{tabela[c][p]:.2f}" if p in tabela[c] else "" for c in colunas]])
    r.update(situacao="concluido", atualizado=hoje(), progresso={f"seed_{s}": "concluída" for s in r["sementes"]})
    salvar(fila)
    print(f"gravado {destino.relative_to(RAIZ)}")
    estatisticas(RAIZ / r["pasta_docs"])


def estatisticas(pasta: Path) -> None:
    """Escore final por semente e Welch entre todas as variantes de `pasta`."""
    finais: dict[str, list[float]] = {}
    for arq in sorted(pasta.glob("eval_por_semente_*.csv")):
        variante = arq.stem.removeprefix("eval_por_semente_").replace("_mais_", "+")
        colunas: dict[str, dict[int, float]] = {}
        with arq.open(encoding="utf-8") as f:
            for linha in csv.DictReader(f):
                for col, v in linha.items():
                    if col != "env_step" and v != "":
                        colunas.setdefault(col, {})[int(float(linha["env_step"]))] = float(v)
        finais[variante] = [escore_final(colunas[c]) for c in sorted(colunas, key=lambda c: int(c.split("_")[1]))]
    print(f"\nEscore final ({JANELA_FINAL[0] // 1000}k–{JANELA_FINAL[1] // 1000}k) em {pasta.relative_to(RAIZ)}:")
    for v, xs in finais.items():
        print(f"  {v:<20} n={len(xs)}  {np.mean(xs):.1f} ± {np.std(xs):.1f} (dp populacional)  por semente: "
              + ", ".join(f"{x:.0f}" for x in xs))
    nomes = list(finais)
    print("Welch (p):")
    for i, a in enumerate(nomes):
        for b in nomes[i + 1:]:
            print(f"  {a} × {b}: {welch(finais[a], finais[b]):.3f}")


def cmd_estatisticas(_fila: dict, args) -> None:
    estatisticas(RAIZ / args.pasta)


def cmd_liberar(fila: dict, args) -> None:
    r = achar(fila, args.id)
    r.update(situacao="livre", quem="", maquina="", inicio="", atualizado=hoje())
    salvar(fila)
    print(f"'{r['id']}' liberada. Faça commit e push de docs/fila-treinos.json.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("listar").set_defaults(f=cmd_listar)
    sub.add_parser("proxima").set_defaults(f=cmd_proxima)
    q = sub.add_parser("pegar")
    q.add_argument("id")
    q.add_argument("--quem", required=True)
    q.add_argument("--maquina", required=True)
    q.set_defaults(f=cmd_pegar)
    q = sub.add_parser("comando")
    q.add_argument("id")
    q.add_argument("--workers", type=int)
    q.add_argument("--pouca-ram", action="store_true")
    q.set_defaults(f=cmd_comando)
    for nome, f in (("progresso", cmd_progresso), ("concluir", cmd_concluir), ("liberar", cmd_liberar)):
        q = sub.add_parser(nome)
        q.add_argument("id")
        q.set_defaults(f=f)
    q = sub.add_parser("estatisticas")
    q.add_argument("pasta")
    q.set_defaults(f=cmd_estatisticas)
    args = p.parse_args()
    args.f(carregar(), args)


if __name__ == "__main__":
    main()
