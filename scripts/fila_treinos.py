"""Treinos pendentes do grupo: lista em `docs/fila-treinos.json`, guia em `docs/guia-treinos.md`.

    uv run python scripts/fila_treinos.py listar [--sem-fetch]
    uv run python scripts/fila_treinos.py proxima [--sem-fetch]
    uv run python scripts/fila_treinos.py pegar <id> --quem "<nome>" --maquina "<descrição>"
    uv run python scripts/fila_treinos.py comando <id> [--workers N] [--pouca-ram]
    uv run python scripts/fila_treinos.py progresso <id>
    uv run python scripts/fila_treinos.py entregar <id>
    uv run python scripts/fila_treinos.py juntar <pasta_docs>
    uv run python scripts/fila_treinos.py estatisticas <pasta_docs>

O estado de cada rodada não é editado à mão; sai do que existe no repositório:

    feita   todas as sementes têm <pasta_docs>/sementes/<variante>/seed_<n>/eval.csv
    pegada  existe a nota <pasta_docs>/rodadas/<id>.json no checkout ou no branch origin/treino/<id>
    livre   nenhum dos dois

Só usa a biblioteca padrão e o numpy, que já é dependência do projeto.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
FILA = RAIZ / "docs" / "fila-treinos.json"
RUNS = RAIZ / "runs"
PASSOS = 300_000
JANELA_FINAL = (270_000, 300_000)
PREFIXO_BRANCH = "treino/"


# --- git ------------------------------------------------------------------------------------


def git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=RAIZ, capture_output=True, text=True, encoding="utf-8")


def branches_de_treino(fetch: bool) -> set[str]:
    """Ids com branch `origin/treino/<id>`. Com `fetch`, atualiza só esses branches antes."""
    if fetch:
        r = git("fetch", "--prune", "origin", f"+refs/heads/{PREFIXO_BRANCH}*:refs/remotes/origin/{PREFIXO_BRANCH}*")
        if r.returncode != 0:
            print(f"aviso: git fetch falhou, usando o que já está local ({r.stderr.strip()})", file=sys.stderr)
    r = git("for-each-ref", "--format=%(refname:short)", f"refs/remotes/origin/{PREFIXO_BRANCH}")
    return {linha.removeprefix(f"origin/{PREFIXO_BRANCH}") for linha in r.stdout.split()}


def branch_atual() -> str:
    return git("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()


# --- fila e notas ---------------------------------------------------------------------------


def carregar() -> dict:
    return json.loads(FILA.read_text(encoding="utf-8"))


def achar(fila: dict, ident: str) -> dict:
    for r in fila["rodadas"]:
        if r["id"] == ident:
            return r
    sys.exit(f"rodada '{ident}' não existe em {FILA.relative_to(RAIZ).as_posix()}")


def hoje() -> str:
    return dt.date.today().isoformat()


def caminho_nota(r: dict) -> Path:
    return RAIZ / r["pasta_docs"] / "rodadas" / f"{r['id']}.json"


def ler_nota(r: dict, branches: set[str]) -> dict | None:
    local = caminho_nota(r)
    if local.exists():
        return json.loads(local.read_text(encoding="utf-8"))
    if r["id"] in branches:
        rel = local.relative_to(RAIZ).as_posix()
        mostrado = git("show", f"origin/{PREFIXO_BRANCH}{r['id']}:{rel}")
        if mostrado.returncode == 0:
            return json.loads(mostrado.stdout)
        return {"quem": "?", "maquina": "?", "observacoes": "branch existe, mas sem nota"}
    return None


def salvar_nota(r: dict, nota: dict) -> Path:
    destino = caminho_nota(r)
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps(nota, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return destino


def pasta_semente_entregue(r: dict, semente: int) -> Path:
    return RAIZ / r["pasta_docs"] / "sementes" / r["variante"] / f"seed_{semente}"


def pasta_execucao(r: dict, semente: int) -> Path:
    return RUNS / r["experimento"] / r["variante"] / f"seed_{semente}"


def situacao(r: dict, branches: set[str]) -> tuple[str, dict | None]:
    if all((pasta_semente_entregue(r, s) / "eval.csv").exists() for s in r["sementes"]):
        return "feita", None
    nota = ler_nota(r, branches)
    return ("pegada", nota) if nota else ("livre", None)


# --- avaliações e estatística ---------------------------------------------------------------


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


def ler_largo(arq: Path) -> dict[str, dict[int, float]]:
    colunas: dict[str, dict[int, float]] = {}
    with arq.open(encoding="utf-8") as f:
        for linha in csv.DictReader(f):
            for col, v in linha.items():
                if col != "env_step" and v != "":
                    colunas.setdefault(col, {})[int(float(linha["env_step"]))] = float(v)
    return colunas


def ordem_sementes(colunas) -> list[str]:
    return sorted(colunas, key=lambda c: int(c.split("_")[1]))


def estatisticas(pasta: Path) -> None:
    """Escore final por semente e Welch entre todas as variantes de `pasta`."""
    finais: dict[str, list[float]] = {}
    for arq in sorted(pasta.glob("eval_por_semente_*.csv")):
        variante = arq.stem.removeprefix("eval_por_semente_").replace("_mais_", "+")
        colunas = ler_largo(arq)
        finais[variante] = [escore_final(colunas[c]) for c in ordem_sementes(colunas)]
    print(f"\nEscore final ({JANELA_FINAL[0] // 1000}k–{JANELA_FINAL[1] // 1000}k) em {pasta.relative_to(RAIZ).as_posix()}:")
    for v, xs in finais.items():
        print(f"  {v:<20} n={len(xs)}  {np.mean(xs):.1f} ± {np.std(xs):.1f} (dp populacional)  por semente: "
              + ", ".join(f"{x:.0f}" for x in xs))
    nomes = list(finais)
    print("Welch (p):")
    for i, a in enumerate(nomes):
        for b in nomes[i + 1:]:
            print(f"  {a} × {b}: {welch(finais[a], finais[b]):.3f}")


# --- subcomandos ----------------------------------------------------------------------------


def cmd_listar(fila: dict, args) -> None:
    branches = branches_de_treino(fetch=not args.sem_fetch)
    for r in sorted(fila["rodadas"], key=lambda r: (r["prioridade"], r["id"])):
        estado, nota = situacao(r, branches)
        extra = ""
        if nota:
            extra = (f" | {nota.get('quem', '?')} ({nota.get('maquina', '?')}), "
                     f"atualizado {nota.get('atualizado', '?')}, progresso {nota.get('progresso', {})}")
        print(f"[{r['prioridade']}] {r['id']:<20} {estado:<7} {r['tarefa']} {r['variante']} "
              f"sementes {r['sementes']} ({r['tempo_estimado']}){extra}")


def cmd_proxima(fila: dict, args) -> None:
    branches = branches_de_treino(fetch=not args.sem_fetch)
    livres = [r for r in sorted(fila["rodadas"], key=lambda r: r["prioridade"]) if situacao(r, branches)[0] == "livre"]
    print(json.dumps(livres[0], ensure_ascii=False, indent=2) if livres else "nenhuma rodada livre")


def cmd_pegar(fila: dict, args) -> None:
    r = achar(fila, args.id)
    estado, nota = situacao(r, branches_de_treino(fetch=True))
    if estado != "livre":
        sys.exit(f"'{r['id']}' está {estado}" + (f" por {nota.get('quem', '?')}" if nota else ""))
    esperado = PREFIXO_BRANCH + r["id"]
    if branch_atual() != esperado:
        sys.exit(f"crie o branch da rodada antes: git switch -c {esperado} origin/main")
    nota = dict(id=r["id"], quem=args.quem, maquina=args.maquina, inicio=hoje(), atualizado=hoje(),
                progresso={f"seed_{s}": 0 for s in r["sementes"]}, desvios=[], observacoes="")
    rel = salvar_nota(r, nota).relative_to(RAIZ).as_posix()
    print(f"nota gravada em {rel}. Para valer a reserva:\n"
          f"  git add {rel}\n  git commit -m \"treino: pega {r['id']}\"\n  git push -u origin {esperado}\n"
          "Se o push for recusado, outra pessoa pegou antes: volte ao main, apague o branch local "
          f"(git branch -D {esperado}) e escolha outra rodada. Nunca use push forçado.")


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
    if args.pouca_ram:
        print("Anote em 'desvios' na nota da rodada: train.buffer_size=300000 (RAM; sem efeito com 300k passos).")


def exigir_nota_local(r: dict) -> dict:
    local = caminho_nota(r)
    if not local.exists():
        sys.exit(f"nota {local.relative_to(RAIZ).as_posix()} não está neste checkout (está no branch {PREFIXO_BRANCH}{r['id']}?)")
    return json.loads(local.read_text(encoding="utf-8"))


def cmd_progresso(fila: dict, args) -> None:
    r = achar(fila, args.id)
    nota = exigir_nota_local(r)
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
    nota.update(progresso=prog, atualizado=hoje())
    rel = salvar_nota(r, nota).relative_to(RAIZ).as_posix()
    print(json.dumps(prog, ensure_ascii=False))
    print(f"para os outros verem: git add {rel} && git commit -m \"treino: progresso {r['id']}\" && git push")


def cmd_entregar(fila: dict, args) -> None:
    r = achar(fila, args.id)
    nota = exigir_nota_local(r)
    faltando = [s for s in r["sementes"] if not (pasta_execucao(r, s) / "done").exists()]
    if faltando:
        sys.exit(f"sementes sem 'done' em runs/{r['experimento']}/{r['variante']}: {faltando}")
    tempo, finais = {}, {}
    for s in r["sementes"]:
        origem, destino = pasta_execucao(r, s), pasta_semente_entregue(r, s)
        destino.mkdir(parents=True, exist_ok=True)
        shutil.copy2(origem / "eval.csv", destino / "eval.csv")
        shutil.copy2(origem / "done", destino / "done")
        with (origem / "eval.csv").open(encoding="utf-8") as f:
            linhas = list(csv.DictReader(f))
        if linhas and "wall_time_s" in linhas[-1]:
            tempo[f"seed_{s}"] = round(float(linhas[-1]["wall_time_s"]))
        finais[f"seed_{s}"] = round(escore_final(avaliacoes(origem / "eval.csv")), 1)
    nota.update(atualizado=hoje(), progresso={f"seed_{s}": "concluída" for s in r["sementes"]},
                wall_time_s=tempo, escore_final=finais)
    salvar_nota(r, nota)
    pasta = Path(r["pasta_docs"]).as_posix()
    print(f"escore final ({JANELA_FINAL[0] // 1000}k–{JANELA_FINAL[1] // 1000}k): {finais}")
    print(f"tempo (wall_time_s do eval.csv): {tempo}")
    print(f"agora: git add {pasta}/sementes/{r['variante']} {pasta}/rodadas/{r['id']}.json && "
          f"git commit -m \"treino: entrega {r['id']}\" && git push, e abra um PR de "
          f"{PREFIXO_BRANCH}{r['id']} para o main.\n"
          "Não mexa em eval_por_semente_*.csv, resumo.md nem nas figuras neste PR: isso é o 'juntar', "
          "feito depois, à parte. Assim duas rodadas nunca entram em conflito.")


def cmd_juntar(_fila: dict, args) -> None:
    """Refaz eval_por_semente_<variante>.csv com as sementes já no CSV e as entregues em sementes/."""
    pasta = RAIZ / args.pasta
    entregues = pasta / "sementes"
    if not entregues.is_dir():
        sys.exit(f"nada entregue em {entregues.relative_to(RAIZ).as_posix()}")
    for dir_variante in sorted(p for p in entregues.iterdir() if p.is_dir()):
        destino = pasta / nome_arquivo(dir_variante.name)
        tabela = ler_largo(destino) if destino.exists() else {}
        novas = []
        for dir_semente in sorted(dir_variante.glob("seed_*")):
            if (dir_semente / "eval.csv").exists():
                tabela[dir_semente.name] = avaliacoes(dir_semente / "eval.csv")
                novas.append(dir_semente.name)
        colunas = ordem_sementes(tabela)
        passos = sorted({p for c in colunas for p in tabela[c]})
        with destino.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["env_step", *colunas])
            for p in passos:
                w.writerow([p, *[f"{tabela[c][p]:.2f}" if p in tabela[c] else "" for c in colunas]])
        print(f"{destino.relative_to(RAIZ).as_posix()}: {colunas} (de sementes/: {novas})")
    estatisticas(pasta)
    print("\nDepois: atualize o resumo.md e as figuras da pasta (os scripts de figura aceitam "
          f"--runs {Path(args.pasta).as_posix()}/sementes) e abra um PR só com isso.")


def cmd_estatisticas(_fila: dict, args) -> None:
    estatisticas(RAIZ / args.pasta)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for nome, f in (("listar", cmd_listar), ("proxima", cmd_proxima)):
        q = sub.add_parser(nome)
        q.add_argument("--sem-fetch", action="store_true", help="não atualiza os branches treino/* antes")
        q.set_defaults(f=f)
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
    for nome, f in (("progresso", cmd_progresso), ("entregar", cmd_entregar)):
        q = sub.add_parser(nome)
        q.add_argument("id")
        q.set_defaults(f=f)
    for nome, f in (("juntar", cmd_juntar), ("estatisticas", cmd_estatisticas)):
        q = sub.add_parser(nome)
        q.add_argument("pasta")
        q.set_defaults(f=f)
    args = p.parse_args()
    args.f(carregar(), args)


if __name__ == "__main__":
    main()
