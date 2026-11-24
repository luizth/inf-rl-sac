# Handoff — Tab. 4 Humanoid no servidor Hetzner

Plano para reproduzir a linha Humanoid da Tab. 4 (Apêndice G) num servidor Hetzner de 2 vCPU e 4 GB de RAM. É compartilhado entre o usuário, que opera o servidor, e um agente, que prepara o repositório e o script.

**Status:** `planejado` → `iniciado` → `pronto`. Atualize o status e a data da etapa ao mudar.

| # | Etapa | Responsável | Status | Data |
|---|---|---|---|---|
| 0 | Validação no Hopper (protocolo, SAC, dataset) | agente | pronto | 2026-11-13 |
| 1 | Registrar o ambiente `humanoid` | agente | pronto | 2026-11-13 |
| 2 | Buffer offline compacto com `mmap` | agente | pronto | 2026-11-13 |
| 3 | Torch somente CPU no `uv` | agente | pronto | 2026-11-13 |
| 4 | Script `scripts/hetzner/run_humanoid.sh` | agente | pronto | 2026-11-13 |
| 5 | Teste curto do script no container do agente | agente | pronto | 2026-11-16 |
| 6 | Preparar o servidor (pacotes, swap, uv) | usuário | dispensado | 2026-11-16 |
| 7 | Deploy key com escrita | usuário | dispensado | 2026-11-16 |
| 8 | Clonar, instalar e converter o dataset | usuário | dispensado | 2026-11-16 |
| 9 | Teste curto no servidor | usuário | dispensado | 2026-11-16 |
| 10 | Execução: SAC e método (5 sementes cada) | agente | pronto | 2026-11-16 |
| 11 | Coleta, gráficos e documentação | agente | pronto | 2026-11-16 |

**2026-11-16:** a execução rodou no container do agente (`scripts/tab4_humanoid.sh`, com checkpoints), e não no Hetzner. Por isso as etapas 6 a 9 foram dispensadas. Os resultados estão em `docs/resultados.md`, seção "Tab. 4 — Humanoid".

---

## 1. Objetivo

Reproduzir as duas colunas da linha Humanoid da Tab. 4, com 5 sementes cada.

| | Paper (Tab. 4) |
|---|---|
| SAC | 2059.02 ± 555.02 |
| Método | 604.83 ± 48.03 |

O Humanoid é o único ambiente em que o paper reporta o método **abaixo** do SAC. O texto atribui isso a resets com replay ratio alto. Com os parâmetros literais da Tab. 3, porém, nenhum reset acontece em 100k passos (ADR-19). Reproduzir ou não essa inversão é o resultado central.

**Protocolo.** É o mesmo do Hopper, já validado (`docs/resultados.md`, seção Tab. 4):

- `Humanoid-v5`, 100k passos de ambiente, 25k ações aleatórias iniciais;
- avaliação a cada 5k passos, com 10 episódios determinísticos;
- perfil `table3`: rede de 4 camadas ocultas de 256 mais a saída, batch 512/512, lr 5e-4, γ = 0.997, buffer de 1e7;
- variantes `sac` e `full` (SAC + LayerNorm + amostragem 50/50 com D_πo + resets a cada 100k, que não disparam);
- escore final: média das avaliações de 90k, 95k e 100k.

**Referências de nível para o SAC.** TD7 dá 1997 em 300k e REDQ dá 1633 em 300k. O SAC do paper em 100k (2059) é atípico. O SAC do Hopper teve variância alta (ver o experimento A em `docs/resultados.md`), então espere o mesmo aqui.

**Fora do escopo:** HalfCheetah e Ant, e variações de parâmetros, como o experimento C com 5 camadas ocultas.

## 2. Dataset e adaptações

O paper diz "D4RL medium", mas o D4RL não tem Humanoid. Usamos o sucessor, o Minari `mujoco/humanoid/medium-v0`.

| | Valor |
|---|---|
| Transições | 999 153 |
| Episódios | 1 163 |
| Observação | 348 dims, float64 (igual ao `Humanoid-v5` padrão) |
| Ação | 17 dims, em [-0.4, 0.4] |
| Retorno médio | 7014,5 ± 2242,6 (81,6 % dos episódios ≥ 5000) |

No Hopper, o D4RL v2 (retorno 1422) aproximou o resultado do paper melhor que o Minari (retorno 2818). Para o Humanoid não há alternativa ao Minari, e essa diferença de dataset é uma fonte de discrepância a citar.

O retorno médio do dataset (7014) é mais de 3× o SAC do paper em 100k (2059) e mais de 10× o método (605). Um D_πo tão bom, amostrado em 50 % de cada batch, deveria puxar o método para cima, não para baixo. É uma hipótese a testar: se a inversão da Tab. 4 não aparecer, este dataset (provavelmente diferente do "medium" do paper) é o primeiro suspeito.

### Problema de memória

O `ReplayBuffer` guarda `obs` e `next_obs` em float32. Para o Humanoid isso dá 999k × 348 × 4 B × 2 = **2,8 GB por processo**. Além disso, o `minari.load_dataset` lê tudo em float64, com pico acima de 3 GB. Com 4 GB de RAM, não cabem 2 processos em paralelo.

### Adaptação: buffer offline compacto (etapa 2)

1. **Conversão única** (`saclab collect --env humanoid`). Grava `datasets/humanoid/` como `.npy` sem compressão:
   - `obs.npy`: float32, (transições + episódios, 348). Cada episódio guarda as suas `T+1` observações em sequência.
   - `action.npy`: float32, (N, 17), reescalada para [-1, 1], como o `load_minari` já faz.
   - `reward.npy` e `terminated.npy`: (N,).
   - `obs_index.npy`: int64, (N,). Linha de `obs` da transição *i*; a observação seguinte é `obs_index[i] + 1`.
   - um `.json` com as estatísticas do dataset.
2. **Leitura** com `np.load(..., mmap_mode="r")`. A classe nova, por exemplo `MmapOfflineBuffer`, expõe a mesma interface de amostragem que o `ReplayBuffer` usa em `data/samplers.py` e `training/context.py`. É somente leitura: D_πo nunca recebe escrita.
3. **Efeito:** cerca de 1,47 GB em disco. O page cache do sistema é **compartilhado** entre os 2 processos, então a memória total fica em torno de 3 GB (1,5 GB de dataset + 2 × ~0,7 GB de buffer online, rede e simulador).
4. **Equivalência:** o resultado é numericamente idêntico ao do `ReplayBuffer`, porque são as mesmas transições com a mesma amostragem. Validar com um teste unitário no Hopper: mesmas amostras com a mesma semente.

**Implementado** (etapa 2): `src/saclab/data/mmap_dataset.py` (`MmapOfflineBuffer` e `write_mmap_dataset`) e `convert_minari_mmap` em `minari_dataset.py`. O formato é escolhido pela flag `offline_mmap=True` do `EnvSpec`; o Hopper continua no `.npz`. A conversão grava num diretório temporário e renomeia no fim, então um processo nunca lê um dataset pela metade. Medido no container do agente:

| | Valor |
|---|---|
| Download Minari (`~/.minari`) | 2,8 GB, ~2 min |
| `datasets/humanoid/` | 1,4 GB (`obs.npy` = 1,39 GB) |
| Conversão | 5 s; pico de memória anônima 191 MB (+1,5 GB de páginas do arquivo, recuperáveis) |
| Amostragem | 0,4 ms por `sample(512)`; memória anônima 148 MB, o resto é page cache compartilhado |

Com isso a conversão nem precisa de swap; o swap continua útil como folga para os 2 workers. Testes em `tests/test_mmap_dataset.py`: equivalência com episódios sintéticos (sempre roda) e com o Minari Hopper real (pulado se o dataset não estiver em `~/.minari`), com estatísticas iguais e 20 batches de 512 idênticos.

A conversão roda uma vez no servidor, com swap (etapa 6). Para reduzir o pico, converta episódio por episódio direto para os `.npy` com `np.lib.format.open_memmap`, sem `np.concatenate` de tudo em memória.

## 3. Preparação do repositório (agente)

Branch de trabalho: `claude/mujoco-table4`. Os resultados do servidor vão para `hetzner/humanoid`.

**1. Registro.** Em `src/saclab/envs/registry.py`:

```python
"humanoid": EnvSpec(
    key="humanoid",
    gym_id="Humanoid-v5",
    success_threshold=5_000.0,          # só para "passos até limiar"; não entra na Tab. 4
    offline_dataset="mujoco/humanoid/medium-v0",
    offline_mmap=True,                  # D_πo em .npy lidos com mmap (etapa 2)
    defaults=dict(total_steps=100_000, warmup_steps=25_000, eval_every=5_000,
                  eval_episodes=10, reset_interval=100_000, offline_steps=6_400,
                  offline_episodes=0),
),
```

**2. Buffer compacto** (seção 2). Em `datasets.py`, o `load_or_collect` usa o formato `.npy`/mmap quando o diretório existir. O Hopper continua no `.npz`.

**3. Torch CPU.** Sem isto, o `uv sync` baixa o torch com CUDA, cerca de 3 GB de wheels NVIDIA. Adicione no `pyproject.toml`:

```toml
[tool.uv.sources]
torch = { index = "pytorch-cpu" }

[[tool.uv.index]]
name = "pytorch-cpu"
url = "https://download.pytorch.org/whl/cpu"
explicit = true
```

Confirme que o container do agente continua funcionando e atualize o `uv.lock`.

**Implementado** (etapa 3) com `marker = "sys_platform == 'linux'"`: no macOS o wheel do PyPI já é CPU e o índice da PyTorch não é usado. O `uv.lock` resolve `torch 2.15.0+cpu` no Linux e não tem nenhum pacote `nvidia-*` nem `triton`; a `.venv` fica com 1,3 GB. O índice exige acesso a `download.pytorch.org` e `download-r2.pytorch.org`: os dois foram liberados no ambiente de nuvem do agente. O servidor Hetzner tem internet aberta.

**Medição preliminar** (container do agente, 1 thread): o `full` com perfil `table3` levou ~0,12 s por passo de gradiente, ou seja, ~2,5 h por execução de 100k passos (75k passos de gradiente). O SAC usa batch de 512 em vez de 1024 e deve ser mais rápido. A CPU do Hetzner é outra, então confirme na etapa 9.

**4. Script.** Crie `scripts/hetzner/run_humanoid.sh` (seção 5). `runs/` está no `.gitignore`, então o push usa `git add -f`.

**5. Teste curto.** Rode `TOTAL_STEPS=3000` (ver o script) no container do agente. Confirme que os arquivos de saída e o push para uma branch de teste funcionam. Depois commit e push em `claude/mujoco-table4`.

## 4. Configuração do servidor (usuário)

Sistema esperado: Ubuntu 24.04, com 2 vCPU, 4 GB de RAM e pelo menos 10 GB de disco livre.

**6. Pacotes e swap:**

```bash
sudo apt-get update && sudo apt-get install -y git build-essential libgl1 libglfw3
```

As sessões persistentes usam o [herdr](https://herdr.dev), não o `tmux`. Confira que ele está instalado com `herdr --version`.

```bash
sudo fallocate -l 4G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile
```

```bash
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
```

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**7. Deploy key com escrita.** A chave fica só no servidor e não deve ser colada em nenhum chat.

```bash
ssh-keygen -t ed25519 -f ~/.ssh/inf_rl_sac -N "" -C hetzner-inf-rl-sac
```

```bash
printf 'Host github-inf\n  HostName github.com\n  User git\n  IdentityFile ~/.ssh/inf_rl_sac\n' >> ~/.ssh/config
```

Cadastre `~/.ssh/inf_rl_sac.pub` em GitHub → `luizth/inf-rl-sac` → Settings → Deploy keys, marcando **Allow write access**.

**8. Clonar, instalar e converter:**

```bash
git clone -b claude/mujoco-table4 git@github-inf:luizth/inf-rl-sac.git && cd inf-rl-sac
```

```bash
uv sync --extra mujoco
```

```bash
HF_HUB_DISABLE_XET=1 uv run saclab collect --env humanoid
```

Confira o `datasets/humanoid/minari_mujoco_humanoid_medium-v0.json`: 999 153 transições, 1 163 episódios e retorno médio 7014,5 (valor medido pelo agente, seção 2).

**9. Teste curto no servidor:**

```bash
TOTAL_STEPS=3000 PUSH_BRANCH=hetzner/smoke bash scripts/hetzner/run_humanoid.sh
```

Meça o tempo por 1k passos de gradiente e a RAM com `free -m`. Com isso, estime a duração total e anote-a aqui.

## 5. Script de execução

`scripts/hetzner/run_humanoid.sh` (**implementado**, etapa 4):

- **Variáveis:**
  - `SEEDS`: padrão `0 1 2 3 4`.
  - `VARIANTS`: padrão `sac full`, rodados em fases: SAC primeiro, para que os baselines saiam antes.
  - `WORKERS`: padrão 2.
  - `TOTAL_STEPS`: vazio usa o padrão de 100k. Um valor menor serve para testes: grava em `runs/tab4_humanoid_smoke<N>` e `logs/humanoid_smoke<N>.log`, com aquecimento e intervalo de avaliação de N/4 e 2 episódios por avaliação.
  - `PUSH_BRANCH`: padrão `hetzner/humanoid`.
  - `CODE_BRANCH`: padrão `claude/mujoco-table4`, a base de um branch de resultados novo.
  - `SYNC_EVERY`: padrão 1800 s.
- **Ambiente:** `OMP_NUM_THREADS=1` e `MKL_NUM_THREADS=1` (um processo por vCPU), `HF_HUB_DISABLE_XET=1` e `PYTHONUNBUFFERED=1` (progresso no log na hora). `MUJOCO_GL` não é necessário, porque não há renderização.
- **Execução:** roda `saclab collect --env humanoid` (converte o dataset antes dos workers, se faltar) e, para cada variante,
  ```bash
  uv run saclab ablation --env humanoid --name tab4_humanoid --variants "$V" --profile table3 --seeds $SEEDS --workers "$WORKERS"
  ```
  com o log em `logs/humanoid.log`. Uma fase com falha não impede a seguinte.
- **Branch de resultados:** o script faz checkout de um branch local com o nome de `$PUSH_BRANCH`. Se ele não existe, nasce de `origin/$CODE_BRANCH`, nunca do HEAD atual; por isso o `hetzner/humanoid` não herda os resultados do teste curto da etapa 9. Se o branch remoto já existe (clone novo, outra máquina), o histórico dele é incorporado, e o push é sempre fast-forward. Sem rede, segue com as refs locais.
- **Sincronização:** um laço em segundo plano roda a cada `SYNC_EVERY` e uma última vez ao sair (fim, erro, Ctrl+C ou `kill`):
  - `git add -f runs/<nome> logs/<log>`;
  - commit com a mensagem `humanoid: <n> execuções concluídas`;
  - `git push origin HEAD:$PUSH_BRANCH`.

  As mensagens do sync vão para `logs/humanoid.sync.log`, que não é versionado.
- **Retomada:** execuções com `done` são puladas pelo runner; uma execução interrompida recomeça do zero. Depois de queda ou reboot, basta rodar o script de novo.
- **Robustez:** `set -euo pipefail`, e o corpo fica numa função `main`, então um `git pull` com o script rodando não altera o que está em execução. Uma falha de push não interrompe o treino: tenta de novo no próximo ciclo. Ctrl+C encerra o script (código 130) e o sync final publica as execuções parciais.
- **Atualizar o código no servidor** (por exemplo, uma correção vinda do agente), com o script parado:
  ```bash
  git pull --no-rebase --no-edit origin claude/mujoco-table4
  ```
  Isso deve ser feito no branch de resultados em uso. O `--no-rebase` é necessário porque esse branch diverge do de código.

**Testado no container do agente** com um `origin` local (repositório bare), sem tocar no GitHub:

- fluxo completo `sac` → `full`, com sync periódico e final;
- retomada num clone novo: incorpora o branch remoto e pula as execuções com `done`;
- push falhando: o treino segue, com rc 0 e working tree limpo;
- GitHub fora do ar no início;
- branch novo nascendo do código, sem os resultados do smoke;
- Ctrl+C no meio da fase: rc 130, parciais publicados, nenhum processo restante;
- reexecução de uma execução interrompida.

O `shellcheck` passa sem avisos.

Uso no servidor:

```bash
herdr --session humanoid
```

Isso abre a sessão `humanoid` do herdr. No terminal dela, rode:

```bash
bash scripts/hetzner/run_humanoid.sh
```

Para acompanhar, abra outro painel (`Ctrl+B` e depois `V`) e rode:

```bash
tail -f logs/humanoid.log
```

Para sair sem parar o treino, use `Ctrl+B` e depois `Q`. O servidor do herdr mantém os processos rodando, inclusive se a conexão SSH cair. Para voltar, `herdr session attach humanoid`, e para listar as sessões, `herdr session list`. Num reboot, o herdr restaura só o layout, não os processos: rode o script de novo e as execuções com `done` são puladas.

**Orçamento estimado** (confirmar na etapa 9): são 10 execuções, 2 em paralelo, em 5 rodadas de cerca de 3–4 h, ou seja, **17–20 h**. Os baselines do SAC saem nas primeiras ~10 h.

## 6. Coleta e documentação (agente)

11. Ao fim da execução:

```bash
git fetch origin hetzner/humanoid && git checkout origin/hetzner/humanoid -- runs/tab4_humanoid
```

```bash
uv run saclab plot runs/tab4_humanoid --out docs/figures/tab4_humanoid
```

Depois, adicione a seção "Tab. 4 — Humanoid" em `docs/resultados.md`:

- tabela no mesmo formato do Hopper;
- comparação com o paper (2059 / 605), com TD7 e REDQ;
- leitura da inversão SAC × método;
- uma linha no resumo geral.

## Riscos

| Risco | Mitigação |
|---|---|
| Faltar memória na conversão do dataset | Swap de 4 GB e conversão episódio por episódio (seção 2) |
| Faltar memória com 2 processos | Rodar com `WORKERS=1` (dobra o tempo) |
| Duração muito maior que a estimada | Medir na etapa 9. Se passar de 30 h, rodar 3 sementes por variante primeiro |
| Reboot do servidor ou queda do servidor do herdr | O herdr restaura o layout, mas não os processos: rode o script de novo. Retomada por `done`; a perda máxima é a execução em curso |
| Dataset Minari diferente do usado pelo paper | Registrar o retorno médio e citar como fonte de discrepância |
