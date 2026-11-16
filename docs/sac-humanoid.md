# SAC no Humanoid: aproximação da Tab. 4

Objetivo: aproximar o SAC padrão (sem o método) do valor da Tab. 4 do paper no Humanoid, **2059,02 ± 555,02**. Cada modificação vem com a justificativa de por que foi testada.

Resultado: nenhuma configuração passou de **694**. A melhor (M6) fica 23% acima da configuração da Tab. 3, mas a diferença para o paper continua em cerca de 3×.

## Protocolo

O protocolo é o mesmo da reprodução da Tab. 4 (`docs/resultados.md`, seção "Tab. 4 — Humanoid"):

- 100k passos de ambiente.
- Avaliação determinística a cada 5k passos, com 10 episódios.
- Escore final: média das avaliações em 90k, 95k e 100k (`final_scores`, últimos 10%).
- `±` é o desvio padrão entre sementes, populacional, como em `resultados.md`.
- IQM com IC 95% por bootstrap.
- Teste t de Welch contra o paper e entre configurações, com p arredondado.

As modificações foram triadas com as sementes 0 e 1 e são cumulativas: cada uma parte da melhor anterior. As configurações promissoras foram completadas até 5 sementes.

A base é o perfil `table3` com `Humanoid-v5`:

| Parâmetro | Valor |
|---|---|
| Rede | 4 × 256 |
| lr | 5e-4 |
| batch | 512 |
| γ | 0,997 |
| Ações aleatórias iniciais | 25k |
| RR | 1 |
| α | automático, inicial 1,0 |
| τ | 0,005 |

## Modificações testadas

| Config. | Modificação (sobre) | Justificativa | Sementes | Escores finais | Média ± dp | Tempo/execução |
|---|---|---|---|---|---|---|
| Base | perfil `table3` | Configuração literal da Tab. 3, a mesma do método sem os componentes | 5 | 511 / 568 / 501 / 680 / 564 | 564,8 ± 63,5 | 4,3–4,4k s |
| M1 | γ = 0,99 (base) | γ padrão do SAC e do protocolo do TD7, que o paper cita para a Tab. 4. Com γ = 0,997 o horizonte efetivo (~333 passos) passa do tamanho típico dos episódios no início do treino | 2 | 590 / 556 | 573,2 ± 16,8 | 4,6k s |
| M2 | 10k ações aleatórias (M1) | Aquecimento mais curto, comum em implementações do SAC. Libera 15k passos a mais de gradiente dentro de 100k | 2 | 607 / 530 | 568,5 ± 38,7 | 5,5k s |
| M3 | RR = 2 (M1) | O paper atribui a instabilidade do Humanoid a "replay ratio alto". O RR de 1 da Tab. 3 talvez não seja o usado | 2 | 677 / 462 | 569,2 ± 107,6 | 9,5k s |
| M3 | RR = 4 (M1) | Idem, com um passo maior | 2 | 437 / 462 | 449,7 ± 12,3 | 18,5k s |
| **M4** | SAC padrão: rede 2 × 256, lr 3e-4, batch 256, 10k ações aleatórias (M1) | Hiperparâmetros de Haarnoja et al. (2018), que são o "SAC padrão" de REDQ, TD7 e da maior parte da literatura | 5 | 567 / 642 / 704 / 640 / 679 | **646,6 ± 46,4** | 1,8k s |
| M5 | RR = 4 (M4) | Rede menor torna o RR alto barato. Testa o RR alto de novo, agora sobre o SAC padrão | 2 | 539 / 573 | 556,0 ± 17,3 | 6,8k s |
| **M6** | `Humanoid-v4` (M4) | O protocolo do TD7, que o paper cita para a Tab. 4, usa os ambientes Gym v4 | 5 | 714 / 647 / 662 / 649 / 797 | **693,8 ± 56,9** | 1,7–1,9k s |

Com 5 sementes:

| Config. | IQM [IC 95%] | p contra a base | p contra o paper |
|---|---|---|---|
| Base | 547,9 [504,2; 642,6] | — | 0,004 |
| M4 | 653,9 [591,5; 695,8] | 0,07 | 0,005 |
| M6 | 675,0 [648,3; 769,1] | **0,02** | 0,005 |

Entre M6 e M4, p = 0,24.

![Curvas de aprendizado](figures/sac_humanoid/curves.png)

## O que cada teste mostrou

**γ e o tamanho do aquecimento não mudam o resultado.** M1 e M2 ficam dentro da variação entre sementes da base, de 501 a 680.

**Replay ratio alto piora o resultado e custa caro.** O RR 2 não muda a média e aumenta a variância. O RR 4 piora o resultado nas duas redes: 450 com a rede da Tab. 3 e 556 com a do SAC padrão. O tempo cresce na proporção do RR: 18,5k s por execução com RR 4. Sem as técnicas de REDQ ou DroQ (ensemble, dropout, resets), o SAC com RR alto superestima o Q. Esse é o comportamento conhecido na literatura. A explicação "RR alto" do paper não aproxima o SAC de 2059.

**O SAC padrão é melhor e 2,4× mais rápido que o perfil da Tab. 3.** M4 ganha +82 sobre a base, com p = 0,07. A rede de 4 camadas, o batch 512 e o lr 5e-4 da Tab. 3 não ajudam o SAC sem LayerNorm.

**O Humanoid-v4 dá o maior ganho, mas parte dele é só a definição da recompensa.** M6 ganha +47 sobre M4 (p = 0,24) e +129 sobre a base (p = 0,02).

- **Recompensa:** a do v4 não tem o custo de contato do v5. O custo medido no v5 é de cerca de −0,14 por passo com ações aleatórias. Episódios com retorno de ~700 duram ~140 passos, então isso dá cerca de 20 pontos de retorno.
- **Observação:** o v4 tem 376 dimensões, das quais 71 são constantes. O v5 tem 348, das quais 37 são constantes. As forças de contato `cfrc_ext` estão nas duas versões.

**A configuração mais próxima do paper é M6.** Ela segue o SAC padrão e o protocolo do TD7, que o paper cita para a Tab. 4: γ = 0,99, ambientes v4 e avaliação determinística a cada 5k passos. Mesmo assim fica em 694, e a diferença para 2059 é significativa (p = 0,005). Para comparar com o método, que roda no `Humanoid-v5`, a referência adequada é M4: mesmo ambiente, mesma recompensa.

## Por que 2059 não foi alcançado

Nenhuma configuração do SAC padrão chega perto de 2059 em 100k passos. O valor do paper é atípico na literatura:

| Fonte | Retorno | Passos |
|---|---|---|
| Paper, Tab. 4 | 2059 | 100k |
| REDQ (SAC) | 1633 | 300k |
| TD7 (SAC) | 1997 | 300k |
| Reprodução, M6 | 694 | 100k |

Hipóteses não testáveis com o que o paper informa:

- **Métrica diferente.** O retorno máximo de episódio de treino por semente fica entre 1100 e 1830 em todas as configurações. A média das sementes vai de 1301 na base a 1491 no M4, mais perto de 2059 que o escore final. O pico de avaliação por semente tem média de 658 a 793. Se o paper reporta o máximo de treino, ou o melhor ponto da curva com política estocástica, a diferença diminui. O paper não diz qual métrica usa.
- **Orçamento maior.** 2059 é o valor que o SAC atinge com cerca de 300k passos.
- **Detalhes não reportados.** Normalização de observações, escala de recompensa ou outra versão do ambiente podem estar no código do paper, mas não são descritos.

## Configuração final

| Uso | Configuração | Escore |
|---|---|---|
| Aproximação do protocolo do paper (TD7) | M6: `Humanoid-v4`, γ = 0,99, rede 2 × 256, lr 3e-4, batch 256, 10k ações aleatórias, RR 1, α automático (inicial 1,0), τ = 0,005 | 693,8 ± 56,9 |
| Referência no mesmo ambiente do método (`Humanoid-v5`) | M4: os mesmos hiperparâmetros | 646,6 ± 46,4 |

## Alterações no código

- `scripts/sac_humanoid.sh` (novo): roda a varredura com o perfil `table3` mais overrides `--set`. Grava checkpoint a cada 10k passos e retoma automaticamente. `RUNS_ROOT` define onde as execuções ficam e `ENV` escolhe o ambiente (`humanoid` ou `humanoid_v4`).
- `src/saclab/envs/registry.py`: novo ambiente `humanoid_v4` (`Humanoid-v4`), sem dataset offline, só para o SAC. Os defaults do protocolo são os mesmos de `humanoid`.

Nenhuma alteração no SAC, no trainer ou na avaliação: todas as modificações são overrides de configuração.

## Reprodução

```bash
export RUNS_ROOT=runs
COMUM="sac.gamma=0.99 train.warmup_steps=10000 sac.actor_net.hidden_sizes=[256,256] sac.critic_net.hidden_sizes=[256,256] sac.actor_lr=0.0003 sac.critic_lr=0.0003 sac.alpha_lr=0.0003 train.batch_size=256"
bash scripts/sac_humanoid.sh sac_humanoid_m1 "0 1" 2 sac.gamma=0.99
bash scripts/sac_humanoid.sh sac_humanoid_m2 "0 1" 2 sac.gamma=0.99 train.warmup_steps=10000
bash scripts/sac_humanoid.sh sac_humanoid_m3_rr2 "0 1" 2 sac.gamma=0.99 train.replay_ratio=2
bash scripts/sac_humanoid.sh sac_humanoid_m3_rr4 "0 1" 2 sac.gamma=0.99 train.replay_ratio=4
bash scripts/sac_humanoid.sh sac_humanoid_m4 "0 1 2 3 4" 2 $COMUM
bash scripts/sac_humanoid.sh sac_humanoid_m5_rr4 "0 1" 2 $COMUM train.replay_ratio=4
ENV=humanoid_v4 bash scripts/sac_humanoid.sh sac_humanoid_m6_v4 "0 1 2 3 4" 3 $COMUM
```

## Tempo de execução

| Medida | Valor |
|---|---|
| Máquina | 4 vCPUs, 1 thread por execução |
| Tempo total de CPU | 30,1 CPU-h (soma das execuções) |
| Tempo de parede | 8 h, de 10:03 a 18:02 UTC de 16/11/2026 |
| Maior custo | RR 4 sobre a rede da Tab. 3: 37k s, 34% do total |

As execuções não ficam no git (`runs/` é ignorado), como nas outras tabelas.
