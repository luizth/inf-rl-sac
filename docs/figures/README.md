# Índice das figuras

Resumo dos resultados do Humanoid (SAC e SAC+full em 100k e 300k contra o paper): [`../resultados-humanoid.md`](../resultados-humanoid.md).

e0/
Validação do SAC nativo contra SB3 e TorchRL no Pendulum, 20k passos.

e1/
Ablação dos componentes do método do paper no LunarLander.

e2/
Dados offline na exploração difícil do MountainCarContinuous, com recompensa esparsa.

e3/
Ablação aditiva, um componente por vez sobre o SAC, no Pendulum.

e4/
Fine-tuning com Replay across Experiments no LunarLander com vento forte (`gale`).

tab4_hopper/
Reprodução da Tab. 4 no Hopper com a configuração da Tab. 3, 100k passos: SAC, SAC+full e SAC do SB3.

tab4_hopper_d4rl/
Diagnóstico do Hopper: SAC+full com o dataset D4RL medium v2 em vez do Minari.

tab4_humanoid/
Ponto de partida da reprodução da Tab. 4 no Humanoid com a configuração da Tab. 3, 100k passos: SAC e SAC+full.

sac_humanoid/
Tentativas de aproximar o SAC do paper no Humanoid (M1–M7) e as curvas até 300k: M4, SAC da Tab. 3 e SAC × SAC+full.

sac_humanoid_tab3_300k/
Curvas de avaliação por semente do SAC da Tab. 3 no Humanoid, 300k passos.

full_humanoid_tab3_300k/
Resultados, curvas por semente e gráfico do SAC+full da Tab. 3 no Humanoid, 300k passos, com os hard resets.

ablation_humanoid_tab3_300k/
SAC, SAC+full, as ablações (ii) sem resets e (v) sem passos offline, o SAC só com resets e o SAC + LayerNorm no Humanoid, 300k passos, 5 sementes em todas as variantes, menos no (ii), com 10. Sementes entregues pelo guia de treinos (as sementes 4–9 de (ii), a 4 de (v) e todas do só resets e do SAC + LayerNorm) em `sementes/` e notas das rodadas em `rodadas/`.

standup_tab3_300k/
SAC, SAC+full, as ablações sem resets (ii), sem passos offline (v) e sem dados offline (iii) e o SAC + LayerNorm da Tab. 3 no HumanoidStandup, 300k passos, 6 sementes (3 no sem resets): escores por semente, resets, estabilidade do crítico e curvas. Sementes entregues pelo guia de treinos em `sementes/` e notas das rodadas em `rodadas/`. Resumo em [`../resultados-humanoidstandup.md`](../resultados-humanoidstandup.md).
