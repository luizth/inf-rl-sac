# Comparação SAC no AdroitHandPen-v1

- Experimento: `adroit_pen_230k_2seeds`
- Ambiente/pacote: `AdroitHandPen-v1` / Gymnasium-Robotics `1.4.2`; recompensa densa.
- Orçamento: 230,000 passos por execução, 2 sementes (0, 1) e 4 execuções.
- Avaliação: a cada 5,000 passos, 10 episódios por avaliação.
- Dataset offline: `D4RL/pen/cloned-v2` (500,000 transições; Minari 0.4.3).
- Arquivo efetivamente usado: `datasets/adroit_pen_cloned.npz`.
- SHA-256 do arquivo: `a43e102d2b78e229d43be678811b59f00c35bca52878e774ea20f4b19f55027d`.
- O sucesso é a ocorrência de `info['success']` em qualquer passo do episódio; não é inferido do retorno acumulado.

## Parâmetros

Ambas as variantes usam a rede 4×256, `gamma=0.997`, `tau=0.005`, learning rates `5e-4`, batch online 512, aquecimento 25 mil passos e avaliação com 10 episódios. O SAC modificado também usa LayerNorm, batch offline 512, reset a cada 100 mil atualizações e bursts de 6.400 atualizações; currículo desativado por haver um único cenário.

## Resultado final

| Variante | Retorno final médio ± SD entre sementes | Sucesso médio ± SD | Tempo de treino somado |
|---|---:|---:|---:|
| sac | -834.88 ± 11.97 | 10.0% ± 0.0% | 17.20 h |
| modified | 1253.77 ± 95.54 | 55.0% ± 7.1% | 30.27 h |

Com estas 2 sementes, `modified` terminou com retorno médio 1253.77, contra -834.88 do `sac`, e sucesso médio de 55.0%, contra 10.0%. A comparação é descritiva e não permite inferência estatística robusta com apenas duas sementes.

A dispersão apresentada é o desvio-padrão amostral entre sementes. `final_return_std_within_eval` em `seed_summary.csv` registra separadamente a dispersão dos 10 episódios de avaliação dentro de cada execução.

## Curvas de aprendizagem

As linhas mostram a média entre sementes; a faixa sombreada representa ±1 desvio-padrão.

![Curvas de retorno e sucesso](learning_curves.png)

Dados agregados: [`learning_curves.csv`](learning_curves.csv). Resumo por semente: [`seed_summary.csv`](seed_summary.csv).
