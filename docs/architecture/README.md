# Arquitetura do `saclab`

Documento de arquitetura baseado no [modelo C4](https://c4model.com/), escrito para validar o projeto antes da implementação. Os diagramas usam Mermaid (C4, classes e sequência) e renderizam no GitHub.

| # | Documento | Nível C4 | Conteúdo |
|---|---|---|---|
| 0 | [Especificação do método](00-metodo.md) | — | Equações do SAC, componentes do paper, hiperparâmetros, ablações, mapeamento para Gymnasium |
| 1 | [Contexto](01-contexto.md) | L1 | Propósito, atores, sistemas externos |
| 2 | [Containers](02-containers.md) | L2 | Subpacotes, responsabilidades, regra de dependência |
| 3 | [Componentes](03-componentes.md) | L3 | Agente (núcleo + dados), componentes do método, executor de experimentos, visualização |
| 4 | [Código](04-codigo.md) | L4 | Árvore de módulos, diagrama de classes, assinaturas e contratos |
| 5 | [Protocolo experimental](05-experimentos.md) | — | Ambientes, orçamentos, experimentos E0–E5, métricas, critérios de sucesso |
| 6 | [Decisões (ADRs)](06-decisoes.md) | — | Lacunas do paper preenchidas e trade-offs de projeto |

## Leitura em 1 minuto

- **O método** é SAC com replay ratio 1, mais quatro adições: amostragem simétrica com dados de uma política sub-ótima (descartados após o primeiro reset), LayerNorm, hard resets periódicos seguidos de 6.400 passos offline, e currículo de cenários.
- **O núcleo** (`core/`) é um SAC completo e independente. As perdas são funções puras, uma por equação.
- **Os componentes do método** (`method/`) são hooks que reagem a eventos do treino (`after_update`, `on_reset`, `on_phase_change`). Uma variante de ablação é um conjunto de componentes, como `full-offline_data` ou `sac+resets`.
- **O executor** (`experiments/`) expande ambiente × variantes × sementes em processos paralelos e grava CSVs em `runs/`.
- **A análise** (`analysis/`) agrega sementes e calcula IQM, AUC, passos até o limiar e speedup, gerando as figuras equivalentes à Fig. 3 do paper.
- **O ambiente principal** é o `LunarLander-v3` contínuo: a heurística oficial faz o papel da IA built-in, e vento e gravidade formam os cenários do currículo.

## Pontos para validação

As decisões abaixo mudam resultados e merecem revisão antes da implementação:

1. ADR-05: o burst offline do primeiro reset usa só o buffer online.
2. ADR-07: escala dos resets para orçamentos de 20k–100k passos (3 resets por execução).
3. ADR-09 e ADR-17: batch 256 + 256 em vez de 512 + 512, e rede 2×256 nos experimentos (custo medido em CPU).
4. ADR-12: limiar de currículo 0,7 com avanço forçado.
5. Escolha do LunarLander como análogo do ambiente do jogo ([05-experimentos.md](05-experimentos.md)).
