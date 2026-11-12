# 1. Contexto (C4 nível 1)

## Propósito do sistema

`saclab` é uma biblioteca e um laboratório de experimentos com três objetivos:

1. **Ensinar SAC.** O código expõe explicitamente a arquitetura ator-crítico, o alvo TD, o bônus de entropia, o objetivo maximizado e o replay buffer.
2. **Reproduzir o método de Sestini et al. (2026)** como um conjunto de componentes plugáveis sobre o SAC.
3. **Medir o efeito de cada componente** com ablação por remoção (método completo − componente) e por adição (SAC + componente), e validar a implementação base contra bibliotecas de referência.

## Atores e sistemas externos

| Elemento | Tipo | Relação |
|---|---|---|
| Pesquisador / estudante | Pessoa | Lê o código, roda o notebook, configura e executa experimentos, interpreta os gráficos. |
| Gymnasium | Sistema externo | Fornece os ambientes (Pendulum, MountainCarContinuous, LunarLander, MuJoCo) e os controladores heurísticos usados como política comportamental. |
| PyTorch | Sistema externo | Redes, autograd e otimizadores. |
| Stable-Baselines3 / TorchRL | Sistemas externos (opcionais) | Implementações de referência do SAC para validar a implementação nativa. |
| Sistema de arquivos (`runs/`, `datasets/`) | Armazenamento | Persiste configurações, métricas, eventos e datasets offline. |
| Jupyter | Sistema externo | Executa o notebook passo-a-passo. |

## Diagrama

```mermaid
C4Context
    title saclab — Diagrama de Contexto

    Person(user, "Pesquisador / estudante", "Estuda SAC, executa ablações, compara variantes")

    System(saclab, "saclab", "SAC educativo + método sample-efficient (resets, dados offline, currículo) + executor de ablação + análise")

    System_Ext(gym, "Gymnasium", "Ambientes de controle contínuo e controladores heurísticos")
    System_Ext(torch, "PyTorch", "Tensores, autograd, otimizadores")
    System_Ext(refs, "SB3 / TorchRL", "SAC de referência (opcional)")
    SystemDb_Ext(fs, "Sistema de arquivos", "runs/ (métricas, configs) e datasets/ (dados offline)")
    System_Ext(jupyter, "Jupyter", "Notebook passo-a-passo")

    Rel(user, saclab, "Configura e executa", "CLI / API Python")
    Rel(user, jupyter, "Executa o notebook")
    Rel(jupyter, saclab, "Importa")
    Rel(saclab, gym, "Interage com", "reset/step")
    Rel(saclab, torch, "Treina redes com")
    Rel(saclab, refs, "Compara contra")
    Rel(saclab, fs, "Lê/escreve", "CSV, JSON, NPZ")
```

## Fronteiras e restrições

- **Hardware alvo: CPU.** As redes são MLPs pequenas. Um notebook com 4 núcleos roda o protocolo de ablação reduzido em poucas horas. A GPU é usada quando existe, mas não é necessária.
- **Sem dependências de frameworks de RL no núcleo.** SB3 e TorchRL ficam isolados no extra `baselines` e só são usados para comparação.
- **Reprodutibilidade.** Cada execução grava a configuração completa (`config.json`) e a semente. Toda aleatoriedade (ambiente, buffer, redes) é derivada dessa semente.
