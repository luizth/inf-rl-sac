# SAC no AdroitHandPen-v1

Projeto isolado para validar o ambiente Adroit Hand Pen e preparar execuções com o SAC
tradicional e os componentes do SAC modificado. O núcleo dos algoritmos é reutilizado como
dependência local editável (`saclab`); nenhum arquivo do pacote principal é copiado ou alterado.

## Ambiente verificado

- ID: `AdroitHandPen-v1`, registrado por `gymnasium-robotics==1.4.2`.
- Recompensa: densa, conforme o ID oficial.
- Observação: `Box`, 45 valores `float64`.
- Ação: `Box(-1, 1)`, 24 valores `float32`; não precisa de reescalonamento.
- Limite registrado pelo pacote: 200 passos por episódio (`gym.spec(...).max_episode_steps`);
  a documentação online contém uma descrição divergente de 50 passos.
- O ambiente reporta sucesso em `info["success"]` e não encerra o episódio ao atingir a meta.
  O harness mantém `info["episode_success"]` e calcula a taxa de sucesso por essa métrica, não
  por retorno acumulado nem por `terminated`.

## Instalação e validação

No PowerShell, nesta pasta:

```powershell
uv sync --extra dev --link-mode=copy
uv run adroit-pen validate-env
uv run pytest
uv run ruff check src tests
```

`--link-mode=copy` evita falhas de hardlink na pasta do OneDrive.

## Algoritmos e parâmetros

Os dois perfis usam a configuração `table3` existente: MLP com quatro camadas ocultas de 256
unidades, `gamma=0.997`, `tau=0.005`, learning rates `5e-4`, temperatura automática iniciada
em `1.0`, batch online de 512, aquecimento de 25 mil passos e avaliação a cada 5 mil.

`sac` usa o SAC tradicional. `modified` adiciona LayerNorm, dataset offline, resets a cada
100 mil atualizações e bursts de 6.400 atualizações. `modified_no_layer_norm` mantém os mesmos
componentes e parâmetros de `modified`, exceto por desativar LayerNorm no ator e no crítico.
O currículo não é ativado porque este harness tem um único ambiente, sem fases de cenário.

O catálogo oficial Minari consultado não lista demonstrações para Adroit Pen. Para evitar
substituir silenciosamente os dados por ações aleatórias, `modified` exige um arquivo `.npz`
de ReplayBuffer salvo pelo `saclab`, com arrays `obs`, `action`, `reward`, `next_obs` e
`terminated`. Espera-se observação de dimensão 45 e ação de dimensão 24 normalizada em
`[-1, 1]`. O loader valida dimensões, valores finitos e limites da ação antes de treinar.

## Execuções

Validação rápida do ambiente:

```powershell
uv run adroit-pen validate-env
```

Treino individual (o modo `modified` requer o dataset acima):

```powershell
uv run adroit-pen train --variant sac --steps 100000 --seed 0
uv run adroit-pen train --variant modified --steps 100000 --seed 0 `
  --offline-dataset datasets\adroit_pen_offline.npz
```

Esta reconstrução não inicia um benchmark longo. Os testes de treino executam somente dois
passos por variante para verificar a integração do agente, buffer, hooks e métrica de sucesso.

## Comparação entre variantes

O dataset Minari `D4RL/pen/cloned-v2` tem metadados para o mesmo ambiente denso e 500 mil
transições. Após convertê-lo para o formato `ReplayBuffer` do projeto em
`datasets\adroit_pen_cloned.npz`, execute:

```powershell
uv run adroit-pen compare --steps 230000 --seeds 0 1 `
  --offline-dataset datasets\adroit_pen_cloned.npz `
  --dataset-metadata datasets\minari\D4RL\pen\cloned-v2\data\metadata.json `
  --name adroit_pen_230k_2seeds `
  --out runs\adroit_pen_230k_2seeds `
  --report reports\adroit_pen_230k_2seeds `
  --workers 2
```

Por padrão são executadas quatro combinações (SAC e modified para cada semente). O treinador grava
`progress.json` por execução e `experiment_progress.json` no diretório principal, imprime
progresso a cada avaliação (5 mil passos) e mantém checkpoints retomáveis a cada 25 mil
interações. O relatório agregado e as curvas são gerados somente depois de todas as
execuções completarem; uma nova chamada com os mesmos argumentos retoma checkpoints e pula
execuções já concluídas com a mesma configuração.

### Ablação de LayerNorm na comparação de 230 mil passos

Para acrescentar `modified_no_layer_norm` à comparação já concluída com sementes 0 e 1,
sem repetir as quatro execuções existentes, rode da raiz deste subprojeto:

```powershell
uv run adroit-pen compare --variants sac modified modified_no_layer_norm `
  --steps 230000 --seeds 0 1 `
  --offline-dataset datasets\adroit_pen_cloned.npz `
  --dataset-metadata datasets\minari\D4RL\pen\cloned-v2\data\metadata.json `
  --name adroit_pen_230k_2seeds `
  --out runs\adroit_pen_230k_2seeds `
  --report reports\adroit_pen_230k_2seeds `
  --workers 2
```

O harness verifica que o experimento existente tem os mesmos parâmetros e sementes, amplia
seu manifesto para incluir a ablação, pula as execuções `sac` e `modified` já concluídas e
executa somente as duas sementes de `modified_no_layer_norm`. Ao final, atualiza o relatório
e as curvas com as três variantes.
