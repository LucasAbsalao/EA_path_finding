# nsga2-pathfinding

Projeto acadêmico de Computação Evolucionária para planejamento multiobjetivo de caminhos.
O NSGA-II evolui rotas completas em mapas estáticos e com alterações programadas.
O A* gera a rota de referência e alternativas para os operadores evolutivos.

## Instalação

Use Python 3.11 ou posterior. A partir da raiz do repositório, no Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e '.[test]'
```

No Linux ou macOS, ative o ambiente com `source .venv/bin/activate`.
Matplotlib renderiza as rotas e a fronteira de Pareto. O experimento estático usa
NumPy, SciPy, PyYAML e pymoo. Pandas faz parte do ambiente do projeto. pytest é
instalado com o extra `test`. O parser e o A* usam a biblioteca padrão.

## Execução

```console
python -m src.main demo
python -m src.main validate --map data/demo/demo.map --scenario data/demo/demo.scen
python -m src.main static --config configs/static.yaml
python -m src.main dynamic --config configs/dynamic.yaml
python -m src.main compare --config configs/compare.yaml
python -m pytest
```

O comando `demo` salva a grade, os obstáculos, os extremos e a rota em
`results/demo.png`. Use `--show` para abrir a janela do Matplotlib ou
`--output CAMINHO` para escolher outro arquivo. O mapa e os dois cenários
incluídos em `data/demo/` são exemplos sintéticos deste projeto. As distâncias
de referência são `6 + 3√2` e `2 + √2`, arredondadas a oito casas decimais.

Para validar dados oficiais, obtenha o par correspondente no
[catálogo Moving AI](https://movingai.com/benchmarks/grids.html) e informe os
dois caminhos. `data/movingai/` é o diretório reservado para cópias locais.

```console
python -m src.main validate --map CAMINHO.map --scenario CAMINHO.scen
```

## NSGA-II em mapa estático

O YAML define `map`, `start`, `goal` e `output_dir`. Os caminhos relativos são
resolvidos a partir da pasta do YAML. Origem e destino são pares inteiros
`[x, y]`. As opções `population`, `generations` e `seed` têm valores padrão 40,
30 e 42. A geração 1 registra a população inicial. O exemplo usa o primeiro
par de origem e destino do cenário sintético incluído.

### Representação e viabilidade

Cada indivíduo guarda a sequência completa de células da origem ao destino.
Os operadores removem ciclos e validam os passos, incluindo as duas células
laterais de uma diagonal. Rotas simples evitam que uma célula repetida altere
artificialmente a exposição média. Extremos bloqueados ou desconectados
encerram o comando com erro de entrada.

### Objetivos de minimização

Seja `P = (p₀, …, pₘ)` uma rota válida com `m` movimentos e `Δᵢ = pᵢ − pᵢ₋₁`.

| Objetivo | Definição |
| --- | --- |
| **f1 · Comprimento** | `f1(P) = Σᵢ₌₁…ₘ ‖Δᵢ‖₂`. Um passo ortogonal custa 1 e uma diagonal custa √2. |
| **f2 · Proximidade a obstáculos** | `f2(P) = [Σᵢ₌₀…ₘ 1 / (1 + d(pᵢ))] / (m + 1)`, onde `d(p) = minᵦ∈B ‖p − b‖₂` e `B` contém as células `@`, `O` e `T` da grade. Se `B` for vazio, `f2(P) = 0`. |

A distância a obstáculos é calculada uma vez por mapa com a transformada de
distância euclidiana do SciPy. O contorno externo e as transições entre solo
e água seguem as regras de movimento do A*. A penalidade `f2` usa os símbolos
bloqueados presentes na grade. Valores menores representam rotas mais curtas,
e menos expostas, respectivamente.

### População, evolução e arquivo

- A população inicial inclui a menor rota do A* e rotas completas geradas
  variando pesos de proximidade e ruído no custo por passo. A busca ponderada
  usa distância Manhattan aos obstáculos para explorar alternativas. A
  avaliação do objetivo f2 continua usando distância euclidiana.
- O NSGA-II usa torneio binário por rank e crowding distance e sobrevivência
  elitista pelas frentes de Pareto. O cruzamento de trechos ocorre com
  probabilidade 0,8 por par. A mutação recalcula um subtrecho com A* com
  probabilidade 0,5 por descendente.
- O arquivo de Pareto considera as rotas viáveis avaliadas, inclusive as
  descartadas pela seleção da população. Guarda uma entrada por rota distinta
  e pode conter rotas diferentes com os mesmos valores de objetivos.

### Artefatos

O exemplo escreve em `results/static/`:

- `solutions.csv` contém as soluções não dominadas, os dois objetivos e as
  coordenadas da rota codificadas em JSON.
- `routes.png` mostra até três rotas distintas. A escolha prioriza o mínimo
  de cada objetivo e completa as vagas com outras rotas da fronteira.
- `pareto.png` mostra a fronteira de Pareto nos eixos f1 e f2. As rotas
  destacadas usam as mesmas cores do mapa.
- `history.csv` registra avaliações totais e viáveis, novas rotas, rotas
  distintas e duplicadas, tamanho do arquivo de Pareto e mínimos e médias
  dos dois objetivos na população viável. A diversidade é a razão entre
  rotas distintas e indivíduos viáveis na população de cada geração.

## NSGA-II em ambiente dinâmico

O comando `dynamic` usa os mesmos campos do experimento estático e acrescenta
`environment`. A configuração de demonstração aplica a primeira mudança
no início da geração 10 e a segunda no início da geração 20. A geração 1
corresponde à população inicial.

```yaml
environment:
  seed: 123
  changes:
    - generation: 10
      action: add
      intensity: moderada
    - generation: 20
      action: toggle
      intensity: forte
      region: [2, 1, 10, 7]
```

- `add` transforma células transitáveis em árvores (`T`). `remove` transforma
  obstáculos (`@`, `O`, `T`) em solo (`.`). `toggle` faz a operação
  correspondente ao estado de cada célula.
- Opcionalmente, `region: [x0, y0, x1, y1]` limita as candidatas ao retângulo
  com início inclusivo e fim exclusivo. O retângulo deve estar dentro do
  mapa. Origem e destino ficam fora de todas as listas de candidatas.
- Opcionalmente, `block_size` (inteiro `≥ 1`, padrão `1`) define o lado do
  bloco quadrado aplicado em cada ponto sorteado ou direcionado (por exemplo,
  `block_size: 3` gera blocos `3×3` centrados no ponto). Apenas células
  candidatas disponíveis entram no bloco; quando o orçamento restante é menor
  que o bloco, selecionam-se as células mais próximas do centro. Se um bloco
  desconectar origem e destino, o bloco inteiro é revertido atomicamente.
- `leve`, `moderada` e `forte` têm como alvo 1%, 3% e 5% das células
  candidatas imediatamente antes da mudança. O alvo é arredondado para o
  inteiro mais próximo, com metades para cima. Uma região pequena pode ter
  alvo zero. As candidatas são embaralhadas sem reposição. Adições que
  desconectariam os extremos são descartadas, por isso a fração realizada
  pode ficar abaixo do alvo. O teste de conectividade também protege as
  células laterais exigidas pelas diagonais da rota.

`DynamicEnvironment` gera o plano completo antes das avaliações. A seed
ambiental é independente da seed de evolução. O comando salva as células e
os símbolos exatos em `schedule.json`. Para que versões do algoritmo recebam
as mesmas alterações, reutilize esse arquivo com `environment.schedule` no
lugar de `environment.changes` e `environment.seed`. O carregamento verifica a
identidade do mapa inicial, os extremos e a conectividade dos mapas resultantes.
Caminhos relativos são resolvidos a partir da pasta do YAML.

### Posicionamento aleatório e direcionado

`environment.placement` aceita `random` (padrão) e `targeted`. No modo
direcionado, uma execução de referência do `full_path` com a estratégia `continuous` usa
`environment.reference_seed` (padrão 0). Para planejar um evento, ela reproduz
as edições já fixadas e fornece o arquivo de Pareto ao fim da geração anterior.
O plano completo é então reutilizado por todas as estratégias e seeds medidas
para o cenário. O custo do planejamento fica fora dos tempos das execuções.

Posicionar um obstáculo prioriza células percorridas pelo maior número de
rotas distintas da frente de referência ainda válidas. A seed ambiental
decide empates. Origem, destino e conectividade seguem as mesmas regras
do modo aleatório. Quando as rotas válidas deixam de fornecer candidatas,
as edições restantes seguem a ordem sorteada. Remoções isoladas também
seguem essa ordem.

Para comparar os modos no mesmo cenário do mapa Arena:

```console
python -m src.main experiment --config configs/experiments-placement-random.yaml
python -m src.main experiment --config configs/experiments-placement-targeted.yaml
```

### Transição de geração

Antes do primeiro torneio no novo mapa, o experimento valida as rotas
existentes, descarta os pais inviáveis e recalcula os objetivos dos
sobreviventes. A seleção recalcula rank e crowding distance. O arquivo
de Pareto começa uma nova revisão com as soluções avaliadas no mapa novo.
Uma mudança sem edições segue sem reavaliação ou renovação.

### Resultados dinâmicos

O exemplo grava os seguintes arquivos em `results/dynamic/`.

- `schedule.json` registra o plano reutilizável.
- `changes.csv` registra geração, intensidade configurada, células candidatas,
  alvo, obstáculos adicionados e removidos, fração real alterada, total e
  taxa de rotas antigas bloqueadas, total de reavaliações, pais viáveis e
  tempo de processamento da transição em segundos. A taxa usa a união das
  trajetórias distintas da população e do arquivo de Pareto antes da mudança.
  Fica vazia quando não há trajetórias antigas. Os campos de população
  registram também quantos indivíduos foram bloqueados, incluindo cópias.
  O tempo inclui comparação, reavaliação e seleção de sobrevivência. A
  geração do plano e a gravação dos arquivos ocorrem fora desse intervalo.
- `history.csv` inclui as reavaliações nas contagens acumuladas. A diversidade
  de avaliações conta pares distintos de rota e versão ativa do mapa. Médias
  e mínimos são calculados na população da geração.
- `solutions.csv` contém o arquivo de Pareto no mapa final.
- `g010_before.png`, `g010_after.png`, `g020_before.png` e `g020_after.png`
  mostram os mapas antes e depois das mudanças, com as células editadas
  contornadas em laranja.

## Estratégias de resposta e comparação

Use `algorithm: continuous`, `algorithm: fixed` ou `algorithm: adaptive` no
YAML do comando `dynamic`. O padrão é `continuous`. O comando `compare`
aceita uma lista `algorithms` e executa as três opções por padrão. Ele
reutiliza o mesmo plano ambiental e a mesma seed de evolução em todas as
execuções, com uma população inicial idêntica. Cada estratégia recebe
apenas o impacto medido na mudança corrente.

| Estratégia | Fração-alvo de novos indivíduos |
| --- | --- |
| Contínua (`continuous`) | `r = 0`. Os pais viáveis são reavaliados e seguem para a seleção. |
| Híbrida fixa (`fixed`) | `r = 0,30`. |
| Híbrida adaptativa (`adaptive`) | `r = 0,10 + 0,50 × I`. A taxa varia de 10% a 60%. |

`I` é a fração dos indivíduos da população anterior cujas rotas ficaram
inválidas, incluindo cópias da mesma rota. Os CSVs registram também o
impacto sobre as rotas distintas da primeira frente, como medida separada.
O número de imigrantes é `N × r`, arredondado ao inteiro mais próximo com
metades para cima. A rota direta do A* entra como candidata se estiver
ausente entre os sobreviventes e os imigrantes.

### Orçamento e custo da transição

Cada geração avalia `N` candidatos novos, incluindo os indivíduos da
inicialização. Nos eventos, imigrantes e a rota direta do A* quando
inserida usam parte dessa cota. Os descendentes ocupam as vagas restantes.
O total da execução é `N × gerações` mais as reavaliações dos sobreviventes.
O número de reavaliações pode variar entre estratégias.

`repair_astar_calls` e `repair_seconds` registram as buscas de rota na
transição, incluindo a rota direta e a geração de imigrantes. O tempo
total da transição, incluindo validação e seleção, fica em
`processing_seconds`.

`configs/compare.yaml` executa a demonstração das três políticas no mesmo
plano de mudanças. A saída `results/compare/summary.csv` registra candidatos
novos, reavaliações e resultados finais por política. O arquivo
`schedule.json` pode ser carregado novamente no comando `dynamic`.

### CCMO com duas populações

`configs/compare.yaml` executa `continuous`, `fixed`, `adaptive` e `ccmo`.
Use `algorithm: ccmo` em um YAML do comando `dynamic` ou inclua `ccmo` na
lista `algorithms` de `compare` ou `experiment`. O CCMO exige `population`
par. `generations` inclui a inicialização, então `2001` corresponde a 2000
iterações evolutivas.

A população principal evolui no mapa atual. A auxiliar usa o mapa original
durante toda a execução e recebe mais ruído na inicialização por A*.
Cada população gera `N / 2` descendentes por torneio binário, cruzamento em
células coincidentes e mutação de trechos com A* ruidoso. As duas recebem
os dois lotes e validam cada rota transferida no mapa de destino. Quando
uma mudança abre vagas na população principal, o A* as repõe antes dos
torneios. `population.csv` contém a população principal final e
`solutions.csv`, no comparativo, contém a frente de Pareto usada nas métricas.

No CSV de comparação, `evaluations` conta as avaliações de objetivos no
mapa atual, `auxiliary_evaluations` conta as do mapa original da população
auxiliar e `total_evaluations` soma as duas. Para o CCMO, o número de novas
avaliações varia com a validade das rotas transferidas e com a reposição
após mudanças. A coluna `evaluation_budget` fica vazia para essa estratégia.

## Lote de experimentação acadêmica

Instale o projeto com o extra de testes descrito acima. Baixe os dois
arquivos oficiais da coleção Dragon Age: Origins e extraia `arena.map` e
`arena.map.scen` em `data/movingai/dao-arena/`. Os arquivos de benchmark
ficam fora do Git. [Mapa oficial](https://movingai.com/benchmarks/dao/arena.map.zip) ·
[Cenários oficiais](https://movingai.com/benchmarks/dao/arena.map-scen.zip) ·
[Catálogo Dragon Age: Origins](https://movingai.com/benchmarks/dao/index.html)

```console
python -m pytest
python -m src.main experiment --config configs/experiments-static.yaml
python -m src.main experiment --config configs/experiments-engines-dynamic.yaml
python -m src.main experiment --config configs/experiments-smoke.yaml
python -m src.main experiment --config configs/experiments.yaml
```

Os exemplos `experiments-static.yaml` e `experiments-engines-dynamic.yaml`
usam o mapa de demonstração incluído. Use `map`, `scenario` e
`scenario_lines` para selecionar outros casos. O modo padrão `dynamic`
usa `environment.changes` e compara as três respostas à mudança. Em ambos
os modos, a referência A* é calculada uma vez por cenário e revisão
efetiva do mapa, com a origem e o destino da tarefa. Os mesmos dois
objetivos avaliam as rotas do A* e do NSGA-II.

O motor de rotas completas é usado em `static`, `dynamic`, `compare` e
`experiment`. Os campos opcionais `engine: full_path` e
`engines: [full_path]` continuam válidos nos respectivos arquivos YAML.

Os CSVs do benchmark registram candidatos novos e reavaliações em
`new_candidates` e `reevaluations`. Nas linhas de eventos,
`reference_candidates` e `generated_offspring` detalham a cota.

### Cenários do lote principal

O lote principal usa as linhas físicas **41** e **81** do arquivo de
cenários, com o cabeçalho contado como linha 1. Elas correspondem aos
buckets 3 e 7 e às rotas iniciais `(11, 35) → (12, 21)` e
`(37, 20) → (10, 12)`. Foram escolhidas duas instâncias com comprimentos
de referência diferentes. As três estratégias executam cada cenário com
as seeds **11, 42 e 73**, 40 indivíduos e 30 gerações, totalizando
18 execuções. A geração 10 adiciona obstáculos em intensidade moderada.
A geração 20 alterna obstáculos em intensidade forte. A seed ambiental
123 é independente das seeds do NSGA-II.

Um plano imutável é gerado por cenário e reutilizado por todas as
estratégias e seeds desse cenário. Os planos podem diferir entre cenários
porque cada par de extremos precisa permanecer livre e conectado.
O SHA-256 do plano em cada linha dos CSVs identifica esse pareamento.
Para repetir um lote com planos já gravados, use `environment.schedules`
com um caminho para cada linha de `scenario_lines`, por exemplo
`schedules: {41: schedules/line-41.json, 81: schedules/line-81.json}`.
Os caminhos partem da pasta do YAML. O lote copia os planos preservando
seus hashes. `environment.placement` pode identificar o modo do plano salvo.
O lote exige que o nome e as dimensões de cada cenário correspondam ao
mapa em sua resolução original. O comando `validate` continua disponível
para cenários que exigem redimensionamento.

### Hipervolume

O hipervolume é calculado pelo indicador `HV` do pymoo sobre o arquivo
não dominado observado ao fim de cada geração no mapa vigente. Os dois
objetivos são os mesmos da seção de NSGA-II estático. Seja `C = largura × altura`.
A normalização usa limite inferior zero em cada eixo e divide os valores
originais por estes limites superiores:

| Eixo | Limite superior | Motivo |
| --- | --- | --- |
| f1 | `√2 × max(1, C − 1)` | Uma rota simples faz no máximo `C − 1` passos. |
| f2 | `0,5` | Em uma célula viável, a distância ao obstáculo mais próximo é pelo menos 1. |

A referência normalizada é **`[1.1, 1.1]`**, conforme registrada no
JSON. A margem mantém a
referência acima dos limites normalizados. Uma frente vazia recebe HV zero.
O HV mede a área dominada em unidades normalizadas, com teto de 1,21.
Compare valores somente quando os limites e o ponto de referência
coincidirem. Os limites são analíticos e podem comprimir a variação de
comprimento em grades grandes. Interprete o HV junto aos
objetivos originais. O comprimento de referência do Moving AI é uma medida
do mapa inicial, e as frentes exportadas são aproximações observadas.
[Indicador de hipervolume do pymoo](https://pymoo.org/misc/indicators.html#hypervolume)

### Artefatos e leitura das métricas

Cada comando cria uma pasta única sob `output_dir`. A raiz contém
`requested_config.yaml`, um `config.yaml` com caminhos para as cópias
arquivadas em `inputs/`, e os planos compartilhados em `schedules/`.
`runs/` contém uma pasta por cenário, algoritmo e seed. Cada uma retém o
YAML efetivo, uma cópia exata do plano, os arquivos de resultados, o
mapa com até três rotas da frente final e `pareto.svg` com os objetivos
f1 e f2 e a referência A*. O arquivo `pareto-index.md` reúne os links para
os gráficos individuais. Use o comando `static` ou
`dynamic` com `--config CAMINHO/config.yaml` para reexecutar o YAML
individual no modo correspondente.

| Arquivo | Conteúdo |
| --- | --- |
| `astar_reference.csv` | Uma rota de menor comprimento por cenário e revisão, com objetivos, HV, tempo de busca, nós expandidos e conferência da distância Moving AI no mapa inicial. |
| `summary.csv` | Uma linha por execução, com mínimos dos objetivos na frente final, HV, viabilidade, avaliações, buscas A*, tempo e diferenças em relação à referência. |
| `generations.csv` | Séries dos objetivos, diversidade, viabilidade, HV e comparação com a referência A* da revisão ativa. |
| `changes.csv` | Impacto, renovação e custo de transição, com HV e comparação com A* antes do evento, ao fim da geração da mudança e cinco gerações depois na mesma revisão. |
| `pareto_solutions.csv` | Rotas não dominadas por execução e geração, com objetivos em unidades originais e a rota em JSON. |
| `metadata.json` | Identificadores dos cenários e seeds, hashes dos insumos e dos planos, versão do código e das dependências, escala e referência do HV. |

Campos `vs_astar_*` registram a diferença de comprimento, a redução
percentual de cada penalidade e se alguma rota da frente domina o A*.
A redução da proximidade acompanha a diferença de comprimento
da mesma rota. Percentuais ficam vazios quando a referência vale zero.

O tempo de execução mede a otimização e o monitoramento. Exclui as buscas
do A* de referência, o
planejamento ambiental, o cálculo posterior do HV e a escrita de
artefatos. A contagem acumulada de A* inclui a rota direta e as buscas
ponderadas usadas para gerar rotas e trechos durante a evolução. As buscas
durante o planejamento ambiental ficam fora dessa contagem. Os contadores de reparo
em `changes.csv` descrevem apenas as transições.

Em `figures/`, os mapas antes e depois usam as mesmas edições registradas
no plano. As curvas de HV e viabilidade mostram a mediana por geração
e a faixa entre mínimo e máximo das seeds. As linhas verticais marcam
eventos programados. O gráfico de HV inclui a série do A*. Em cada cenário,
`pareto.svg` e `pareto.png` mostram a fronteira de atingimento de 50% por
estratégia. Para cada limite de comprimento, a curva mostra a menor
exposição alcançada por pelo menos metade das sementes. O gráfico de tempo mostra cada execução
e a mediana por estratégia e cenário. `report.md` resume os resultados
finais e as medidas de recuperação a partir dos mesmos dados.

Para comparar com um lote já concluído, acrescente `comparison_baseline`
ao YAML, apontando para a pasta que contém `metadata.json`, `summary.csv`
e `pareto_solutions.csv`. O pareamento usa cenário, estratégia e semente
e exige o mesmo mapa, população, número de gerações, planos de obstáculos
e escala 2D. Use `environment.schedules` para reaplicar os planos arquivados.
O benchmark projeta as frentes da referência em f1 e f2, sobrepõe os dois lotes
nos gráficos de Pareto e gera `paired_comparison.csv` e
`figures/paired-hv-runtime.svg` com as diferenças pareadas de hipervolume
e tempo. Os pontos do resumo mostram medianas, e os segmentos vão do
percentil 25 ao 75.

### Limitações científicas

Este lote é descritivo. Duas instâncias de um mapa e três seeds sustentam
uma comparação inicial, com generalização limitada a outras famílias de
mapas, mudanças e orçamentos. Os algoritmos são pareados dentro de cada
cenário e seed. Os tempos dependem do hardware e da ordem de execução.
A troca de mapa redefine a viabilidade e o arquivo de Pareto, de modo que
as variações nas curvas podem refletir tanto a dificuldade da mudança
quanto a resposta da estratégia. Os mínimos dos dois objetivos podem vir
de rotas diferentes.

## Leitura de benchmarks e A*

- A grade é retangular e imutável. Os pontos usam `(x, y)`, com `x` como coluna,
  `y` como linha e `(0, 0)` no canto superior esquerdo. O acesso interno é
  `rows[y][x]`. O leitor de `.map` confere o tipo `octile`, as dimensões
  positivas, o tamanho efetivo da grade e os símbolos. O leitor de `.scen`
  aceita `version 1` e `version 1.0`, exige nove campos em cada linha de dados
  e valida as dimensões, coordenadas e o comprimento de referência. Consulte a
  [especificação Moving AI](https://movingai.com/benchmarks/formats.html).
- `.`, `G` e `S` pertencem à região terrestre. `W` permite movimentos entre
  células de água. `@`, `O` e `T` são bloqueados. O custo depende da direção
  do movimento. Para uma diagonal, o destino e as duas células ortogonais
  laterais devem pertencer à mesma região transitável da origem. A classificação
  de solo e água segue as categorias de terreno e a regra octile do
  [HOG2](https://github.com/MovingAILab/hog2/blob/PDB-refactor/utils/Map.cpp).
- O A* usa uma fila de prioridade ordenada por `g + h`, com `g` como custo
  acumulado e `h` como distância octile. Para diferenças absolutas `dx` e
  `dy`, a heurística é `abs(dx - dy) + min(dx, dy) * sqrt(2)`. Esse valor é o
  menor custo na grade livre e fornece um limite inferior quando o terreno
  restringe movimentos. A busca reconstrói a rota pelos predecessores.
- A busca inclui os extremos na rota, retorna `None` quando os extremos
  válidos estão desconectados e sinaliza extremos bloqueados ou fora do mapa
  com `ValueError`. `validate_path` confere extremos e passos com as mesmas
  regras da busca. `path_length` soma 1 por passo ortogonal e √2 por diagonal,
  rejeita rotas vazias e saltos, e retorna zero para uma rota de uma célula.
- `validate` associa as linhas ao nome do arquivo de mapa, sem diferenciar
  maiúsculas de minúsculas. Linhas de outros mapas são contabilizadas como
  ignoradas. Quando as dimensões diferem, a grade é redimensionada para as
  dimensões do cenário. A célula de destino `(x, y)` recebe a célula original
  `(x * largura_original // largura_nova, y * altura_original // altura_nova)`,
  conforme a cópia de células em
  [HOG2 Map::Scale](https://github.com/MovingAILab/hog2/blob/PDB-refactor/utils/Map.cpp#L166).
  As coordenadas do cenário já correspondem à grade redimensionada.
- O comprimento é comparado com tolerância absoluta de aproximadamente
  `5e-6` unidades para admitir referências arredondadas a cinco casas
  decimais. O código de saída é `0` quando há pelo menos uma comparação
  bem-sucedida e nenhuma falha, `1` em caso de divergência, rota inviável ou
  ausência de cenários para o mapa informado, e `2` para erros de argumentos,
  leitura ou formato.

## Organização

```text
src/
├── main.py                 # demonstração, validação, otimização e experimentação
├── environment/            # grade, terrenos, parsers e plano de mudanças
├── pathfinding/            # A*, validação e comprimento
├── algorithms/             # problema, operadores, NSGA-II e respostas ao ambiente
├── experiments/            # validação, estratégias e lotes de cenários e seeds
└── visualization/          # rotas e fronteira de Pareto em Matplotlib
configs/                    # configurações dos experimentos
data/
├── demo/                   # mapa e cenários sintéticos incluídos
└── movingai/               # dados oficiais obtidos separadamente
results/                    # saídas locais ignoradas pelo Git
tests/                      # parser, busca, conectividade e comandos
pyproject.toml
.gitignore
```

O suporte de leitura cobre grades `octile` com os símbolos documentados e
cenários versão 1. O validador executa a busca separadamente para cada cenário.

