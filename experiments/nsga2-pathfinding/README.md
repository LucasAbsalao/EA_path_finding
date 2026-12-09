# nsga2-pathfinding

Projeto acadêmico de Computação Evolucionária para planejamento multiobjetivo de caminhos.
O A* calcula rotas de menor comprimento e conecta os waypoints das soluções
avaliadas pelo NSGA-II em mapas estáticos e com alterações programadas.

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

### Cromossomo e viabilidade

O cromossomo contém seis inteiros, `(x₁, y₁, x₂, y₂, x₃, y₃)`. O
decodificador chama o A* existente para conectar a origem aos três waypoints
na ordem do cromossomo e depois ao destino. Cada junção aparece uma vez na
trajetória. Waypoints consecutivos coincidentes, inclusive com os extremos,
geram segmentos de custo zero, o que permite representar trajetórias com
menos de três células internas.

Coordenadas inválidas, células bloqueadas, trechos desconectados e rotas que
revisitam uma célula geram violação `G = 1` e objetivos infinitos. Rotas viáveis
têm `G = 0`. A exigência de trajetórias simples evita reduzir artificialmente a
exposição média repetindo células distantes dos obstáculos. Um par de extremos
bloqueados ou desconectados encerra o comando com erro de entrada.

### Objetivos de minimização

Seja `P = (p₀, …, pₘ)` uma rota válida com `m` movimentos e `Δᵢ = pᵢ − pᵢ₋₁`.

| Objetivo | Definição |
| --- | --- |
| **f1 · Comprimento** | `f1(P) = Σᵢ₌₁…ₘ ‖Δᵢ‖₂`. Um passo ortogonal custa 1 e uma diagonal custa √2. |
| **f2 · Proximidade a obstáculos** | `f2(P) = [Σᵢ₌₀…ₘ 1 / (1 + d(pᵢ))] / (m + 1)`, onde `d(p) = minᵦ∈B ‖p − b‖₂` e `B` contém as células `@`, `O` e `T` da grade. Se `B` for vazio, `f2(P) = 0`. |
| **f3 · Mudanças de direção** | Numere as oito direções consecutivas de 0 a 7, começando em `(1, 0)` e seguindo por `(1, 1)`. Se `kᵢ` é o índice da direção de `Δᵢ` e `aᵢ = abs(kᵢ₊₁ − kᵢ)`, então `f3(P) = Σᵢ₌₁…ₘ₋₁ min(aᵢ, 8 − aᵢ)`. Cada unidade equivale a 45° de mudança. Rotas com menos de dois movimentos têm `f3(P) = 0`. |

A distância a obstáculos é calculada uma vez por mapa com a transformada de
distância euclidiana do SciPy. O contorno externo e as transições entre solo
e água seguem as regras de movimento do A*. A penalidade `f2` usa os símbolos
bloqueados presentes na grade. Valores menores representam rotas mais curtas,
menos expostas ou mais suaves, respectivamente.

### População, evolução e arquivo

- A inicialização combina três waypoints espaçados na rota A* direta, outras
  amostras ordenadas dessa rota e trios sorteados na componente conexa da
  origem. Os trios aleatórios são ordenados pela projeção no eixo origem–destino.
- O NSGA-II do pymoo usa torneio binário por dominância e crowding distance,
  seguido de sobrevivência por frentes de dominância e crowding distance.
  O cruzamento ocorre com probabilidade 0,9 por par de pais. Quando ocorre,
  cada par `(x, y)` é trocado entre os pais com probabilidade 0,5. A mutação
  tenta substituir cada waypoint com probabilidade 1/3. A nova célula é um
  vizinho legal com probabilidade 0,75, quando disponível, ou vem da componente
  conexa da origem.
- A inicialização e o acasalamento priorizam candidatos com trajetórias
  distintas. O acasalamento gera até o dobro dos candidatos necessários e
  compara as rotas com as da população e com as já selecionadas na rodada.
  Duplicatas podem completar a população ou sobreviver à seleção elitista.
- O arquivo de Pareto considera todas as rotas viáveis avaliadas, inclusive
  aquelas descartadas pela seleção da população. Um vetor domina outro se
  for menor ou igual em todos os objetivos e estritamente menor em pelo menos
  um. O arquivo guarda um cromossomo por sequência de células, inclusive
  rotas distintas com o mesmo vetor de objetivos.

### Artefatos

O exemplo escreve em `results/static/`:

- `solutions.csv` contém as soluções não dominadas, os três objetivos e as
  coordenadas dos waypoints e da rota codificadas em JSON.
- `routes.png` mostra até três rotas distintas. A escolha prioriza o mínimo
  de cada objetivo e completa as vagas com outras rotas da fronteira.
- `pareto.png` mostra as três projeções bidimensionais da fronteira calculada
  nos três objetivos. As rotas destacadas usam as mesmas cores do mapa.
- `history.csv` registra avaliações totais e viáveis, novas rotas, rotas
  distintas e duplicadas, tamanho do arquivo de Pareto e mínimos e médias
  dos três objetivos na população viável. A diversidade é a razão entre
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
direcionado, uma execução de referência com a estratégia `continuous` usa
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

Antes do primeiro torneio no novo mapa, o experimento mede quais trajetórias
antigas deixaram de ser válidas, incluindo diagonais bloqueadas. Depois
recria o decodificador, invalida o cache da componente conexa, recalcula as
penalidades e esvazia o cache de objetivos. O avaliador do pymoo recebe
novos objetos `Population` com todos os cromossomos da população anterior,
o que descarta os objetivos, as restrições, o CV em cache e os metadados de
sobrevivência do mapa anterior. A seleção de sobrevivência do NSGA-II
recalcula rank e crowding distance com os novos valores antes da geração
seguir. O arquivo de Pareto anterior expira e o novo começa com as soluções
avaliadas no novo mapa, incluindo os pais reavaliados. Uma mudança sem
edições segue sem reavaliação ou renovação.

### Resultados dinâmicos

O exemplo grava os seguintes arquivos em `results/dynamic/`.

- `schedule.json` registra o plano reutilizável.
- `changes.csv` registra geração, intensidade configurada, células candidatas,
  alvo, obstáculos adicionados e removidos, fração real alterada, total e
  taxa de rotas antigas bloqueadas, total de reavaliações, pais viáveis e
  tempo de processamento da transição em segundos. A taxa usa a união das
  trajetórias distintas da população e do arquivo de Pareto antes da mudança.
  Fica vazia quando não há trajetórias antigas. Uma trajetória bloqueada pode
  corresponder a um cromossomo viável se o A* conseguir redirecioná-la.
  O tempo inclui comparação, reavaliação e seleção de sobrevivência. A
  geração do plano e a gravação dos arquivos ocorrem fora desse intervalo.
- `history.csv` inclui as reavaliações nas contagens acumuladas. A diversidade
  de avaliações conta pares distintos de rota e versão ativa do mapa. Médias
  e mínimos ficam vazios nas gerações sem pais sobreviventes viáveis.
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
| Contínua (`continuous`) | `r = 0`. Todos os cromossomos dos pais seguem para o torneio após reavaliação. |
| Híbrida fixa (`fixed`) | `r = 0,30`. Preserva os 70% restantes, sujeitos a arredondamento. |
| Híbrida adaptativa (`adaptive`) | `r = 0,10 + 0,50 × I`. A taxa varia de 10% a 60%. |

`I` é a fração de trajetórias distintas da primeira frente viável (`rank = 0`)
da população anterior que ficaram inválidas no novo mapa. A verificação
usa a geometria anterior, incluindo as células laterais de diagonais, antes
que o A* tente redirecionar o cromossomo. Clones da mesma rota contam uma
vez. Uma frente vazia usa `I = 0`, com denominador zero registrado no CSV.
Essa medida difere da taxa geral de rotas bloqueadas, que inclui as
trajetórias da população e do arquivo anterior.

Todas as estratégias reavaliam os `N` pais. As reinicializações preservam
`N − k` pais pela seleção de sobrevivência do NSGA-II no mapa novo, que
prioriza viabilidade e usa frentes de dominância e crowding distance.
Aqui `k` é `N × r` arredondado ao inteiro mais próximo, com metades para
cima. Os `k` novos indivíduos são gerados pela amostragem híbrida existente,
que prefere rotas distintas das preservadas. Pais preservados e novos
indivíduos formam uma população de tamanho `N`, com rank e crowding
recalculados antes do torneio. As três versões usam o mesmo A* para
redecodificar e redirecionar rotas. Um waypoint bloqueado pode inviabilizar
o cromossomo original.

### Orçamento e custo de reparo

Cada geração usa `N` avaliações para indivíduos novos, incluindo a população
inicial na geração 1. Na geração da mudança, os `k` indivíduos da reinicialização
consomem parte dessa cota e os operadores evolutivos geram `N − k` descendentes.
As `N` reavaliações obrigatórias dos pais são cobradas à parte para todas as
versões. Com `G` gerações e `M` eventos com edições, cada execução usa exatamente
`N × (G + M)` avaliações. O arquivo anterior expira para que seu tamanho
variável não consuma parcelas diferentes desse orçamento.

O orçamento conta indivíduos processados pelo avaliador do pymoo. A
decodificação de candidatos na amostragem e no acasalamento pode consultar
o A* antes da avaliação dos objetivos. `changes.csv` registra o número de
chamadas ao A* sem acerto de cache (`repair_astar_calls`) e o tempo total de
decodificação (`repair_seconds`) no novo mapa durante a transição. A medição
inclui a rota A* direta, os pais e os candidatos a novos indivíduos,
incluindo consultas que acertam o cache. Exclui a geração posterior de
descendentes, o pré-cálculo da distância a obstáculos e a escrita dos
artefatos. O tempo total da transição continua em `processing_seconds`.

### Resultado da demonstração

`configs/compare.yaml` usa o mapa sintético, população 40, 24 gerações,
seed de evolução 42, seed ambiental 123 e mudanças nas gerações 10 e 20.
Na execução de demonstração, cada estratégia usou 1.040 avaliações e
terminou com 40 indivíduos viáveis.

| Estratégia | Renovados nas gerações 10 / 20 | Rotas na fronteira final | Menor f1 | Menor f2 | Menor f3 | Chamadas ao A* nas transições |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Contínua | 0 / 0 | 11 | 10,00000 | 0,32946 | 3 | 124 |
| Fixa | 12 / 12 | 17 | 9,41421 | 0,32811 | 2 | 340 |
| Adaptativa | 22 / 13 | 17 | 9,41421 | 0,32946 | 2 | 365 |

Os mínimos são calculados separadamente na fronteira final. O tamanho da
fronteira conta trajetórias distintas. A demonstração usa um mapa e um
par de seeds, portanto descreve apenas essa execução. As medições em
segundos variam conforme a máquina e a carga local. O orçamento iguala
avaliações de objetivos e permite custos diferentes de decodificação.

`results/compare/summary.csv` reúne os resultados comparáveis.
`schedule.json` registra o plano compartilhado. Cada estratégia tem seus
próprios `changes.csv`, `history.csv` e `solutions.csv`.

## Lote de experimentação acadêmica

Instale o projeto com o extra de testes descrito acima. Baixe os dois
arquivos oficiais da coleção Dragon Age: Origins e extraia `arena.map` e
`arena.map.scen` em `data/movingai/dao-arena/`. Os arquivos de benchmark
ficam fora do Git. [Mapa oficial](https://movingai.com/benchmarks/dao/arena.map.zip) ·
[Cenários oficiais](https://movingai.com/benchmarks/dao/arena.map-scen.zip) ·
[Catálogo Dragon Age: Origins](https://movingai.com/benchmarks/dao/index.html)

```console
python -m pytest
python -m src.main experiment --config configs/experiments-smoke.yaml
python -m src.main experiment --config configs/experiments.yaml
```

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
O lote exige que o nome e as dimensões de cada cenário correspondam ao
mapa em sua resolução original. O comando `validate` continua disponível
para cenários que exigem redimensionamento.

### Hipervolume

O hipervolume é calculado pelo indicador `HV` do pymoo sobre o arquivo
não dominado observado ao fim de cada geração no mapa vigente. Os três
objetivos são os mesmos da seção de NSGA-II estático. Seja `C = largura × altura`.
A normalização usa limite inferior zero em cada eixo e divide os valores
originais por estes limites superiores:

| Eixo | Limite superior | Motivo |
| --- | --- | --- |
| f1 | `√2 × max(1, C − 1)` | Uma rota simples faz no máximo `C − 1` passos. |
| f2 | `0,5` | Em uma célula viável, a distância ao obstáculo mais próximo é pelo menos 1. |
| f3 | `4 × max(1, C − 2)` | Há no máximo `C − 2` mudanças, cada uma de até quatro unidades de 45°. |

A referência normalizada é **`[1.1, 1.1, 1.1]`**, conforme registrada no
JSON. A margem mantém a
referência acima dos limites normalizados. Uma frente vazia recebe HV zero.
O HV é um volume dominado em unidades normalizadas, com teto de 1,331.
Compare valores somente quando os limites e o ponto de referência
coincidirem. Os limites são analíticos e podem comprimir a variação de
comprimento e suavidade em grades grandes. Interprete o HV junto aos
objetivos originais. O comprimento de referência do Moving AI é uma medida
do mapa inicial, e as frentes exportadas são aproximações observadas.
[Indicador de hipervolume do pymoo](https://pymoo.org/misc/indicators.html#hypervolume)

### Artefatos e leitura das métricas

Cada comando cria uma pasta única sob `output_dir`. A raiz contém
`requested_config.yaml`, um `config.yaml` com caminhos para as cópias
arquivadas em `inputs/`, e os planos compartilhados em `schedules/`.
`runs/` contém uma pasta por cenário, algoritmo e seed. Cada uma retém o
YAML efetivo, uma cópia exata do plano, os arquivos de resultados e o
mapa com até três rotas da frente final. O YAML individual pode ser
reexecutado com `python -m src.main dynamic --config CAMINHO/config.yaml`.

| Arquivo | Conteúdo |
| --- | --- |
| `summary.csv` | Uma linha por execução, com mínimos separados dos objetivos na frente final, HV, viabilidade, avaliações, buscas A* e tempo. |
| `generations.csv` | Séries por geração, número de indivíduos viáveis e de trajetórias distintas, médias e mínimos dos objetivos na população viável, HV e revisão do mapa. |
| `changes.csv` | Impacto sobre rotas antigas e sobre a primeira frente, renovação, custo de reparo e HV antes, ao fim da geração da mudança e cinco gerações depois na mesma revisão. |
| `pareto_solutions.csv` | Rotas não dominadas por execução e geração, com objetivos em unidades originais e rota e waypoints em JSON. |
| `metadata.json` | Identificadores dos cenários e seeds, hashes dos insumos e dos planos, versão do código e das dependências, escala e referência do HV. |

O tempo de execução mede a otimização e o monitoramento. Exclui o
planejamento ambiental, o cálculo posterior do HV e a escrita de
artefatos. A contagem acumulada de A* inclui a rota direta, a decodificação,
o reparo e a triagem de candidatos. Acertos de cache e buscas durante o
planejamento ambiental ficam fora dessa contagem. Os contadores de reparo
em `changes.csv` descrevem apenas as transições.

Em `figures/`, os mapas antes e depois usam as mesmas edições registradas
no plano. As curvas de HV e viabilidade mostram a mediana por geração
e a faixa entre mínimo e máximo das seeds. As linhas verticais marcam
eventos programados. A comparação de Pareto projeta nos pares de objetivos
as frentes finais de cada seed. O gráfico de tempo mostra cada execução
e a mediana por estratégia e cenário. `report.md` resume os resultados
finais e as medidas de recuperação a partir dos mesmos dados.

### Limitações científicas

Este lote é descritivo. Duas instâncias de um mapa e três seeds sustentam
uma comparação inicial, com generalização limitada a outras famílias de
mapas, mudanças e orçamentos. Os algoritmos são pareados dentro de cada
cenário e seed. Os tempos dependem do hardware e da ordem de execução.
A troca de mapa redefine a viabilidade e o arquivo de Pareto, de modo que
as variações nas curvas podem refletir tanto a dificuldade da mudança
quanto a resposta da estratégia. Os mínimos dos três objetivos podem vir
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
