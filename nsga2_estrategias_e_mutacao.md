# Diferenças entre os 3 NSGA-II (`continuous`, `fixed`, `adaptive`) e Funcionamento da Mutação

Este documento explica como funcionam as três variantes de NSGA-II implementadas no projeto (`src/algorithms/full_path_nsga2.py`, `src/algorithms/response.py` e `src/algorithms/full_path_operators.py`), com foco nas diferenças entre elas e no detalhamento do operador de mutação.

---

## 1. O que os 3 NSGA-II têm em comum

As variantes **`continuous`**, **`fixed`** e **`adaptive`** compartilham **exatamente o mesmo motor evolutivo** (`run_full_path` em `src/algorithms/full_path_nsga2.py` e `src/algorithms/full_path_common.py`):

- **Representação:** cada indivíduo é uma rota completa `(p_0, p_1, ..., p_k)` conectando `start` a `goal` em grade octile.
- **Objetivos minimizados (`src/algorithms/path_problem.py`):**
  - **$f_1$ (Comprimento):** soma dos passos da rota (`1.0` ortogonal, $\sqrt{2}$ diagonal).
  - **$f_2$ (Proximidade a obstáculos):** média de $\frac{1}{1 + d_{\text{euclidiana}}(x, y)}$ ao longo das células da rota.
- **População inicial (geração 1):**
  - 1 rota mínima pura do A* (`baseline`);
  - $N - 1$ rotas amostradas via `sample_routes` (A* ponderado por proximidade de obstáculos + ruído).
- **Seleção de pais e sobrevivência:** torneio binário por `(rank, -crowding)` e seleção `RankAndCrowding` do `pymoo`.
- **Cruzamento (`crossover`, probabilidade de 80%):**
  - Se os dois pais compartilharem pontos internos em comum, sorteia um ponto coincidente e troca os sufixos (`remove_loops` elimina ciclos).
  - Se não houver ponto em comum, sorteia um ponto em cada pai e conecta ambos com A* ponderado (`weight ~ Uniform(0, 5)`, `noise = 0`).
- **Mutação (`mutate`, probabilidade de 50% por filho):** detalhada na Seção 3.
- **Orçamento por geração:** cada geração gera exatamente **$N$ novos candidatos**, mantendo a mesma cota de busca entre as três estratégias (total = $N \times \text{gerações} + \text{reavaliações}$).

> Em um mapa estático (sem mudanças), as três variantes produzem **exatamente a mesma execução**.

---

## 2. A diferença entre `continuous`, `fixed` e `adaptive`

A diferença está **exclusivamente na política de renovação da população após uma mudança no mapa** (`src/algorithms/response.py` e `renew_population` em `src/algorithms/full_path_nsga2.py`).

Quando o mapa muda em uma geração, o algoritmo verifica quantos indivíduos da população anterior (incluindo cópias da mesma rota) tiveram sua rota bloqueada e calcula o **impacto $I$**:

$$I = \frac{N - |\text{válidos}|}{N} \in [0, 1]$$

Com base em $I$, cada estratégia define a **fração-alvo $r$ de novos indivíduos ("imigrantes")** gerados via `sample_routes` no novo mapa:

| Estratégia | Fórmula da taxa $r$ | Faixa de renovação | Comportamento |
| :--- | :--- | :--- | :--- |
| **`continuous`** (Contínua) | $r = 0$ | Sempre `0%` | Não gera imigrantes. Reavalia apenas os pais que continuam viáveis no novo mapa. |
| **`fixed`** (Híbrida fixa) | $r = 0{,}30$ | Sempre `30%` | Substitui sempre 30% da população por novos imigrantes, independentemente do tamanho do impacto $I$. |
| **`adaptive`** (Híbrida adaptativa) | $r = 0{,}10 + 0{,}50 \times I$ | De `10%` a `60%` | Ajusta a renovação proporcionalmente ao impacto $I$: renova `10%` se $I = 0$, `30%` se $I = 0{,}4$ (empate com `fixed`) e `60%` se $I = 1$. |

### Passo a passo da transição na geração da mudança

1. **Cálculo de imigrantes:** $\text{immigrants} = \lfloor N \cdot r + 0{,}5 \rfloor$ (arredondamento com metade para cima).
2. **Reavaliação dos sobreviventes:** todas as rotas anteriores que continuam válidas são reavaliadas no novo mapa (pois $f_2$ muda com os novos obstáculos) e filtradas por `RankAndCrowding` para até $N - \text{immigrants}$ vagas.
3. **Geração de imigrantes:** `sample_routes` gera `immigrants` novas rotas usando A* ponderado + ruído no novo mapa.
4. **Rota direta de referência (`baseline`):** em **todas as três estratégias** (inclusive `continuous`), se o novo caminho mínimo do A* não estiver entre sobreviventes nem imigrantes, ele é inserido como 1 candidato extra (`reference_candidates = 1`). Assim, mesmo na `continuous`, se 100% das rotas forem bloqueadas, a busca não morre — ela recomeça a partir da nova `baseline`.
5. **Ajuste da cota de descendentes (`offspring`) na geração da mudança:**
   $$\text{offspring\_count} = N - \text{immigrants} - \text{reference\_candidates}$$
   - **`continuous`:** quase toda a cota $N$ da geração vai para cruzamento/mutação (poucas chamadas A* na transição, mas menor diversidade imediata quando muitas rotas são bloqueadas).
   - **`fixed`:** 30% da cota vai para imigrantes via A* e ~70% para descendentes.
   - **`adaptive`:** entre 10% e 60% da cota vai para imigrantes e o restante (90% a 40%) para descendentes, reagindo à severidade da mudança.

### Resumo do trade-off

- **`continuous`:** mais rápida e preserva ao máximo a população anterior, mas sofre quando o impacto é alto (ex.: 100% bloqueadas, ficando apenas com a `baseline` para reconstruir toda a frente via cruzamento/mutação) ou quando obstáculos são removidos ($I = 0$) e novos corredores não são explorados.
- **`fixed`:** garante diversidade constante em qualquer evento, mas pode desperdiçar população útil quando $I$ é baixo ou renovar menos que o ideal quando $I$ é muito alto.
- **`adaptive`:** equilibra preservação e exploração — injeta no mínimo 10% mesmo quando $I = 0$ (útil em remoções de obstáculos) e aumenta até 60% quando a mudança destrói toda a população anterior ($I = 1$).

---

## 3. Como funciona a Mutação (`mutate`)

A mutação está implementada em `mutate` (`src/algorithms/full_path_operators.py`) e é aplicada a cada filho gerado em `_offspring` (`src/algorithms/full_path_nsga2.py`) com **probabilidade de 50%** (`rng.random() < 0.5`).

Em vez de perturbar coordenadas soltas (o que quebraria a conectividade na grade), a mutação **escolhe um subtrecho da rota e o replaneja usando A\* ponderado**.

### Etapa 1 — Escolha do subtrecho (`path[i]` até `path[j]`)
1. Se `len(path) <= 3`, a rota é muito curta e retorna sem alteração.
2. Calcula o tamanho do vão (`span`):
   $$\text{span} \sim \text{UniformInt}\Big(2,\; \min\big(\text{len(path)} - 1,\; \max(6,\; \lfloor\text{len(path)} / 3\rfloor)\big)\Big)$$
   Ou seja, o trecho replanejado tem pelo menos 2 passos e pode chegar a cerca de **1/3 da rota** (ou até 6 passos em rotas curtas).
3. Sorteia o ponto inicial $i \in [0, \text{len(path)} - \text{span} - 1]$ e define $j = i + \text{span}$.

### Etapa 2 — Escolha do regime de mutação (3 modos)
A função sorteia `mode = rng.random()` e escolhe um de **três regimes distintos**, cada um focado em um aspecto da otimização multiobjetivo:

| Regime | Probabilidade | `weight` (peso de obstáculo) | `noise` (ruído por passo) | Papel na evolução |
| :--- | :---: | :---: | :---: | :--- |
| **1. Encurtamento (A\* puro)** | **35%** (`mode < 0.35`) | `0.0` | `0.0` | Encontra o menor caminho octile exato entre `path[i]` e `path[j]`. Elimina desvios e melhora diretamente **$f_1$ (comprimento)**. |
| **2. Afastamento de obstáculos** | **35%** (`0.35 ≤ mode < 0.70`) | `Uniform(1, 20)` | `Uniform(0, 0.5)` | Penaliza fortemente células próximas a obstáculos, empurrando o subtrecho para corredores mais abertos. Melhora diretamente **$f_2$ (proximidade a obstáculos)**. |
| **3. Exploração com ruído** | **30%** (`mode ≥ 0.70`) | `Uniform(0, 8)` | `Uniform(0.5, 2.5)` | Adiciona ruído aleatório alto ao custo de cada passo, forçando desvios alternativos e novos corredores. Aumenta a **diversidade espacial** da população. |

### Etapa 3 — Como o A\* ponderado replaneja o trecho
O trecho entre `path[i]` e `path[j]` é obtido por `search.weighted(path[i], path[j], weight, noise, rng)`. Dentro do A*, o custo acumulado $g$ de cada passo para um vizinho $(x, y)$ recebe:

$$\text{custo\_extra}(x, y) = \text{weight} \times \frac{1}{\max(d_{\text{taxicab}}(x, y), 1)} + \text{Uniform}(0, 1) \times \text{noise}$$

- $d_{\text{taxicab}}(x, y)$ é a distância Manhattan até o obstáculo mais próximo (pré-calculada por mapa). Células coladas em obstáculos têm penalidade `1.0`, que cai conforme se afastam.
- Como $\text{custo\_extra} \ge 0$, a heurística octile do A* continua admissível.

### Etapa 4 — Emenda, remoção de laços e validação
1. O novo subtrecho substitui o antigo:
   ```python
   candidate = remove_loops(path[:i] + segment + path[j + 1:])
   ```
2. `remove_loops` elimina qualquer ciclo caso o novo segmento volte a passar por uma célula já visitada antes de `i` ou depois de `j`.
3. Se `segment` for `None`, retorna a rota original. No NSGA-II, `_offspring` ainda confirma `validate_path(...)` e, se inválida, mantém o pai original.

---

### Nota rápida: diferença da mutação no CCMO
No motor **CCMO** (`src/algorithms/ccmo.py`), `mutate` é chamado com `noise_only=True`, o que fixa o comportamento apenas no modo de **ruído puro** (`weight = 0.0` e `noise ~ Uniform(0.5, 2.5)`), seguindo o pseudocódigo de `ccmo.md`. Além disso, se a rota for inviável (`CV > 0`) e `path[i]` ou `path[j]` cair em um obstáculo, `mutate` escolhe automaticamente extremidades transitáveis ao longo da rota, permitindo reparar trechos bloqueados.
