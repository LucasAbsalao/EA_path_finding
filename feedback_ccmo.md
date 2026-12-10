# Análise do CCMO em relação ao pseudocódigo (`ccmo.md`)

**Em partes sim, mas há uma diferença importante na forma como o código implementa as linhas 12 e 15 do [ccmo.md](ccmo.md) — e é exatamente ela que gera o número `860`.**

---

## 1. Por que o relatório mostra `860` avaliações no CCMO vs `1200` nos NSGA-II

### A coluna `Avaliações` do `report.md` conta apenas a população principal
O CCMO mantém **duas populações** ([src/algorithms/ccmo.py](src/algorithms/ccmo.py)): a **principal** (no mapa atual) e a **auxiliar** (no mapa original).  
A tabela do `report.md` exibe apenas `evaluations` da população principal (`860`). No [summary.csv](results/experiments-berlin-256/20261210T041120Z-7jz1h8b_/summary.csv), vê-se que o CCMO na verdade executou **mais avaliações no total**:
- **População principal (`evaluations`):** `860`
- **População auxiliar (`auxiliary_evaluations`):** `1200`
- **Total (`total_evaluations`):** **`2060`** (contra `1200` dos NSGA-II — por isso o CCMO também faz mais chamadas de A*, ~735 vs ~630, e leva mais tempo).

### Conta exata do `860`
Em cada geração `2..30`, o CCMO gera metade dos filhos (`population // 2 = 20`) em cada população e tenta cruzar os lotes entre os dois mapas:

```python
current_paths = current_children + [
    route for route in original_children if validate_path(search.grid, route, start, goal)
]
```

Como as mudanças nas gerações 10 e 20 adicionaram obstáculos (`action: add`) que bloquearam **100% das rotas antigas**, quase nenhuma rota vinda da população original passa no `validate_path` a partir da geração 10:
- **Geração 1 (inicialização):** `40`
- **Gerações 2 a 9 (8 gerações, mapa atual == original):** `20 + 20 = 40` por geração → `8 × 40 = 320`
- **Geração 10 (1ª mudança, 100% bloqueadas):** `40` novos na renovação (`renew_population`) + `20` filhos atuais (`0` dos originais válidos) → `60`
- **Gerações 11 a 19 (9 gerações):** `20` filhos atuais (`0` dos originais válidos) → `9 × 20 = 180`
- **Geração 20 (2ª mudança, 100% bloqueadas):** `40` novos na renovação + `20` filhos atuais (`0` dos originais válidos) → `60`
- **Gerações 21 a 30 (10 gerações):** `20` filhos atuais (`0` dos originais válidos) → `10 × 20 = 200`

$$\text{Total principal} = 40 + 320 + 60 + 180 + 60 + 200 = \mathbf{860}$$

*(Na linha 766 aparece `864` porque, ao longo das 21 gerações após `g=10`, 4 rotas vindas da população original desviaram por acaso dos novos obstáculos e passaram no `validate_path`.)*

Já na **população auxiliar** (mapa original), como só houve adição de obstáculos, toda rota válida no mapa atual continua válida no mapa original — por isso ela recebe sempre `20 + 20 = 40` rotas por geração (`40 + 29 × 40 = 1200`).

---

## 2. Comparação com o pseudocódigo (`ccmo.md`)

### O que bate com o pseudocódigo
- **Geração de `N/2` filhos por população** (`ccmo.md` L7–L10 ↔ `src/algorithms/ccmo.py` L88–L90): `Off1` tem 20 filhos (População 1) e `Off2` tem 20 filhos (População 2).
- **Duas populações evoluindo em paralelo** (`ccmo.md` L12–L19 ↔ `src/algorithms/ccmo.py` L92–L102): cada população avalia os filhos no seu próprio mapa, o que naturalmente faz o **total de avaliações** (`860 + 1200 = 2060`) ser maior que o de um NSGA-II de uma população (`1200`).

### A diferença em relação ao pseudocódigo
No pseudocódigo (`ccmo.md` L12–L15):
```text
Populacao1 <- populacao1 U off1 U off2
Avaliar a Populacao 1 com base no mapa com novos obstáculos
```
Ele une **todo** `off2` em `Populacao1` e avalia tudo no mapa atual.

Já na implementação (`src/algorithms/ccmo.py` L92–L94):
```python
current_paths = current_children + [
    route for route in original_children if validate_path(search.grid, route, start, goal)
]
```
Como o motor atual só avalia rotas **viáveis** (não calcula violação de restrição `CV` para rotas que atravessam obstáculos), ele **descarta as rotas inviáveis de `off2` antes de chamar `run.evaluate(...)`**.

Isso traz dois efeitos importantes nos resultados:
1. **Na contagem:** as rotas de `off2` que colidiram com os novos obstáculos não são contabilizadas em `evaluations` da População 1 — fazendo ela parecer ter "menos avaliações" (`860` vs `1200`), quando na verdade ela apenas **descartou quase todo `off2`** na checagem de viabilidade.
2. **Na dinâmica evolutiva:** depois da geração 10, como quase 100% das rotas do mapa original (`off2`) batem em algum obstáculo novo, a População 2 **quase não transfere rotas válidas para a População 1**, e a População 1 passa a evoluir efetivamente só `N/2 = 20` filhos por geração (`off1`).

---

## 3. Outro ponto relevante (que explica o HV alto do CCMO no relatório)
O pseudocódigo em [ccmo.md](ccmo.md) não prevê reinicialização na mudança de mapa, mas em [src/algorithms/ccmo.py](src/algorithms/ccmo.py) (L48–L60) a função `renew_population` preenche **todas as vagas perdidas** (`missing = population - len(survivors)`) com novos imigrantes do A* ponderado.  
Como 100% das rotas foram bloqueadas nas gerações 10 e 20, o CCMO fez um **restart de 100% (40 imigrantes por mudança)** — fazendo `80` chamadas de A* de reparo contra `50` no `adaptive` e `26` no `fixed` (ver [summary.csv](results/experiments-berlin-256/20261210T041120Z-7jz1h8b_/summary.csv)). Ou seja, o bom HV dele veio muito mais dessa renovação de 100% na transição do que da transferência de rotas da População 2.
