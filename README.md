# EA_path_finding

O projeto usa mapas e cenários do Moving AI para planejar e visualizar rotas.
A interface original está em `main.py` e o benchmark original em `benchmark.py`.

## Experimentos com obstáculos dinâmicos

O módulo [NSGA-II para ambientes estáticos e dinâmicos](experiments/nsga2-pathfinding/README.md)
tem uma interface de linha de comando e dependências próprias. Ele compara
três estratégias de resposta e oferece posicionamento aleatório ou direcionado
dos obstáculos. Cada configuração pode compartilhar o mesmo plano de mudanças
entre as estratégias avaliadas.

O teste rápido abaixo usa o mapa e o cenário de Berlim que já estão neste
repositório. Na raiz do repositório, com Python 3.11 ou posterior:

```powershell
cd experiments/nsga2-pathfinding
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[test]'
.\.venv\Scripts\python.exe -m src.main experiment --config configs/experiments-berlin-smoke.yaml
```

O resultado fica em `experiments/nsga2-pathfinding/results/experiments-berlin-smoke/`.
Cada execução do comando cria uma pasta com o relatório, as tabelas, os planos
e as figuras do lote.
