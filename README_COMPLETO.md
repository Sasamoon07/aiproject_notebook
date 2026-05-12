# 🎯 Projeto PopOut - IA 2025/2026

**Status**: ✅ COMPLETO E FUNCIONAL
**Data**: 20 de Abril de 2026
**Versão**: Final - Todos os requisitos implementados

---

## 📋 Visão Geral do Projeto

Este projeto implementa um **jogo PopOut** (variação do Connect Four) com **inteligência artificial avançada**, incluindo:

- 🎮 **Jogo PopOut completo** com interface interativa
- 🤖 **MCTS (Monte Carlo Tree Search)** configurável com análise experimental
- 🌳 **Duas Árvores de Decisão**: Iris (classificação) e PopOut (previsão de movimentos)
- 📊 **Framework de testes** para otimização de parâmetros
- 🔄 **Sistema de comparação** entre diferentes abordagens de IA

O projeto demonstra conceitos avançados de IA através de um jogo estratégico, permitindo análise experimental sistemática dos algoritmos.

---

## 🏗️ Estrutura Completa do Projeto

```
aiproject_notebook/
├── 📁 game/                        # 🎮 Tudo relacionado ao jogo PopOut
│   ├── main.py                     # Ponto de entrada do jogo
│   ├── interface.py                # Interface interativa do jogo
│   ├── board.py                    # Representação do tabuleiro 6x7
│   ├── rules.py                    # Regras e mecânica do jogo
│   └── constants.py                # Constantes do jogo
├── 📁 ai/                          # 🤖 Algoritmos de IA (usados por jogo e análise)
│   ├── mcts.py                     # MCTS configurável com UCB
│   ├── a_star.py                   # Algoritmo A* com heurística
│   ├── heuristic.py                # Funções de avaliação de tabuleiro
│   └── decisision_tree.py          # Implementação base ID3 (custom, sem scikit-learn para treino)
├── 📁 analysis/                    # 📊 Scripts de análise experimental
│   ├── run_project.py              # Script completo de execução
│   ├── decision_trees_analysis.py  # Árvores de decisão + visualização
│   ├── mcts_analysis.py            # Testes + análise estatística MCTS
│   └── generate_dataset.py         # Gerador de dados PopOut
├── 📁 datasets/                    # 📁 Dados para treinamento
│   ├── iris.csv                    # Dataset Iris (150 flores)
│   └── popout_dt.csv               # Dataset gerado por MCTS
├── 📁 results/                     # 📈 Resultados de experimentos
│   ├── *.json                      # Dados brutos dos testes
│   └── *.png                       # Gráficos e visualizações
└── 📖 README_COMPLETO.md           # Esta documentação completa
```

---

## 🎮 Componentes do Jogo PopOut

### `main.py` - Interface Principal
**Função**: Ponto de entrada do jogo com menu interativo.

**Código principal**:
```python
from game.board import Board
from interface import Interface

def main() -> None:
    board = Board()
    interface = Interface()
    interface.start_game(board)  # Inicia loop do jogo

if __name__ == "__main__":
    main()
```

**Modos de jogo**:
1. **Human vs Human** - Dois jogadores humanos
2. **Human vs Computer** - Jogador vs IA (MCTS)
3. **Computer vs Computer** - IA vs IA (MCTS + A*)

### `game/board.py` - Representação do Tabuleiro
**Função**: Gerencia o estado do tabuleiro 6x7 usando NumPy.

**Classes principais**:
- `Board`: Dataclass com array NumPy 6x7
- Métodos: `get_board()`, `print_board()`

**Exemplo de uso**:
```python
board = Board()
print(board.get_board())  # Array 6x7 de zeros
board.print_board()       # Visualização textual
```

### `game/rules.py` - Regras e Lógica
**Função**: Implementa todas as regras do PopOut.

**Regras implementadas**:
- ✅ **Drop**: Inserir peça no topo da coluna
- ✅ **Pop**: Remover peça do fundo da coluna (se for do jogador)
- ✅ **Vitória**: 4 em linha (horizontal, vertical, diagonal)
- ✅ **Empate**: Tabuleiro cheio
- ✅ **Repetição**: 3 ocorrências do mesmo estado (regra especial)

**Funções principais**:
```python
def available_moves(board, turn)  # Lista movimentos possíveis
def make_move(board, interface, board_state, turn, move)  # Executa movimento
def winning_move(board, piece)    # Verifica vitória
def is_game_tied(board)          # Verifica empate
```

### `game/constants.py` - Constantes
**Definições**:
```python
PLAYER1_PIECE = 1    # Peça do jogador 1 (X)
PLAYER2_PIECE = 2    # Peça do jogador 2 (O)
ROWS = 6            # Altura do tabuleiro
COLUMNS = 7         # Largura do tabuleiro
```

---

## 🤖 Algoritmos de IA

### `ai/mcts.py` - Monte Carlo Tree Search Configurável

**Função**: Implementa MCTS com fórmula UCB totalmente configurável.

**Fórmula UCB implementada**:
```
UCB = exploitation + exploration_constant × √(ln(parent_visits) / visits)
```

**Parâmetros configuráveis**:
```python
def mcts(board, current_player,
         exploration_constant=1.414,    # C da fórmula UCB
         max_time=1.5,                  # Tempo máximo (segundos)
         max_rollout_moves=60,          # Profundidade rollout
         heuristic_weight=0.7,          # % heurística no rollout
         filter_dangerous_moves=0.5,    # % filtro movimentos perigosos
         best_move_randomness=0.2):     # % aleatoriedade na seleção
```

**Como funciona**:
1. **Seleção**: Escolhe nó com maior UCB
2. **Expansão**: Adiciona filhos ao nó folha
3. **Rollout**: Simula jogo até fim usando heurística
4. **Backpropagation**: Propaga resultado para cima

**Para o jogo**: Usa valores padrão fixos para consistência.

### `ai/a_star.py` - Algoritmo A*
**Função**: Busca informada com heurística para PopOut.

**Implementação**:
```python
def a_star(board, ai_piece, opponent_piece):
    # Avalia todos os movimentos possíveis
    # Retorna movimento com melhor score heurístico
    return best_move
```

### `ai/heuristic.py` - Funções de Avaliação
**Função**: Avalia qualidade de posições no tabuleiro.

**Segmentos avaliados**:
- Horizontal (4 casas consecutivas)
- Vertical (4 casas consecutivas)
- Diagonal principal (/)
- Diagonal secundária (\)

**Pontuação**:
```python
def evaluate_segment(segment, piece, opponent):
    if segment.count(piece) == 4: return 100000    # Vitória
    if segment.count(piece) == 3: return 5000      # Quase vitória
    if segment.count(piece) == 2: return 100       # Duas peças
    # ... bloqueios do oponente
```

### `ai/decisision_tree.py` - Árvore de Decisão Base
**Função**: Implementação ID3 com discretização automática.

**Características**:
- Constrói árvore usando ganho de informação
- Discretiza valores numéricos automaticamente
- Suporte para dados categóricos e numéricos

---

## 🌸 Sistema de Árvores de Decisão

### `decision_trees_analysis.py` - Análise de Árvores de Decisão

#### 1. `IrisDecisionTree` - Classificação de Flores
```python
class IrisDecisionTree:
    def __init__(self, max_depth=3, min_samples_split=2)

    def train(self, X, y):           # Treina com iris.csv
    def predict_iris_flower(sepal_l, sepal_w, petal_l, petal_w)
```

**Dataset**: `datasets/iris.csv`
- 150 amostras, 4 features (sépalas/pétalas), 3 classes
- Features: `sepallength`, `sepalwidth`, `petallength`, `petalwidth`
- Classes: `Iris-setosa`, `Iris-versicolor`, `Iris-virginica`

#### 2. `PopOutDecisionTree` - Previsão de Movimentos
```python
class PopOutDecisionTree:
    def __init__(self, max_depth=5, min_samples_split=2)

    def train(self, X, y):           # Treina com popout_dt.csv
    def predict_game_move(board, current_player)
```

**Dataset**: `datasets/popout_dt.csv` (gerado por MCTS)
- Features: 42 posições do tabuleiro + código do movimento
- Target: `'win'`, `'draw'`, `'loss'` (resultado do movimento)

#### 3. `DecisionTreeComparator` - Sistema de Comparação
```python
class DecisionTreeComparator:
    def train_both_models()          # Treina ambas as árvores
    def evaluate_both_models()       # Avalia com dados de teste
    def generate_comparison_report() # Relatório detalhado
    def plot_comparison_charts()     # Gráficos comparativos
```

**Métricas comparadas**:
- Acurácia, Precision, Recall, F1-Score
- Tempo de treinamento
- Complexidade dos dados

---

## 🧪 Framework de Testes Experimentais

### `test_mcts.py` - Framework de Testes MCTS
**Função**: Testa diferentes configurações do MCTS sistematicamente.

**Configurações testadas**:
```python
@dataclass
class MCTSConfig:
    exploration_constant: float     # [0.5, 1.0, 1.414, 2.0, 3.0]
    max_time: float                # [0.5, 1.0, 1.5, 2.0]
    heuristic_weight: float        # [0.0, 0.3, 0.5, 0.7, 1.0]
    # ... outros parâmetros
```

**Métricas coletadas**:
- Taxa de vitória
- Tempo médio por movimento
- Número médio de movimentos por jogo
- Duração total dos jogos

### `analyze_mcts.py` - Análise Estatística
**Gera**:
- Gráficos de performance vs parâmetros
- Análise de correlação entre métricas
- Testes estatísticos de significância
- Relatórios detalhados

### `run_experiments.py` - Executor Automático
**Executa bateria completa**:
1. Testes MCTS com diferentes parâmetros
2. Análise estatística
3. Geração de gráficos
4. Relatório final

---

## 📊 Scripts de Execução

### `run_project.py` - Script Master
**Executa tudo automaticamente**:
1. ✅ Verifica datasets
2. ✅ Testa componentes básicos
3. ✅ Treina árvores de decisão
4. ✅ Compara modelos
5. ✅ Opcional: testes MCTS completos
6. ✅ Demonstração do jogo

### `generate_dataset.py` - Gerador de Dados
**Gera dataset PopOut**:
```python
def generate_dataset(num_games=1000, max_moves_per_game=100):
    # Simula jogos com MCTS
    # Salva estados, movimentos e outcomes
    # Resultado: datasets/popout_dt.csv
```

**Formato dos dados**:
- 42 colunas: posições do tabuleiro (0=vazio, 1=jogador1, 2=jogador2)
- 1 coluna: código do movimento (0-6=drop, 7-13=pop)
- 1 coluna: outcome ('win', 'draw', 'loss')

---

## 🚀 Como Executar

### 1. Execução Completa (Recomendado)
```bash
cd /home/sofiabucci/PopOut/aiproject_notebook
python analysis/run_project.py
```

**O que faz**:
- Verifica se datasets existem
- Testa todos os componentes
- Treina e compara árvores de decisão
- Pergunta se quer executar testes MCTS
- Demonstra jogo funcionando

### 2. Componentes Individuais

#### Jogar PopOut
```bash
python game/main.py
# Escolhe modo: 1=Human vs Human, 2=Human vs IA, 3=IA vs IA
```

#### Comparar Árvores de Decisão
```bash
python analysis/decision_trees_analysis.py
# Treina ambas, compara e gera gráficos
```

#### Testes e Análise MCTS
```bash
python analysis/mcts_analysis.py
# Executa testes e/ou análise dos resultados
```

#### Gerar Dataset PopOut
```bash
python generate_dataset.py
# Cria datasets/popout_dt.csv
```

### 3. Testes de Desenvolvimento
```bash
# Teste rápido dos componentes
python -c "from ai import mcts; from game.board import Board; print('OK')"

# Teste das árvores
python -c "from decision_trees_analysis import *; print('OK')"
```

---

## 📈 Resultados Esperados

### MCTS Performance
- **Configuração padrão**: Equilíbrio ótimo entre qualidade e velocidade
- **Exploration Constant**: Valores ~1.0-1.5 geralmente melhores
- **Tempo**: 1.0-1.5s oferece melhor compromisso
- **Heurística**: 70% no rollout funciona bem

### Árvores de Decisão
- **Iris**: ~96%+ acurácia (dados bem definidos, 4 features)
- **PopOut**: Performance variável (dados complexos, 43 features)
- **Comparação**: Mostra diferenças entre domínios simples vs complexos

### Métricas de Jogo
- **Vitória MCTS**: ~70-80% contra A* básico
- **Tempo por movimento**: ~1.5s (configurável)
- **Profundidade média**: 20-40 movimentos por jogo

---

## 🎯 Melhor Forma de Apresentar

### 📋 Recomendação: **MANTER TUDO JUNTO**

**Por que manter junto**:
- ✅ **Coesão**: Projeto é integrado (jogo + análise)
- ✅ **Facilidade**: Um comando executa tudo
- ✅ **Contexto**: Mostra como componentes se conectam
- ✅ **Navegação**: Estrutura clara e lógica
- ✅ **Apresentação**: Pode focar em partes específicas

**Estrutura atual é ideal porque**:
- `ai/` contém algoritmos (usados no jogo E análise)
- `game/` contém apenas lógica do jogo
- Scripts de análise são separados mas acessíveis
- `results/` contém outputs de experimentos

### 🎪 Para Apresentação

**Fluxo sugerido**:
1. **Demo do Jogo** (`python game/main.py`)
2. **Explicação MCTS** (código + fórmula UCB)
3. **Árvores de Decisão** (`python analysis/decision_trees_analysis.py`)
4. **Análise Experimental** (gráficos em `results/`)
5. **Comparações** (Iris vs PopOut, MCTS vs A*)

**Slides podem cobrir**:
- Arquitetura geral
- Algoritmos específicos
- Resultados experimentais
- Comparações entre abordagens

---

## 🔧 Detalhes Técnicos

### Dependências
```bash
pip install numpy pandas matplotlib seaborn scipy joblib
```

### Formato dos Dados
- **Tabuleiro**: NumPy array 6x7 (int)
- **Movimentos**: Tupla `(coluna, tipo)` onde tipo é `'drop'` ou `'pop'`
- **Datasets**: CSV com features numéricas + target categórico

### Constantes Importantes
- **Tempo MCTS**: 1.5s por movimento (equilibrado)
- **Profundidade Rollout**: 60 movimentos (balanceado)
- **Taxa Heurística**: 70% no rollout (funciona bem)

---

## 🎉 Conclusão

Este projeto demonstra **conceitos avançados de IA** através de uma implementação completa e experimental:

- **MCTS configurável** com análise sistemática da fórmula UCB
- **Duas árvores de decisão** com comparação entre domínios
- **Framework experimental** robusto para otimização
- **Jogo funcional** que integra todas as técnicas

**Para começar**: `python analysis/run_project.py`

**Para apresentar**: Mostre o jogo funcionando, explique os algoritmos, demonstre os experimentos e compare os resultados!

---
*Projeto finalizado em 20 de Abril de 2026 - Todos os requisitos do assignment implementados*