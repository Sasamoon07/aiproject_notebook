"""
compare_algorithms.py
---------------------
Compara o desempenho dos três algoritmos: MCTS, A* e Decision Tree no PopOut.
Gera gráficos e estatísticas lado a lado.
"""

import pandas as pd
import matplotlib.pyplot as plt
import json
import os

RESULTS_DIR = 'results'


def load_results(filename, winner_field='winner'):
    """Carrega os resultados JSON e normaliza o campo de vitória."""
    path = os.path.join(RESULTS_DIR, filename)
    with open(path, 'r') as f:
        data = json.load(f)
    df = pd.DataFrame(data)
    if winner_field in df.columns:
        df['win'] = (df[winner_field] == 1).astype(int)
    return df


def compare_all():
    """Compara resultados de MCTS, A* e Decision Tree com gráficos e estatísticas."""
    mcts = load_results('exploration_constant_test.json', winner_field='winner') if os.path.exists(os.path.join(RESULTS_DIR, 'exploration_constant_test.json')) else None
    a_star = load_results('a_star_results.json', winner_field='winner') if os.path.exists(os.path.join(RESULTS_DIR, 'a_star_results.json')) else None
    dt = load_results('decision_tree_results.json', winner_field='winner') if os.path.exists(os.path.join(RESULTS_DIR, 'decision_tree_results.json')) else None

    algos = []
    if mcts is not None:
        mcts['algo'] = 'MCTS'
        algos.append(mcts)
    if a_star is not None:
        a_star['algo'] = 'A*'
        algos.append(a_star)
    if dt is not None:
        dt['algo'] = 'Decision Tree'
        algos.append(dt)

    if not algos:
        print('Nenhum resultado encontrado para comparar.')
        return

    df = pd.concat(algos, ignore_index=True)

    plt.figure(figsize=(8,5))
    df.groupby('algo')['win'].mean().plot(kind='bar', color=['#1f77b4', '#ff7f0e', '#2ca02c'])
    plt.ylabel('Taxa de Vitória (Jogador 1)')
    plt.title('Comparação de Algoritmos - Taxa de Vitória')
    plt.ylim(0,1)
    plt.savefig(os.path.join(RESULTS_DIR, 'algorithms_winrate_comparison.png'))
    plt.close()
    print('Gráfico de taxa de vitória salvo em results/algorithms_winrate_comparison.png')

    plt.figure(figsize=(8,5))
    df.boxplot(column='moves', by='algo')
    plt.title('Distribuição do Número de Movimentos por Algoritmo')
    plt.suptitle('')
    plt.xlabel('Algoritmo')
    plt.ylabel('Movimentos')
    plt.savefig(os.path.join(RESULTS_DIR, 'algorithms_moves_comparison.png'))
    plt.close()
    print('Gráfico de movimentos salvo em results/algorithms_moves_comparison.png')

    plt.figure(figsize=(8,5))
    df.boxplot(column='duration', by='algo')
    plt.title('Duração das Partidas por Algoritmo')
    plt.suptitle('')
    plt.xlabel('Algoritmo')
    plt.ylabel('Duração (s)')
    plt.savefig(os.path.join(RESULTS_DIR, 'algorithms_duration_comparison.png'))
    plt.close()
    print('Gráfico de duração salvo em results/algorithms_duration_comparison.png')

    print('\nResumo:')
    print(df.groupby('algo')[['win','moves','duration']].mean())


if __name__ == "__main__":
    compare_all()
