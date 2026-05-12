"""
a_star_analysis.py
------------------
Script para análise experimental do algoritmo A* no jogo PopOut.
Permite testar diferentes heurísticas, medir desempenho e comparar com outros algoritmos.
"""

import numpy as np
import pandas as pd
import time
import os
import json
import matplotlib.pyplot as plt
from game.board import Board
from game import constants as c
from game import rules as game
from ai import a_star as a_star_module, heuristic as h


def run_a_star_test(num_games=10):
    """Executa partidas automáticas usando A* e coleta métricas."""
    results = []
    for i in range(num_games):
        board = Board().get_board()
        current_player = c.PLAYER1_PIECE
        move_count = 0
        start_time = time.time()
        game_over = False

        while not game_over and move_count < 100:
            move_count += 1
            move = a_star_module.a_star(board, current_player, 3 - current_player)
            if move is None:
                moves = game.available_moves(board, current_player)
                if moves:
                    move = moves[0]
                else:
                    break
            board = game.simulate_move(board, current_player, move)
            if game.winning_move(board, current_player):
                winner = current_player
                game_over = True
            elif game.is_game_tied(board):
                winner = 0
                game_over = True
            current_player = 3 - current_player

        duration = time.time() - start_time
        results.append({
            'winner': winner,
            'moves': move_count,
            'duration': duration
        })

    return results


def analyze_a_star_results(results):
    """Gera estatísticas e um histograma das métricas das partidas A*."""
    df = pd.DataFrame(results)
    print("\n=== Resultados A* ===")
    print(df.describe())

    win_rate = (df['winner'] == 1).mean()
    print(f"Taxa de vitória do Jogador 1 (A*): {win_rate:.2f}")

    plt.figure(figsize=(10,5))
    plt.hist(df['moves'], bins=15, alpha=0.7)
    plt.title('Distribuição do número de movimentos (A*)')
    plt.xlabel('Movimentos')
    plt.ylabel('Frequência')
    plt.savefig('results/a_star_moves_hist.png')
    plt.close()
    print("Gráfico salvo em results/a_star_moves_hist.png")


def main():
    """Executa o teste A* e salva os resultados em JSON."""
    os.makedirs('results', exist_ok=True)
    results = run_a_star_test(num_games=20)
    with open('results/a_star_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    analyze_a_star_results(results)


if __name__ == "__main__":
    main()
