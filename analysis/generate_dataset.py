import numpy as np
import pandas as pd
import os
import sys
import time

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

from game.board import Board
from game import constants as c
from game import rules as game
from ai import mcts as m


def generate_dataset(num_games=100, max_moves_per_game=50):
    """Gera um dataset de partidas simuladas usando MCTS."""
    dataset = []
    os.makedirs('datasets', exist_ok=True)
    print(f"Gerando {num_games} jogos")
    start_time = time.time()

    stats = {'wins': 0, 'losses': 0, 'draws_full': 0, 'draws_repetition': 0, 'ongoing': 0}

    for game_num in range(num_games):
        game.reset_state_history()
        board = Board().get_board()
        game.add_state_to_history(board)
        current_player = c.PLAYER1_PIECE
        game_over = False
        move_count = 0

        while not game_over and move_count < max_moves_per_game:
            move_count += 1
            move = m.mcts(board, current_player)
            available = game.available_moves(board, current_player)
            if move not in available:
                if available:
                    move = available[0]
                else:
                    break

            state = [int(x) for row in board for x in row]
            board = game.simulate_move(board, current_player, move)
            game.add_state_to_history(board)

            if game.check_repetition_draw(board):
                outcome = 'draw'
                game_over = True
                stats['draws_repetition'] += 1
                print(f"  Jogo {game_num+1}: Empate por repetição")
                move_code = move[0] + (7 if move[1] == 'pop' else 0)
                dataset.append(state + [move_code, outcome])
                break

            outcome = 'ongoing'
            if game.winning_move(board, current_player):
                outcome = 'win'
                game_over = True
                stats['wins'] += 1
                print(f"  Jogo {game_num+1}: Vitória do Jogador {current_player}")
                move_code = move[0] + (7 if move[1] == 'pop' else 0)
                dataset.append(state + [move_code, outcome])
            elif game.is_game_tied(board):
                outcome = 'draw'
                game_over = True
                stats['draws_full'] += 1
                print(f"  Jogo {game_num+1}: Empate (tabuleiro cheio)")
                move_code = move[0] + (7 if move[1] == 'pop' else 0)
                dataset.append(state + [move_code, outcome])
            else:
                move_code = move[0] + (7 if move[1] == 'pop' else 0)
                dataset.append(state + [move_code, outcome])

            if not game_over:
                current_player = 3 - current_player

        if not game_over and move_count >= max_moves_per_game:
            stats['ongoing'] += 1
            print(f"  Jogo {game_num+1}: Limite de movimentos")

        if (game_num + 1) % 10 == 0:
            print(f"  {game_num + 1}/{num_games} jogos")
            print(f"    Vitórias: {stats['wins']}, Perdas: {stats['losses']}, Empates: {stats['draws_full'] + stats['draws_repetition']}")

    columns = [f'pos_{i}' for i in range(42)] + ['move', 'outcome']
    df = pd.DataFrame(dataset, columns=columns)
    df.to_csv('datasets/popout_dt.csv', index=False)

    elapsed = time.time() - start_time
    print(f"\n{'='*50}")
    print(f" DATASET GERADO!")
    print(f"{'='*50}")
    print(f"Total de amostras: {len(df)}")
    print(f"\nDistribuição dos outcomes:")
    print(df['outcome'].value_counts())

    return df


if __name__ == '__main__':
    generate_dataset(num_games=100, max_moves_per_game=50)
