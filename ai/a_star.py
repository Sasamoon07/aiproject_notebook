import numpy as np
from game import constants as c
from game import rules as game
from ai import heuristic as h

# Função A* simples que escolhe o movimento de maior pontuação heurística
# para o jogador de IA, sem listar realmente um caminho completo.
def a_star(board: np.ndarray, ai_piece: int, opponent_piece: int):
    # Inicializa a melhor pontuação e o melhor movimento
    best_score = float('-inf')
    best_move = None

    # Obtém todos os movimentos possíveis no tabuleiro atual
    moves = game.available_moves(board, ai_piece)

    # Para cada movimento, simula o resultado e calcula a heurística do novo estado
    for move in moves:
        simulated_board = game.simulate_move(board, ai_piece, move)
        cur_score = h.calculate_board_score(simulated_board, ai_piece, opponent_piece)

        # Se este movimento produzir uma pontuação maior, atualiza o melhor movimento
        if cur_score > best_score:
            best_move = move
            best_score = cur_score

    # Retorna o movimento com a melhor pontuação heurística
    return best_move
