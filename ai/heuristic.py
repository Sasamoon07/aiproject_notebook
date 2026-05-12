# heuristic.py
# Define funções de avaliação de tabuleiro utilizadas pelas IA.
from game import constants as c
import numpy as np


def evaluate_segment(segment, piece, opponent_piece):
    """Avalia um segmento de 4 posições e retorna sua pontuação."""
    piece_count = segment.count(piece)
    opponent_count = segment.count(opponent_piece)
    empty_count = segment.count(0)

    # Avalia padrões positivos para o jogador da peça atual
    if piece_count == 4:
        return 100000
    if piece_count == 3 and empty_count == 1:
        return 5000
    if piece_count == 2 and empty_count == 2:
        return 100
    if piece_count == 1 and empty_count == 3:
        return 1

    # Penaliza padrões que favorecem o adversário
    if opponent_count == 3 and empty_count == 1:
        return -10000
    if opponent_count == 2 and empty_count == 2:
        return -500
    if opponent_count == 1 and empty_count == 3:
        return -5

    return 0


def calculate_board_score(board: np.ndarray, piece: int, opponent_piece: int) -> int:
    """Calcula a pontuação do tabuleiro inteiro somando segmentos horizontais, verticais e diagonais."""
    score = 0

    # Escaneia cada possível segmento horizontal de 4 células
    for row in range(c.ROWS):
        for col in range(c.COLUMNS - 3):
            segment = [board[row][col + i] for i in range(4)]
            score += evaluate_segment(segment, piece, opponent_piece)

    # Escaneia segmentos verticais
    for col in range(c.COLUMNS):
        for row in range(c.ROWS - 3):
            segment = [board[row + i][col] for i in range(4)]
            score += evaluate_segment(segment, piece, opponent_piece)

    # Escaneia a diagonal principal (\)
    for row in range(c.ROWS - 3):
        for col in range(c.COLUMNS - 3):
            segment = [board[row + i][col + i] for i in range(4)]
            score += evaluate_segment(segment, piece, opponent_piece)

    # Escaneia a diagonal secundária (/)
    for row in range(3, c.ROWS):
        for col in range(c.COLUMNS - 3):
            segment = [board[row - i][col + i] for i in range(4)]
            score += evaluate_segment(segment, piece, opponent_piece)

    return score
