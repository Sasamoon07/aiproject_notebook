# game/rules.py
# Regras do jogo PopOut e funções de simulação/validação de movimentos.
from game import constants as c
import numpy as np
import math
from game.board import Board

# Histórico de estados para detectar repetição de tabuleiro
state_history = {}


def reset_state_history():
    """Limpa o histórico de estados do jogo."""
    global state_history
    state_history = {}


def add_state_to_history(board: np.ndarray):
    """Adiciona o estado atual do tabuleiro ao histórico de repetições."""
    global state_history
    board_tuple = tuple(board.flatten())
    state_history[board_tuple] = state_history.get(board_tuple, 0) + 1


def check_repetition_draw(board: np.ndarray) -> bool:
    """Verifica se um estado já apareceu 2 vezes antes, configurando empate por repetição."""
    global state_history
    board_tuple = tuple(board.flatten())
    return state_history.get(board_tuple, 0) >= 2


def get_state_history():
    """Retorna o dicionário de estados vistos durante a partida."""
    return state_history


def human_move(bd: Board, interface: any, board: np.ndarray, turn: int, event: any) -> bool:
    """Executa o movimento humano recebido da interface e atualiza o tabuleiro."""
    move = interface.get_human_move(board, turn)
    make_move(bd, interface, board, turn, move)
    return True


def get_human_column(interface: any, event: any):
    """Extrai a coluna clicada pelo jogador a partir do evento de mouse."""
    posx = event.pos[0]
    col = int(math.floor(posx / interface.pixels)) - 2
    return col


def available_moves(board: np.ndarray, turn: int) -> list:
    """Retorna os movimentos válidos (drop ou pop) para o jogador atual."""
    moves = []
    for col in range(c.COLUMNS):
        if board[c.ROWS-1][col] == 0:
            moves.append((col, 'drop'))
        if board[0][col] == turn:
            moves.append((col, 'pop'))
    return moves


def ai_move(bd: Board, interface: any, game_mode: int, board: np.ndarray, turn: int) -> int:
    """Executa um movimento de IA e atualiza o estado do jogo."""
    ai_move_tuple = get_ai_move(board, game_mode, turn)
    game_over = make_move(bd, interface, board, turn, ai_move_tuple)
    return game_over


def get_ai_move(board: np.ndarray, game_mode: int, turn: int):
    """Seleciona o algoritmo de IA apropriado de acordo com o modo de jogo."""
    from ai import a_star as g, mcts as m

    if game_mode == 2:
        return m.mcts(board, turn)
    elif game_mode == 3:
        x_count = np.count_nonzero(board == 1)
        o_count = np.count_nonzero(board == 2)
        if x_count == o_count:
            return m.mcts(board, c.PLAYER1_PIECE)
        else:
            return g.a_star(board, c.PLAYER1_PIECE, c.PLAYER2_PIECE)


def simulate_move(board: np.ndarray, piece: int, move) -> np.ndarray:
    """Retorna uma cópia do tabuleiro com o movimento aplicado, sem alterar o original."""
    board_copy = board.copy()
    col, move_type = move
    if move_type == 'drop':
        row = get_next_open_row(board_copy, col)
        drop_piece(board_copy, row, col, piece)
    elif move_type == 'pop':
        pop_piece(board_copy, col)
    return board_copy


def make_move(bd: Board, interface: any, board: np.ndarray, turn: int, move):
    """Aplica o movimento no tabuleiro real e atualiza a interface."""
    col, move_type = move
    if move_type == 'drop':
        row = get_next_open_row(board, col)
        drop_piece(board, row, col, turn)
        interface.draw_new_piece(row+1, col+2, turn)
    elif move_type == 'pop':
        pop_piece(board, col)
    bd.print_board()
    return winning_move(board, turn) or is_game_tied(board)


def get_next_open_row(board: np.ndarray, col: int) -> int:
    """Retorna a primeira linha vazia de uma coluna para o movimento drop."""
    for row in range(c.ROWS):
        if board[row][col] == 0:
            return row
    return -1


def drop_piece(board: np.ndarray, row: int, col: int, piece: int) -> None:
    """Coloca uma peça no tabuleiro na posição informada."""
    board[row][col] = piece


def pop_piece(board: np.ndarray, col: int) -> None:
    """Remove a peça do fundo da coluna e desloca as demais para baixo."""
    for r in range(c.ROWS - 1):
        board[r][col] = board[r + 1][col]
    board[c.ROWS - 1][col] = 0


def is_game_tied(board: np.ndarray) -> bool:
    """Verifica se o jogo empatou: tabuleiro cheio ou condição de repetição."""
    if winning_move(board, c.PLAYER1_PIECE) or winning_move(board, c.PLAYER2_PIECE):
        return False
    for i in range(len(board)):
        for j in range(len(board[0])):
            if board[i][j] == 0:
                return False
    return True


def is_valid(board: np.ndarray, col: int) -> bool:
    """Verifica se a coluna é válida e tem espaço para um movimento drop."""
    if not 0 <= col < c.COLUMNS:
        return False
    row = get_next_open_row(board, col)
    return 0 <= row <= 5


def winning_move(board: np.ndarray, piece: int) -> bool:
    """Verifica se há quatro peças em linha para o jogador especificado."""
    for col in range(c.COLUMNS - 3):
        for row in range(c.ROWS):
            if all(board[row][col+i] == piece for i in range(4)):
                return True
    for col in range(c.COLUMNS):
        for row in range(c.ROWS - 3):
            if all(board[row+i][col] == piece for i in range(4)):
                return True
    for row in range(c.ROWS - 3):
        for col in range(c.COLUMNS - 3):
            if all(board[row+i][col+i] == piece for i in range(4)):
                return True
    for col in range(c.COLUMNS - 3):
        for row in range(3, c.ROWS):
            if all(board[row-i][col+i] == piece for i in range(4)):
                return True
    return False


def to_dict(board: np.ndarray) -> dict:
    """Converte o tabuleiro para um dicionário de posições plano para DataFrame."""
    flattened = [int(item) for row in board for item in row]
    return {f'pos_{i}': val for i, val in enumerate(flattened)}
