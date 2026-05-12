import time
import math
import numpy as np
import random
from game import constants as c
from game import rules as game
from ai import heuristic as h
from math import sqrt, log


class Node:
    """Representa um nó da árvore do MCTS."""

    def __init__(self, board, last_player, parent=None, move=None, exploration_constant: float = 1.414) -> None:
        self.board = board.copy()  # Estado do tabuleiro neste nó
        self.parent = parent       # Nó pai na árvore
        self.children = []         # Lista de filhos como (Node, movimento)
        self.visits = 0            # Quantas vezes este nó foi visitado
        self.wins = 0              # Quantas vitórias foram propagadas através deste nó
        self.current_player = 1 if last_player == 2 else 2
        self.move = move           # Movimento que levou a este nó
        self.exploration_constant = exploration_constant if parent is None else parent.exploration_constant

    def add_children(self) -> None:
        """Cria os nós filhos para todos os movimentos válidos deste estado."""
        if self.children:
            return

        moves = game.available_moves(self.board, self.current_player)
        for move in moves:
            copy_board = game.simulate_move(self.board, self.current_player, move)
            child_node = Node(board=copy_board, last_player=self.current_player, parent=self, move=move)
            self.children.append((child_node, move))

    def ucb(self, exploration_constant=None) -> float:
        """Calcula a pontuação UCB do nó, usada para seleção no MCTS."""
        if exploration_constant is None:
            exploration_constant = self.exploration_constant
        if self.visits == 0:
            return float('inf')

        exploitation = self.wins / self.visits
        if self.parent and self.parent.visits > 0:
            exploration = exploration_constant * sqrt(log(self.parent.visits) / self.visits)
        else:
            exploration = 0

        return exploitation + exploration

    def score(self) -> float:
        """Retorna a razão de vitórias para este nó."""
        if self.visits == 0:
            return 0
        return self.wins / self.visits


class MCTS:
    """Classe que executa o algoritmo Monte Carlo Tree Search."""

    def __init__(self, root: Node, current_player: int) -> None:
        self.root = root
        self.current_player = current_player
        self.exploration_constant = 1.414
        self.max_time = 1.5
        self.max_rollout_moves = 60
        self.heuristic_weight = 0.7
        self.filter_dangerous_moves = 0.5
        self.best_move_randomness = 0.2

    def start(self, max_time=None):
        """Inicia a busca MCTS e retorna o melhor movimento encontrado."""
        if max_time is None:
            max_time = self.max_time

        self.root.add_children()

        # Se algum filho já produz vitória imediata, retorna imediatamente
        for child, move in self.root.children:
            if game.winning_move(child.board, self.current_player):
                return move

        # Filtra movimentos perigosos com base na probabilidade configurada
        if random.random() < self.filter_dangerous_moves:
            opponent = 3 - self.current_player
            safe_children = []
            for child, move in self.root.children:
                opp_moves = game.available_moves(child.board, opponent)
                opponent_can_win = False
                for opp_move in opp_moves:
                    opp_sim = game.simulate_move(child.board, opponent, opp_move)
                    if game.winning_move(opp_sim, opponent):
                        opponent_can_win = True
                        break
                if not opponent_can_win:
                    safe_children.append((child, move))
            if safe_children:
                self.root.children = safe_children

        start_time = time.time()

        while time.time() - start_time < max_time:
            selected_node = self.select(self.root)
            if selected_node.visits == 0 or not selected_node.children:
                result = self.rollout(selected_node)
                self.back_propagation(selected_node, result)
            else:
                selected_node.add_children()
                if selected_node.children:
                    for child, _ in selected_node.children[:4]:
                        result = self.rollout(child)
                        self.back_propagation(child, result)

        return self.best_move()

    def select(self, node: Node) -> Node:
        """Seleciona o nó filho com o maior valor UCB recursivamente."""
        if not node.children:
            return node

        best_child = None
        best_ucb = float('-inf')
        for child, _ in node.children:
            ucb_value = child.ucb()
            if ucb_value > best_ucb:
                best_ucb = ucb_value
                best_child = child

        return self.select(best_child) if best_child else node

    def back_propagation(self, node: Node, result: int) -> None:
        """Propaga o resultado da simulação para os ancestrais do nó."""
        while node:
            node.visits += 1
            if node.current_player == result:
                node.wins += 1
            node = node.parent

    def rollout(self, node: Node) -> int:
        """Simula uma sequência de movimentos até fim do jogo ou limite de profundidade."""
        board = node.board.copy()
        current_player = node.current_player
        move_count = 0
        max_moves = self.max_rollout_moves

        while move_count < max_moves:
            move_count += 1
            if game.winning_move(board, 1):
                return 1
            if game.winning_move(board, 2):
                return 2
            if game.is_game_tied(board):
                return 0

            moves = game.available_moves(board, current_player)
            if not moves:
                return 0

            if random.random() < self.heuristic_weight:
                best_moves = []
                best_score = -float('inf')
                for move in moves:
                    sim_board = game.simulate_move(board, current_player, move)
                    if game.winning_move(sim_board, current_player):
                        return current_player
                    opponent = 3 - current_player
                    score = h.calculate_board_score(sim_board, current_player, opponent)
                    if score > best_score:
                        best_score = score
                        best_moves = [move]
                    elif score == best_score:
                        best_moves.append(move)
                if best_moves:
                    move = random.choice(best_moves)
                else:
                    move = random.choice(moves)
            else:
                move = random.choice(moves)

            board = game.simulate_move(board, current_player, move)
            current_player = 3 - current_player

        return 0

    def best_move(self):
        """Retorna o melhor movimento após executar o MCTS."""
        if not self.root.children:
            moves = game.available_moves(self.root.board, self.current_player)
            return moves[0] if moves else (0, 'drop')

        for child, move in self.root.children:
            if game.winning_move(child.board, self.current_player):
                return move

        if random.random() < self.best_move_randomness:
            return random.choice(self.root.children)[1]
        else:
            best_child = max(self.root.children, key=lambda x: x[0].score())
            return best_child[1]


def mcts(board: np.ndarray, current_player: int = c.PLAYER1_PIECE,
         exploration_constant: float = 1.414,
         max_time: float = 1.5,
         max_rollout_moves: int = 60,
         heuristic_weight: float = 0.7,
         filter_dangerous_moves: float = 0.5,
         best_move_randomness: float = 0.2) -> tuple:
    """Função wrapper que configura e executa MCTS para um tabuleiro dado."""
    last_player = 3 - current_player
    root = Node(board=board, last_player=last_player)
    mcts_algo = MCTS(root, current_player)

    mcts_algo.exploration_constant = exploration_constant
    mcts_algo.max_time = max_time
    mcts_algo.max_rollout_moves = max_rollout_moves
    mcts_algo.heuristic_weight = heuristic_weight
    mcts_algo.filter_dangerous_moves = filter_dangerous_moves
    mcts_algo.best_move_randomness = best_move_randomness

    move = mcts_algo.start(max_time=max_time)

    if move is None:
        moves = game.available_moves(board, current_player)
        if moves:
            for m in moves:
                sim_board = game.simulate_move(board, current_player, m)
                if game.winning_move(sim_board, current_player):
                    return m
            return moves[0]
        return (0, 'drop')

    return move
