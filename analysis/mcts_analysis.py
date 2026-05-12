#!/usr/bin/env python3

# mcts_analysis.py
# ------------------------------------------------------
# Framework de análise e testes para o algoritmo MCTS
# Testa diferentes configurações do MCTS, otimiza parâmetros
# e gera visualizações e estatísticas dos resultados.
# ------------------------------------------------------
import numpy as np
import pandas as pd
import time
import random
import statistics
import os
import json
import sys
from typing import Optional, List
from dataclasses import dataclass
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

from game.board import Board
from game import constants as c
from game import rules as game
from ai import mcts as mcts_module
from ai import heuristic as h

plt.style.use('seaborn-v0_8')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 12


@dataclass
class MCTSConfig:
    """Configuração de parâmetros para um experimento MCTS."""
    max_time: float = 1.5
    max_rollout_moves: int = 60
    heuristic_weight: float = 0.7
    filter_dangerous_moves: float = 0.5
    best_move_randomness: float = 0.2
    exploration_constant: float = 1.414
    rollout_depth_limit: Optional[int] = None


@dataclass
class GameResult:
    """Guarda o resultado de uma partida simulada."""
    winner: int
    moves: int
    duration: float
    final_board: np.ndarray


@dataclass
class TestMetrics:
    """Armazena as métricas agregadas de um conjunto de partidas."""
    config: MCTSConfig
    games_played: int
    wins: int
    losses: int
    draws: int
    avg_moves: float
    avg_time_per_move: float
    win_rate: float
    avg_game_duration: float


class MCTSTester:
    """Classe para executar testes do MCTS com diferentes configurações."""

    def __init__(self):
        self.results = []

    def create_mcts_with_config(self, config: MCTSConfig):
        """Cria uma implementação de MCTS customizada para o experimento."""

        class CustomNode(mcts_module.Node):
            def __init__(self, board, last_player, parent=None, move=None):
                super().__init__(board, last_player, parent, move)

            def ucb(self, exploration_constant=None):
                if exploration_constant is None:
                    exploration_constant = config.exploration_constant
                return super().ucb(exploration_constant)

        class CustomMCTS(mcts_module.MCTS):
            def __init__(self, root, current_player):
                super().__init__(root, current_player)

            def rollout(self, node):
                board = node.board.copy()
                current_player = node.current_player
                move_count = 0
                max_moves = config.rollout_depth_limit or config.max_rollout_moves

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

                    if random.random() < config.heuristic_weight:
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
                        move = random.choice(best_moves) if best_moves else random.choice(moves)
                    else:
                        move = random.choice(moves)

                    board = game.simulate_move(board, current_player, move)
                    current_player = 3 - current_player

                return 0

            def start(self, max_time=None):
                if max_time is None:
                    max_time = config.max_time

                self.root.add_children()
                for child, move in self.root.children:
                    if game.winning_move(child.board, self.current_player):
                        return move

                if random.random() < config.filter_dangerous_moves:
                    opponent = 3 - self.current_player
                    safe_children = []
                    for child, move in self.root.children:
                        opp_moves = game.available_moves(child.board, opponent)
                        opponent_can_win = any(
                            game.winning_move(game.simulate_move(child.board, opponent, opp_move), opponent)
                            for opp_move in opp_moves
                        )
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
                        for child, _ in selected_node.children[:4]:
                            result = self.rollout(child)
                            self.back_propagation(child, result)
                return self.best_move_custom()

            def best_move_custom(self):
                if not self.root.children:
                    moves = game.available_moves(self.root.board, self.current_player)
                    return moves[0] if moves else (0, 'drop')
                for child, move in self.root.children:
                    if game.winning_move(child.board, self.current_player):
                        return move
                if random.random() < config.best_move_randomness:
                    return random.choice(self.root.children)[1]
                return max(self.root.children, key=lambda x: x[0].score())[1]

        return CustomMCTS

    def play_game(self, mcts_class, player1_config: MCTSConfig, player2_config: MCTSConfig) -> GameResult:
        game.reset_state_history()
        board = Board().get_board()
        game.add_state_to_history(board)
        current_player = c.PLAYER1_PIECE
        move_count = 0
        start_time = time.time()

        while move_count < 100:
            move_count += 1
            config = player1_config if current_player == 1 else player2_config
            last_player = 3 - current_player
            root = mcts_module.Node(board=board, last_player=last_player)
            mcts_instance = mcts_class(root, current_player)
            move = mcts_instance.start(config.max_time)
            if move is None:
                moves = game.available_moves(board, current_player)
                if moves:
                    move = moves[0]
                else:
                    break
            board = game.simulate_move(board, current_player, move)
            game.add_state_to_history(board)
            if game.check_repetition_draw(board):
                return GameResult(0, move_count, time.time() - start_time, board)
            if game.winning_move(board, current_player):
                return GameResult(current_player, move_count, time.time() - start_time, board)
            if game.is_game_tied(board):
                return GameResult(0, move_count, time.time() - start_time, board)
            current_player = 3 - current_player

        return GameResult(0, move_count, time.time() - start_time, board)

    def run_test(self, config: MCTSConfig, opponent_config: MCTSConfig = None, num_games: int = 10) -> TestMetrics:
        if opponent_config is None:
            opponent_config = config
        mcts_class = self.create_mcts_with_config(config)
        results = [self.play_game(mcts_class, config, opponent_config) for _ in range(num_games)]
        wins = sum(1 for r in results if r.winner == 1)
        losses = sum(1 for r in results if r.winner == 2)
        draws = sum(1 for r in results if r.winner == 0)
        avg_moves = statistics.mean(r.moves for r in results)
        avg_duration = statistics.mean(r.duration for r in results)
        avg_time_per_move = avg_duration / avg_moves if avg_moves > 0 else 0
        win_rate = wins / num_games if num_games > 0 else 0
        return TestMetrics(config, num_games, wins, losses, draws, avg_moves, avg_time_per_move, win_rate, avg_duration)

    def run_parameter_sweep(self, param_name: str, values: List[float], base_config: MCTSConfig, num_games: int = 5) -> List[TestMetrics]:
        results = []
        for value in values:
            config = MCTSConfig(**base_config.__dict__)
            setattr(config, param_name, value)
            print(f"   Testando {param_name} = {value}")
            metrics = self.run_test(config, num_games=num_games)
            results.append(metrics)
        return results

    def save_results(self, results: List[TestMetrics], filename: str):
        data = []
        for metric in results:
            data.append({
                'config': metric.config.__dict__,
                'metrics': {
                    'games_played': metric.games_played,
                    'wins': metric.wins,
                    'losses': metric.losses,
                    'draws': metric.draws,
                    'avg_moves': metric.avg_moves,
                    'avg_time_per_move': metric.avg_time_per_move,
                    'win_rate': metric.win_rate,
                    'avg_game_duration': metric.avg_game_duration
                }
            })
        os.makedirs('results', exist_ok=True)
        with open(f'results/{filename}', 'w') as f:
            json.dump(data, f, indent=2, default=str)
        print(f"   ✅ Resultados salvos em results/{filename}")

    def run_all_tests(self, num_games_per_test: int = 3):
        print("=" * 70)
        print("🚀 INICIANDO TESTES MCTS")
        print("=" * 70)
        base_config = MCTSConfig(
            exploration_constant=1.414,
            max_time=1.0,
            max_rollout_moves=60,
            heuristic_weight=0.7,
            filter_dangerous_moves=0.5,
            best_move_randomness=0.2
        )

        print("\n1️⃣  Teste de Exploration Constant")
        exploration_values = [0.5, 1.0, 1.414, 2.0, 3.0]
        results = self.run_parameter_sweep('exploration_constant', exploration_values, base_config, num_games=num_games_per_test)
        self.save_results(results, 'exploration_constant_test.json')

        print("\n2️⃣  Teste de Tempo de Execução")
        time_values = [0.5, 1.0, 1.5, 2.0]
        results = self.run_parameter_sweep('max_time', time_values, base_config, num_games=num_games_per_test)
        self.save_results(results, 'time_test.json')

        print("\n3️⃣  Teste de Heuristic Weight")
        heuristic_values = [0.0, 0.3, 0.5, 0.7, 1.0]
        results = self.run_parameter_sweep('heuristic_weight', heuristic_values, base_config, num_games=num_games_per_test)
        self.save_results(results, 'heuristic_test.json')

        print("\n✅ Todos os testes concluídos!")


class MCTSAnalyzer:
    """Classe para analisar e visualizar os resultados gerados pelos testes."""

    def __init__(self, results_dir: str = 'results'):
        self.results_dir = results_dir

    def load_results(self, filename: str) -> pd.DataFrame:
        filepath = os.path.join(self.results_dir, filename)
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Arquivo {filepath} não encontrado")
        with open(filepath, 'r') as f:
            raw_data = json.load(f)
        records = []
        for item in raw_data:
            config = item['config']
            metrics = item['metrics']
            records.append({**config, **metrics})
        return pd.DataFrame(records)

    def plot_exploration_constant_analysis(self):
        df = self.load_results('exploration_constant_test.json')
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Análise da Constante de Exploração (UCB)', fontsize=16, fontweight='bold')

        axes[0,0].plot(df['exploration_constant'], df['win_rate'], 'o-', linewidth=2, markersize=8)
        axes[0,0].set_xlabel('Constante de Exploração')
        axes[0,0].set_ylabel('Taxa de Vitória')
        axes[0,0].set_title('Taxa de Vitória vs Exploração')
        axes[0,0].grid(True, alpha=0.3)

        axes[0,1].plot(df['exploration_constant'], df['avg_time_per_move'], 's-', linewidth=2, markersize=8, color='orange')
        axes[0,1].set_xlabel('Constante de Exploração')
        axes[0,1].set_ylabel('Tempo Médio por Movimento (s)')
        axes[0,1].set_title('Eficiência Temporal')
        axes[0,1].grid(True, alpha=0.3)

        axes[1,0].plot(df['exploration_constant'], df['avg_moves'], '^-', linewidth=2, markersize=8, color='green')
        axes[1,0].set_xlabel('Constante de Exploração')
        axes[1,0].set_ylabel('Movimentos Médios por Jogo')
        axes[1,0].set_title('Comprimento dos Jogos')
        axes[1,0].grid(True, alpha=0.3)

        axes[1,1].plot(df['exploration_constant'], df['avg_game_duration'], 'd-', linewidth=2, markersize=8, color='red')
        axes[1,1].set_xlabel('Constante de Exploração')
        axes[1,1].set_ylabel('Duração Média do Jogo (s)')
        axes[1,1].set_title('Duração Total dos Jogos')
        axes[1,1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('results/exploration_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        print('   ✅ Gráfico de exploração salvo')

        best_config = df.loc[df['win_rate'].idxmax()]
        print('\n   === MELHORES CONFIGURAÇÕES ===')
        print(f"   Melhor exploração: {best_config['exploration_constant']:.3f}")
        print(f"   Taxa de vitória: {best_config['win_rate']:.3f}")

    def plot_time_analysis(self):
        df = self.load_results('time_test.json')
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Análise do Tempo de Execução', fontsize=16, fontweight='bold')

        axes[0,0].plot(df['max_time'], df['win_rate'], 'o-', linewidth=2, markersize=8)
        axes[0,0].set_xlabel('Tempo Máximo (s)')
        axes[0,0].set_ylabel('Taxa de Vitória')
        axes[0,0].set_title('Qualidade vs Tempo')
        axes[0,0].grid(True, alpha=0.3)

        axes[0,1].plot(df['max_time'], df['avg_time_per_move'], 's-', linewidth=2, markersize=8, color='orange')
        axes[0,1].set_xlabel('Tempo Máximo (s)')
        axes[0,1].set_ylabel('Tempo Médio por Movimento (s)')
        axes[0,1].set_title('Eficiência de Uso do Tempo')
        axes[0,1].grid(True, alpha=0.3)

        axes[1,0].plot(df['max_time'], df['avg_moves'], '^-', linewidth=2, markersize=8, color='green')
        axes[1,0].set_xlabel('Tempo Máximo (s)')
        axes[1,0].set_ylabel('Movimentos Médios por Jogo')
        axes[1,0].set_title('Profundidade de Análise')
        axes[1,0].grid(True, alpha=0.3)

        axes[1,1].plot(df['max_time'], df['avg_game_duration'], 'd-', linewidth=2, markersize=8, color='red')
        axes[1,1].plot(df['max_time'], df['max_time'], '--', alpha=0.5, color='gray', label='Linha ideal')
        axes[1,1].set_xlabel('Tempo Máximo (s)')
        axes[1,1].set_ylabel('Duração Real Média (s)')
        axes[1,1].set_title('Uso Efetivo do Tempo Alocado')
        axes[1,1].legend()
        axes[1,1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('results/time_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        print('   ✅ Gráfico de tempo salvo')

        best_config = df.loc[df['win_rate'].idxmax()]
        print(f"   Melhor tempo: {best_config['max_time']:.3f}s")
        print(f"   Taxa de vitória: {best_config['win_rate']:.3f}")

    def plot_heuristic_analysis(self):
        df = self.load_results('heuristic_test.json')
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Análise do Peso da Heurística no Rollout', fontsize=16, fontweight='bold')

        axes[0,0].plot(df['heuristic_weight'], df['win_rate'], 'o-', linewidth=2, markersize=8)
        axes[0,0].set_xlabel('Peso da Heurística (0=100% aleatório, 1=100% heurístico)')
        axes[0,0].set_ylabel('Taxa de Vitória')
        axes[0,0].set_title('Qualidade da Heurística')
        axes[0,0].grid(True, alpha=0.3)

        axes[0,1].plot(df['heuristic_weight'], df['avg_time_per_move'], 's-', linewidth=2, markersize=8, color='orange')
        axes[0,1].set_xlabel('Peso da Heurística')
        axes[0,1].set_ylabel('Tempo Médio por Movimento (s)')
        axes[0,1].set_title('Impacto na Performance')
        axes[0,1].grid(True, alpha=0.3)

        axes[1,0].plot(df['heuristic_weight'], df['avg_moves'], '^-', linewidth=2, markersize=8, color='green')
        axes[1,0].set_xlabel('Peso da Heurística')
        axes[1,0].set_ylabel('Movimentos Médios por Jogo')
        axes[1,0].set_title('Comprimento dos Jogos')
        axes[1,0].grid(True, alpha=0.3)

        axes[1,1].plot(df['heuristic_weight'], df['avg_game_duration'], 'd-', linewidth=2, markersize=8, color='red')
        axes[1,1].set_xlabel('Peso da Heurística')
        axes[1,1].set_ylabel('Duração Média do Jogo (s)')
        axes[1,1].set_title('Duração Total')
        axes[1,1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('results/heuristic_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        print('   ✅ Gráfico de heurística salvo')

        best_config = df.loc[df['win_rate'].idxmax()]
        print(f"   Melhor peso heurístico: {best_config['heuristic_weight']:.3f}")
        print(f"   Taxa de vitória: {best_config['win_rate']:.3f}")

    def plot_comparison_matrix(self):
        try:
            dataframes = []
            test_files = ['exploration_constant_test.json', 'time_test.json', 'heuristic_test.json']
            for filename in test_files:
                try:
                    df = self.load_results(filename)
                    dataframes.append(df)
                except FileNotFoundError:
                    continue
            if not dataframes:
                print("Nenhum dado encontrado para matriz de comparação")
                return
            combined_df = pd.concat(dataframes, ignore_index=True)
            metrics = ['win_rate', 'avg_time_per_move', 'avg_moves', 'avg_game_duration']
            corr_matrix = combined_df[metrics].corr()
            fig, ax = plt.subplots(figsize=(10, 8))
            sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, square=True, ax=ax, fmt='.2f')
            ax.set_title('Correlação entre Métricas de Performance', fontsize=14, fontweight='bold')
            plt.tight_layout()
            plt.savefig('results/correlation_matrix.png', dpi=300, bbox_inches='tight')
            plt.close()
            print('   ✅ Matriz de correlação salva')
        except Exception as e:
            print(f"Erro ao criar matriz de comparação: {e}")

    def run_statistical_analysis(self):
        print("\n   === ANÁLISE ESTATÍSTICA ===\n")
        try:
            df = self.load_results('exploration_constant_test.json')
            groups = [df[df['exploration_constant'] == val]['win_rate'].values for val in df['exploration_constant'].unique()]
            if len(groups) > 1:
                f_stat, p_value = stats.f_oneway(*groups)
                print(f"   F-statistic: {f_stat:.4f}")
                print(f"   p-value: {p_value:.4f}")
                if p_value < 0.05:
                    print("   📊 Diferenças estatisticamente significativas!")
                else:
                    print("   📊 Diferenças não são estatisticamente significativas")
            corr, p_corr = stats.pearsonr(df['exploration_constant'], df['win_rate'])
            print(f"   Correlação de Pearson: {corr:.4f}")
            print(f"   p-valor da correlação: {p_corr:.4f}")
        except Exception as e:
            print(f"Erro na análise estatística: {e}")

    def run_all_analysis(self):
        print("\n" + "=" * 70)
        print("📊 INICIANDO ANÁLISE DOS RESULTADOS")
        print("=" * 70)
        os.makedirs('results', exist_ok=True)
        try:
            print("\n1️⃣  Análise da Constante de Exploração")
            print("-" * 70)
            self.plot_exploration_constant_analysis()
            print("\n2️⃣  Análise do Tempo de Execução")
            print("-" * 70)
            self.plot_time_analysis()
            print("\n3️⃣  Análise do Peso da Heurística")
            print("-" * 70)
            self.plot_heuristic_analysis()
            print("\n4️⃣  Matriz de Correlação")
            print("-" * 70)
            self.plot_comparison_matrix()
            print("\n5️⃣  Análise Estatística")
            self.run_statistical_analysis()
            print("\n" + "=" * 70)
            print("✅ Análise completa!")
            print("=" * 70)
            print("\n📁 Gráficos salvos em 'results/':")
            print("   • results/exploration_analysis.png")
            print("   • results/time_analysis.png")
            print("   • results/heuristic_analysis.png")
            print("   • results/correlation_matrix.png")
        except Exception as e:
            print(f"❌ Erro durante a análise: {e}")
            print("Certifique-se de que os arquivos de teste existem em 'results/'")


def main():
    print("\n" + "=" * 70)
    print("🎯 FRAMEWORK DE TESTES E ANÁLISE MCTS")
    print("=" * 70)
    print("\nO que deseja fazer?")
    print("1. Executar testes MCTS")
    print("2. Analisar resultados dos testes")
    print("3. Executar testes E análise")
    try:
        choice = input("\nEscolha (1/2/3): ").strip()
    except KeyboardInterrupt:
        print("\n\n❌ Operação cancelada pelo usuário")
        return
    os.makedirs('results', exist_ok=True)
    if choice == '1':
        try:
            num_games = int(input("Número de jogos: ").strip() or "3")
        except ValueError:
            num_games = 3
        tester = MCTSTester()
        tester.run_all_tests(num_games_per_test=num_games)
    elif choice == '2':
        analyzer = MCTSAnalyzer()
        analyzer.run_all_analysis()
    elif choice == '3':
        try:
            num_games = int(input("Número de jogos: ").strip() or "3")
        except ValueError:
            num_games = 3
        tester = MCTSTester()
        tester.run_all_tests(num_games_per_test=num_games)
        analyzer = MCTSAnalyzer()
        analyzer.run_all_analysis()
    else:
        print("❌ Opção inválida!")
    print("\n" + "=" * 70 + "\n")


if __name__ == '__main__':
    main()
