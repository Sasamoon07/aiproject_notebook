#!/usr/bin/env python3
"""
Decision Trees para o Projeto PopOut
Implementa duas árvores de decisão: uma para Iris e outra para PopOut
Inclui sistema de comparação entre as duas.
"""

import numpy as np
import pandas as pd
import time
import os
import sys
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import seaborn as sns
import numpy as np

# Helpers para métricas e separação de dados sem scikit-learn
def train_test_split(X: pd.DataFrame, y: pd.Series, test_size: float = 0.3, random_state: Optional[int] = None, stratify: Optional[pd.Series] = None):
    if random_state is not None:
        np.random.seed(random_state)

    if stratify is None:
        indices = np.arange(len(X))
        np.random.shuffle(indices)
        split = int(len(indices) * (1 - test_size))
        train_idx, test_idx = indices[:split], indices[split:]
        return X.iloc[train_idx].reset_index(drop=True), X.iloc[test_idx].reset_index(drop=True), y.iloc[train_idx].reset_index(drop=True), y.iloc[test_idx].reset_index(drop=True)

    labels = stratify.unique()
    train_indices, test_indices = [], []

    for label in labels:
        label_idx = np.where(stratify.values == label)[0]
        np.random.shuffle(label_idx)
        split = int(len(label_idx) * (1 - test_size))
        train_indices.extend(label_idx[:split])
        test_indices.extend(label_idx[split:])

    np.random.shuffle(train_indices)
    np.random.shuffle(test_indices)
    return X.iloc[train_indices].reset_index(drop=True), X.iloc[test_indices].reset_index(drop=True), y.iloc[train_indices].reset_index(drop=True), y.iloc[test_indices].reset_index(drop=True)


def classification_report_dict(y_true: pd.Series, y_pred: List) -> Dict:
    labels = sorted(set(y_true.tolist()) | set(y_pred))
    report = {}
    total = len(y_true)
    weighted_precision = weighted_recall = weighted_f1 = 0.0

    for label in labels:
        tp = sum((y_pred_i == label) and (y_true_i == label) for y_pred_i, y_true_i in zip(y_pred, y_true.tolist()))
        fp = sum((y_pred_i == label) and (y_true_i != label) for y_pred_i, y_true_i in zip(y_pred, y_true.tolist()))
        fn = sum((y_pred_i != label) and (y_true_i == label) for y_pred_i, y_true_i in zip(y_pred, y_true.tolist()))
        support = sum(1 for y_true_i in y_true.tolist() if y_true_i == label)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        report[label] = {
            'precision': precision,
            'recall': recall,
            'f1-score': f1,
            'support': support,
        }

        weighted_precision += precision * support
        weighted_recall += recall * support
        weighted_f1 += f1 * support

    report['weighted avg'] = {
        'precision': weighted_precision / total if total > 0 else 0.0,
        'recall': weighted_recall / total if total > 0 else 0.0,
        'f1-score': weighted_f1 / total if total > 0 else 0.0,
        'support': total,
    }
    return report


def accuracy_score(y_true: pd.Series, y_pred: List) -> float:
    return sum(1 for y_true_i, y_pred_i in zip(y_true.tolist(), y_pred) if y_true_i == y_pred_i) / len(y_true) if len(y_true) > 0 else 0.0


# Configuração do estilo dos gráficos
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Adiciona o diretório pai ao sys.path para imports funcionarem
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

from game import rules as game
from ai.decision_tree import DecisionTreeClassifier, DecisionTree


class PopOutDecisionTree:
    """Árvore de decisão especializada para o jogo PopOut"""

    def __init__(self, max_depth: int = 5, min_samples_split: int = 2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.classifier = None
        self.is_trained = False
        self.training_time = 0
        self.feature_names = [f'pos_{i}' for i in range(42)] + ['move']

    def load_dataset(self, filepath: str = 'datasets/popout_dt.csv') -> Tuple[pd.DataFrame, pd.Series]:
        """Carrega o dataset do PopOut"""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Dataset não encontrado: {filepath}")

        df = pd.read_csv(filepath)

        # Separa features e target
        X = df.iloc[:, :-1]  # Todas as colunas exceto a última
        y = df.iloc[:, -1]   # Última coluna (outcome)

        print(f"Dataset PopOut carregado: {len(df)} amostras, {len(X.columns)} features")
        print(f"Distribuição das classes: {y.value_counts().to_dict()}")

        return X, y

    def train(self, X: pd.DataFrame, y: pd.Series) -> None:
        """Treina a árvore de decisão"""
        start_time = time.time()

        # Cria e treina o classificador
        self.classifier = DecisionTreeClassifier(
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            criterium="entropy"
        )

        # Discretiza os dados
        X_discretized = self.classifier._discretize(X)

        # Treina o modelo
        self.classifier.fit(X_discretized, y)

        self.training_time = time.time() - start_time
        self.is_trained = True

        print(f"Treinamento concluído em {self.training_time:.2f}s")

    def predict(self, X: pd.DataFrame) -> List:
        """Faz previsões"""
        if not self.is_trained:
            raise ValueError("Modelo não foi treinado ainda")

        # Discretiza os dados de teste
        X_discretized = self.classifier._discretize(X)
        return self.classifier.predict(X_discretized)

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict:
        """Avalia o desempenho do modelo"""
        if not self.is_trained:
            raise ValueError("Modelo não foi treinado ainda")

        y_pred = self.predict(X_test)

        # Calcula métricas
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report_dict(y_test, y_pred)

        return {
            'accuracy': accuracy,
            'precision': report['weighted avg']['precision'],
            'recall': report['weighted avg']['recall'],
            'f1_score': report['weighted avg']['f1-score'],
            'predictions': y_pred,
            'report': report
        }

    def predict_game_move(self, board: np.ndarray, current_player: int) -> Tuple[int, str]:
        """
        Usa a árvore para sugerir um movimento no jogo
        Retorna (coluna, tipo_movimento) baseado na previsão
        """
        if not self.is_trained:
            raise ValueError("Modelo não foi treinado ainda")

        possible_moves = game.available_moves(board, current_player)

        if not possible_moves:
            return (0, 'drop')  # Movimento padrão se nenhum disponível

        # Avalia cada movimento possível
        best_move = None
        best_score = -float('inf')

        for move in possible_moves:
            # Simula o movimento
            simulated_board = game.simulate_move(board, current_player, move)

            # Converte para formato de entrada da árvore
            board_dict = game.to_dict(simulated_board)
            move_code = move[0] + (7 if move[1] == 'pop' else 0)

            # Cria DataFrame com uma linha
            features = list(board_dict.values()) + [move_code]
            X_test = pd.DataFrame([features], columns=self.feature_names)

            # Faz previsão
            prediction = self.predict(X_test)[0]

            # Atribui score baseado na previsão
            if prediction == 'win':
                score = 100
            elif prediction == 'draw':
                score = 50
            elif prediction == 'loss':
                score = 0
            else:
                score = 25  # caso indefinido

            if score > best_score:
                best_score = score
                best_move = move

        return best_move if best_move else possible_moves[0]


class IrisDecisionTree:
    """Árvore de decisão para o dataset Iris"""

    def __init__(self, max_depth: int = 3, min_samples_split: int = 2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.classifier = None
        self.is_trained = False
        self.training_time = 0
        self.feature_names = ['sepallength', 'sepalwidth', 'petallength', 'petalwidth']

    def load_dataset(self, filepath: str = 'datasets/iris.csv') -> Tuple[pd.DataFrame, pd.Series]:
        """Carrega o dataset Iris"""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Dataset não encontrado: {filepath}")

        df = pd.read_csv(filepath)

        # Remove coluna ID se existir
        if 'ID' in df.columns:
            df = df.drop('ID', axis=1)

        # Separa features e target
        X = df.iloc[:, :-1]  # Todas as colunas exceto a última
        y = df.iloc[:, -1]   # Última coluna (class)

        print(f"Dataset Iris carregado: {len(df)} amostras, {len(X.columns)} features")
        print(f"Classes: {sorted(y.unique())}")
        print(f"Distribuição: {y.value_counts().to_dict()}")

        return X, y

    def train(self, X: pd.DataFrame, y: pd.Series) -> None:
        """Treina a árvore de decisão"""
        start_time = time.time()

        # Cria e treina o classificador
        self.classifier = DecisionTreeClassifier(
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            criterium="entropy"
        )

        self.classifier.fit(X, y)

        self.training_time = time.time() - start_time
        self.is_trained = True

        print(f"Treinamento concluído em {self.training_time:.2f}s")

    def predict(self, X: pd.DataFrame) -> List:
        """Faz previsões"""
        if not self.is_trained:
            raise ValueError("Modelo não foi treinado ainda")

        return self.classifier.predict(X)

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict:
        """Avalia o desempenho do modelo"""
        if not self.is_trained:
            raise ValueError("Modelo não foi treinado ainda")

        y_pred = self.predict(X_test)

        # Calcula métricas
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report_dict(y_test, y_pred)

        return {
            'accuracy': accuracy,
            'precision': report['weighted avg']['precision'],
            'recall': report['weighted avg']['recall'],
            'f1_score': report['weighted avg']['f1-score'],
            'predictions': y_pred,
            'report': report
        }

    def predict_iris_flower(self, sepal_length: float, sepal_width: float,
                           petal_length: float, petal_width: float) -> str:
        """Prediz a espécie de uma flor Iris"""
        if not self.is_trained:
            raise ValueError("Modelo não foi treinado ainda")

        X_test = pd.DataFrame([[sepal_length, sepal_width, petal_length, petal_width]],
                             columns=self.feature_names)
        return self.predict(X_test)[0]


class DecisionTreeComparator:
    """Compara o desempenho das duas árvores de decisão"""

    def __init__(self):
        self.iris_tree = IrisDecisionTree()
        self.popout_tree = PopOutDecisionTree()
        self.results = {}

    def train_both_models(self) -> None:
        """Treina ambos os modelos"""
        print("🚀 Iniciando treinamento dos modelos...")

        # Treina árvore Iris
        print("\n🌸 Treinando árvore Iris...")
        try:
            X_iris, y_iris = self.iris_tree.load_dataset()
            self.iris_tree.train(X_iris, y_iris)
            print("✅ Árvore Iris treinada com sucesso")
        except Exception as e:
            print(f"❌ Erro ao treinar árvore Iris: {e}")

        # Treina árvore PopOut
        print("\n🎮 Treinando árvore PopOut...")
        try:
            X_popout, y_popout = self.popout_tree.load_dataset()
            self.popout_tree.train(X_popout, y_popout)
            print("✅ Árvore PopOut treinada com sucesso")
        except Exception as e:
            print(f"❌ Erro ao treinar árvore PopOut: {e}")

    def evaluate_both_models(self, test_size: float = 0.3) -> None:
        """Avalia ambos os modelos com dados de teste"""
        print("\n📊 Avaliando modelos...")

        # Avalia Iris
        try:
            X_iris, y_iris = self.iris_tree.load_dataset()
            X_train_iris, X_test_iris, y_train_iris, y_test_iris = train_test_split(
                X_iris, y_iris, test_size=test_size, random_state=42, stratify=y_iris
            )

            # Treina novamente com dados de treino
            self.iris_tree.train(X_train_iris, y_train_iris)

            # Avalia com dados de teste
            iris_results = self.iris_tree.evaluate(X_test_iris, y_test_iris)
            self.results['iris'] = iris_results

            print("✅ Avaliação Iris concluída")
        except Exception as e:
            print(f"❌ Erro na avaliação Iris: {e}")

        # Avalia PopOut
        try:
            X_popout, y_popout = self.popout_tree.load_dataset()
            X_train_popout, X_test_popout, y_train_popout, y_test_popout = train_test_split(
                X_popout, y_popout, test_size=test_size, random_state=42, stratify=y_popout
            )

            # Treina novamente com dados de treino
            self.popout_tree.train(X_train_popout, y_train_popout)

            # Avalia com dados de teste
            popout_results = self.popout_tree.evaluate(X_test_popout, y_test_popout)
            self.results['popout'] = popout_results

            print("✅ Avaliação PopOut concluída")
        except Exception as e:
            print(f"❌ Erro na avaliação PopOut: {e}")

    def generate_comparison_report(self) -> None:
        """Gera relatório de comparação"""
        print("\n" + "="*60)
        print("📈 RELATÓRIO DE COMPARAÇÃO - ÁRVORES DE DECISÃO")
        print("="*60)

        if 'iris' not in self.results or 'popout' not in self.results:
            print("❌ Dados insuficientes para comparação")
            return

        iris_res = self.results['iris']
        popout_res = self.results['popout']

        print("\n🌸 ÁRVORE IRIS (Classificação de Flores)")
        print(f"• Acurácia: {iris_res['accuracy']:.3f}")
        print(f"• Precision: {iris_res['precision']:.3f}")
        print(f"• Recall: {iris_res['recall']:.3f}")
        print(f"• F1-score: {iris_res['f1_score']:.3f}")
        print(f"• Tempo de treinamento: {iris_res.get('train_time', 0):.2f}s")

        print("\n🎮 ÁRVORE POPOUT (Previsão de Movimentos)")
        print(f"• Acurácia: {popout_res['accuracy']:.3f}")
        print(f"• Precision: {popout_res['precision']:.3f}")
        print(f"• Recall: {popout_res['recall']:.3f}")
        print(f"• F1-score: {popout_res['f1_score']:.3f}")
        print(f"• Tempo de treinamento: {popout_res.get('train_time', 0):.2f}s")

        # Comparação direta
        print("\n🔄 COMPARAÇÃO DIRETA")
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        for metric in metrics:
            iris_val = iris_res[metric]
            popout_val = popout_res[metric]
            diff = iris_val - popout_val
            winner = "Iris" if iris_val > popout_val else "PopOut" if popout_val > iris_val else "Empate"
            print(f"• {metric.title():<10}: Iris={iris_val:.3f}, PopOut={popout_val:.3f}, diff={diff:.3f} -> {winner}")

        print("\n📊 ANÁLISE")
        if iris_res['accuracy'] > popout_res['accuracy']:
            print("• A árvore Iris teve melhor desempenho geral")
        else:
            print("• A árvore PopOut teve melhor desempenho geral")

        print("• Diferença de complexidade: Iris (4 features) vs PopOut (43 features)")
        print("• Iris: problema de classificação bem definido com dados limpos")
        print("• PopOut: problema complexo com dados gerados por MCTS")

    def plot_comparison_charts(self) -> None:
        """Gera gráficos de comparação"""
        if not self.results:
            print("❌ Sem dados para gerar gráficos")
            return

        # Cria diretório para gráficos
        os.makedirs('results', exist_ok=True)

        # Gráfico de barras comparativo
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Comparação entre Árvores de Decisão', fontsize=16, fontweight='bold')

        models = ['Iris', 'PopOut']
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        colors = ['skyblue', 'lightcoral']

        for i, metric in enumerate(metrics):
            ax = axes[i//2, i%2]
            values = []

            for model in ['iris', 'popout']:
                if model in self.results:
                    values.append(self.results[model][metric])
                else:
                    values.append(0)

            bars = ax.bar(models, values, color=colors, alpha=0.7)
            ax.set_title(f'{metric.capitalize()}')
            ax.set_ylabel('Valor')
            ax.grid(True, alpha=0.3)

            # Adiciona valores nas barras
            for bar, value in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                       f'{value:.3f}', ha='center', va='bottom', fontweight='bold')

        plt.tight_layout()
        plt.savefig('results/decision_trees_comparison.png', dpi=300, bbox_inches='tight')
        
        # Não mostrar (plt.show() pode travar em ambientes sem display)
        # plt.show()

        print("✅ Gráfico de comparação salvo em results/decision_trees_comparison.png")

    def run_full_comparison(self) -> None:
        """Executa comparação completa"""
        print("🎯 Iniciando comparação completa das árvores de decisão...")

        self.train_both_models()
        self.evaluate_both_models()
        self.generate_comparison_report()
        self.plot_comparison_charts()
        self.visualize_trees()

        print("\n🎉 Comparação concluída!")

    def visualize_trees(self) -> None:
        """Gera visualizações das árvores treinadas."""
        print("\n🌳 Gerando visualizações das árvores...")

        # Criar diretório de resultados
        os.makedirs('results', exist_ok=True)

        # Visualização gráfica Iris
        if self.iris_tree.is_trained:
            visualizer = TreeVisualizer()
            visualizer.save_tree_visualization(self.iris_tree.classifier, "Iris", 
                                              "results/tree_iris_graphical.png")
            
            # Representação textual
            TreeTextVisualizer.print_tree(self.iris_tree.classifier, "Iris")
            TreeTextVisualizer.save_tree_text(self.iris_tree.classifier, "Iris",
                                             "results/tree_iris_text.txt")

        # Visualização gráfica PopOut
        if self.popout_tree.is_trained:
            visualizer = TreeVisualizer()
            visualizer.save_tree_visualization(self.popout_tree.classifier, "PopOut", 
                                              "results/tree_popout_graphical.png",
                                              max_depth=6)
            
            # Representação textual
            TreeTextVisualizer.print_tree(self.popout_tree.classifier, "PopOut", max_depth=8)
            TreeTextVisualizer.save_tree_text(self.popout_tree.classifier, "PopOut",
                                             "results/tree_popout_text.txt")

        print("\n✅ Todas as visualizações geradas!")


class TreeVisualizer:
    """Cria visualizações gráficas das árvores de decisão."""
    
    def __init__(self):
        self.fig = None
        self.ax = None
        self.x_offset = 0
        self.y_offset = 0
        
    def _compute_tree_size(self, node, depth=0, width_per_node=4):
        """Calcula largura e altura necessárias para a árvore."""
        if node.leaf_value is not None:  # Folha
            return width_per_node, 1
        
        total_width = 0
        max_height = 0
        
        if node.children:
            for child in node.children.values():
                w, h = self._compute_tree_size(child, depth + 1, width_per_node)
                total_width += w
                max_height = max(max_height, h)
        
        return max(total_width, width_per_node * 2), max_height + 1.5
    
    def _draw_node(self, node, x, y, dx, depth=0, max_depth=10):
        """Desenha um nó da árvore recursivamente."""
        if node is None:
            return
        
        # Desenhar caixa do nó
        if node.leaf_value is not None:  # Nó folha
            color = '#FFB6C1'  # Rosa claro
            label = f"CLASS:\n{node.leaf_value}"
            height = 0.6
        else:  # Nó de decisão
            color = '#87CEEB'  # Azul claro
            info_gain_val = node.info_gain if node.info_gain is not None else 0
            label = f"Feature {node.feature_index}\n(Gain: {info_gain_val:.3f})"
            height = 0.7
        
        # Desenhar retângulo
        box = FancyBboxPatch((x - 0.4, y - height/2), 0.8, height,
                             boxstyle="round,pad=0.05", 
                             edgecolor='black', facecolor=color,
                             linewidth=1.5, alpha=0.8)
        self.ax.add_patch(box)
        
        # Desenhar texto
        self.ax.text(x, y, label, ha='center', va='center',
                    fontsize=8, fontweight='bold')
        
        # Processar filhos
        if node.children and depth < max_depth:
            num_children = len(node.children)
            child_dx = dx / (num_children + 1) if num_children > 0 else dx
            
            for i, (value, child) in enumerate(node.children.items()):
                child_x = x - dx/2 + (i + 1) * dx / (num_children + 1)
                child_y = y - 2.0
                
                # Desenhar linha
                self.ax.plot([x, child_x], [y - 0.25, child_y + 0.25],
                           'k-', linewidth=1, alpha=0.6)
                
                # Desenhar rótulo da aresta
                mid_x = (x + child_x) / 2
                mid_y = (y + child_y) / 2
                self.ax.text(mid_x, mid_y + 0.1, f"= {value}",
                           fontsize=6, ha='center', style='italic',
                           bbox=dict(boxstyle='round,pad=0.2', 
                                   facecolor='white', alpha=0.7))
                
                # Recursivamente desenhar filho
                self._draw_node(child, child_x, child_y, 
                              child_dx, depth + 1, max_depth)
    
    def visualize_tree(self, tree, dataset_name, max_depth=6):
        """Visualiza uma árvore de decisão completa."""
        fig, ax = plt.subplots(figsize=(20, 16))
        self.fig = fig
        self.ax = ax
        
        # Calcular tamanho da árvore
        width, height = self._compute_tree_size(tree.root, width_per_node=4)
        
        # Desenhar árvore
        ax.set_xlim(-width/2 - 1, width/2 + 1)
        ax.set_ylim(-height - 1, 1)
        ax.axis('off')
        
        # Título
        plt.title(f'Decision Tree - {dataset_name} Dataset\n'
                 f'(ID3 Algorithm - Max Depth: {max_depth})',
                 fontsize=16, fontweight='bold', pad=20)
        
        # Desenhar árvore
        self._draw_node(tree.root, 0, 0, width/2, max_depth=max_depth)
        
        # Adicionar legenda
        leaf_patch = mpatches.Patch(color='#FFB6C1', label='Classification (Leaf)')
        node_patch = mpatches.Patch(color='#87CEEB', label='Decision Node')
        ax.legend(handles=[node_patch, leaf_patch], loc='upper right', fontsize=10)
        
        plt.tight_layout()
        return fig, ax
    
    def save_tree_visualization(self, tree, dataset_name, filename, max_depth=10):
        """Salva visualização da árvore em arquivo PNG."""
        fig, ax = self.visualize_tree(tree, dataset_name, max_depth)
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"✅ Árvore {dataset_name} salva em {filename}")
        plt.close(fig)


class TreeTextVisualizer:
    """Cria representações textuais (ASCII) das árvores de decisão."""
    
    @staticmethod
    def _format_tree(node, prefix="", is_last=True, depth=0, max_depth=10):
        """Formata árvore em formato ASCII/texto."""
        if node is None:
            return ""
        
        # Limite de profundidade
        if depth > max_depth:
            return prefix + "└── [MAX DEPTH REACHED]\n"
        
        result = ""
        
        # Nó atual
        if node.leaf_value is not None:  # Folha
            result += prefix + "├── 🎯 CLASS: " + str(node.leaf_value) + "\n"
        else:  # Nó de decisão
            result += prefix + "├── 📊 Feature[" + str(node.feature_index) + "]"
            if node.info_gain is not None:
                result += f" (InfoGain: {node.info_gain:.4f})\n"
            else:
                result += "\n"
        
        # Filhos
        if node.children:
            children_items = list(node.children.items())
            for i, (value, child) in enumerate(children_items):
                is_last_child = (i == len(children_items) - 1)
                child_prefix = prefix + ("    " if is_last else "│   ")
                
                # Rótulo da aresta
                edge_label = f"= {value} → "
                result += prefix + ("└── " if is_last_child else "├── ")
                result += edge_label + "\n"
                
                # Recursivamente processar filho (chamada recursiva corrigida)
                result += TreeTextVisualizer._format_tree(child, child_prefix, is_last_child,
                                          depth + 1, max_depth)
        
        return result
    
    @staticmethod
    def print_tree(tree, dataset_name, max_depth=8):
        """Imprime representação textual da árvore."""
        print(f"\n{'='*70}")
        print(f"📋 DECISION TREE - {dataset_name.upper()} DATASET")
        print(f"{'='*70}\n")
        
        text_repr = TreeTextVisualizer._format_tree(tree.root, max_depth=max_depth)
        print(text_repr)
        print(f"{'='*70}\n")
    
    @staticmethod
    def save_tree_text(tree, dataset_name, filename):
        """Salva representação textual da árvore em arquivo."""
        with open(filename, 'w') as f:
            f.write(f"DECISION TREE - {dataset_name.upper()} DATASET\n")
            f.write("="*70 + "\n\n")
            
            text_repr = TreeTextVisualizer._format_tree(tree.root, max_depth=15)
            f.write(text_repr)
            
            f.write("\n" + "="*70 + "\n")
        
        print(f"✅ Representação textual salva em {filename}")


def main():
    """Função principal"""
    comparator = DecisionTreeComparator()
    comparator.run_full_comparison()


if __name__ == '__main__':
    main()