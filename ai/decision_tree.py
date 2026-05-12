# decision_tree.py
# Implementa uma árvore de decisão simples e classe de agentes baseada em árvores.
from typing import Union
import numpy as np
import pandas as pd
import random
import os
from pandas import DataFrame, Series, read_csv
from game import rules as game
from game import constants as c
from joblib import load, dump


class DTNode:
    """Nó da árvore de decisão com histórico de divisão e valor de folha."""

    def __init__(self, feature_index=None, feature_name=None, children=None, info_gain=None, split_values=None, leaf_value=None) -> None:
        self.feature_index = feature_index
        self.feature_name = feature_name
        self.children = children
        self.info_gain = info_gain
        self.split_values = split_values
        self.leaf_value = leaf_value


class DecisionTreeClassifier:
    """Classificador de árvore de decisão simples usando entropia ou índice de Gini."""

    def __init__(self, max_depth: int = None, min_samples_split: int = None, criterium: str = 'entropy') -> None:
        self.root = None
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.criterium = criterium

    def fit(self, X_train: DataFrame, y_train: Series) -> None:
        """Treina a árvore de decisão a partir de um conjunto de dados."""
        X_train = self._discretize(X_train)
        dataset = pd.concat((X_train, y_train), axis=1)
        self.root = self._build_tree(dataset)

    def _build_tree(self, dataset: DataFrame, curr_depth: int = 0) -> DTNode:
        """Constroi recursivamente a árvore de decisão com base no ganho de informação."""
        X_train = dataset.iloc[:, :-1]
        y_train = dataset.iloc[:, -1]
        num_samples, num_features = X_train.shape

        if num_samples >= self.min_samples_split and curr_depth <= self.max_depth and not self._is_pure(y_train):
            best_split = self._get_best_split(dataset)
            if best_split["info_gain"] > 0:
                children = {
                    feature_value: self._build_tree(subset, curr_depth + 1)
                    for feature_value, subset in best_split["splits"].items()
                }
                return DTNode(best_split["feature_index"], best_split["feature_name"], children, best_split["info_gain"], list(best_split["splits"].keys()))

        leaf_value = self._calculate_leaf_value(y_train)
        return DTNode(leaf_value=leaf_value)

    def _calculate_leaf_value(self, y_train: Series) -> any:
        """Escolhe a classe mais frequente no conjunto alvo."""
        y_train = list(y_train)
        return max(y_train, key=y_train.count)

    def _discretize(self, df: DataFrame) -> DataFrame:
        """Converte colunas numéricas em faixas categóricas para facilitar divisão."""
        df = df.copy()
        for col in df.columns:
            if df[col].dtype in ['float64', 'int64']:
                df[col] = pd.cut(df[col], bins=3, labels=['low', 'medium', 'high'])
        return df

    def _is_pure(self, target_column: Series) -> bool:
        """Verifica se todos os valores da coluna alvo são iguais."""
        return len(set(target_column)) == 1

    def _get_best_split(self, dataset: DataFrame) -> dict:
        """Encontra o melhor ponto de divisão para maximizar o ganho de informação."""
        best_split = {}
        max_info_gain = -float("inf")
        num_features = dataset.shape[1] - 1

        for feature_index in range(num_features):
            feature_name = dataset.columns[feature_index]
            splits = self._discrete_split(dataset, feature_index)
            info_gain = self._discrete_info_gain(dataset.iloc[:, -1], splits)
            if info_gain > max_info_gain:
                best_split = self._update_best_split(feature_index, feature_name, info_gain, splits)
                max_info_gain = info_gain

        return best_split

    def _update_best_split(self, feature_index, feature_name, info_gain, splits) -> dict:
        """Retorna a estrutura do melhor corte encontrado."""
        return {
            "feature_index": feature_index,
            "feature_name": feature_name,
            "info_gain": info_gain,
            "splits": splits,
        }

    def _discrete_split(self, dataset: DataFrame, feature_index: int) -> dict:
        """Divide o dataset com base nos valores discretos de uma feature."""
        splits = {}
        for feature_value in dataset.iloc[:, feature_index].unique():
            splits[feature_value] = dataset[dataset.iloc[:, feature_index] == feature_value]
        return splits

    def _discrete_info_gain(self, y_train: Series, splits: dict) -> float:
        """Calcula o ganho de informação após uma divisão."""
        weight_average = sum((len(subset) / len(y_train)) * self._get_impurity(subset.iloc[:, -1]) for subset in splits.values())
        return self._get_impurity(y_train) - weight_average

    def _get_impurity(self, y_train: Series) -> float:
        """Retorna a impureza do conjunto alvo de acordo com o critério escolhido."""
        return self._entropy(y_train) if self.criterium == "entropy" else self._gini_index(y_train)

    def _entropy(self, y_train: Series) -> float:
        """Calcula a entropia da distribuição de classes."""
        class_labels = list(set(y_train))
        probabilities = [y_train.tolist().count(label) / len(y_train) for label in class_labels]
        return -sum(p * np.log2(p) for p in probabilities if p > 0)

    def _gini_index(self, y_train: Series) -> float:
        """Calcula o índice de Gini da distribuição de classes."""
        class_labels = list(set(y_train))
        probabilities = [y_train.tolist().count(label) / len(y_train) for label in class_labels]
        return 1 - sum(p ** 2 for p in probabilities)

    def predict(self, X_test: DataFrame) -> list:
        """Faz previsões para um conjunto de testes a partir da árvore construída."""
        return [self.make_prediction(row, self.root) for _, row in X_test.iterrows()]

    def make_prediction(self, row: tuple, node: DTNode) -> Union[any, None]:
        """Percorre a árvore para prever a classe de uma amostra."""
        while node and node.leaf_value is None:
            value = row.iloc[node.feature_index] if hasattr(row, 'iloc') else row[node.feature_index]
            if value in node.children:
                node = node.children[value]
            else:
                if node.children:
                    node = node.children[next(iter(node.children))]
                else:
                    return None
        return node.leaf_value if node else None


class DecisionTree:
    """Encapsula o uso prático da árvore de decisão em diferentes modos de operação."""

    def __init__(self, mode='iris'):
        self.mode = mode
        self.clf = None
        self.initialize_model()

    def initialize_model(self):
        """Inicializa o modelo carregando um arquivo salvo ou treinando um novo."""
        if self.mode == 'iris':
            self._initialize_iris_model()
        elif self.mode == 'popout':
            self._initialize_popout_model()

    def _initialize_iris_model(self):
        """Tenta carregar o modelo Iris salvo ou treina um novo se não existir."""
        try:
            self.clf = load("model/iris_model.joblib")
        except FileNotFoundError:
            df = read_csv("datasets/iris.csv")
            if 'ID' in df.columns:
                df = df.drop('ID', axis=1)
            X = df.iloc[:, :-1]
            y = df.iloc[:, -1]
            self.clf = DecisionTreeClassifier(3, 2, "entropy")
            self.clf.fit(X, y)
            os.makedirs('model', exist_ok=True)
            dump(self.clf, "model/iris_model.joblib")

    def _initialize_popout_model(self):
        """Tenta carregar o modelo PopOut salvo ou treina um novo se não existir."""
        try:
            self.clf = load("model/popout_model.joblib")
        except FileNotFoundError:
            df = read_csv("datasets/popout_dt.csv")
            X = df.iloc[:, :-1]
            y = df.iloc[:, -1]
            self.clf = DecisionTreeClassifier(5, 2, "entropy")
            self.clf.fit(X, y)
            os.makedirs('model', exist_ok=True)
            dump(self.clf, "model/popout_model.joblib")

    def predict_iris(self, sepal_length, sepal_width, petal_length, petal_width):
        """Prediz a classe Iris para uma amostra de entrada."""
        X_test = pd.DataFrame([[sepal_length, sepal_width, petal_length, petal_width]])
        return self.clf.predict(X_test)[0]

    def play(self, board, current_player):
        """Escolhe um movimento para o jogo PopOut usando a árvore de decisão."""
        possible_plays = game.available_moves(board, current_player)
        possible_states = []
        for play in possible_plays:
            new_board = game.simulate_move(board, current_player, play)
            possible_states.append((play, new_board))

        board_dicts = [game.to_dict(board) for _, board in possible_states]
        df = pd.DataFrame(board_dicts)
        df = self.clf._discretize(df)
        predictions = self.clf.predict(df)

        prediction_dict = {}
        for i, prediction in enumerate(predictions):
            prediction_dict.setdefault(prediction, []).append(possible_states[i][0])

        if c.WIN in prediction_dict:
            return random.choice(prediction_dict[c.WIN])
        elif c.DRAW in prediction_dict:
            return random.choice(prediction_dict[c.DRAW])
        elif c.LOSS in prediction_dict:
            return random.choice(prediction_dict[c.LOSS])
        else:
            return random.choice(possible_plays)


class IrisDecisionTree:
    """Árvore de decisão especializada para o dataset Iris."""

    def __init__(self):
        self.root = None
        self.clf = None
        self.train()

    def train(self):
        df = read_csv("datasets/iris.csv")
        if 'ID' in df.columns:
            df = df.drop('ID', axis=1)
        X = df.iloc[:, :-1]
        y = df.iloc[:, -1]
        self.clf = DecisionTreeClassifier(max_depth=15, min_samples_split=2, criterium='entropy')
        self.clf.fit(X, y)
        self.root = self.clf.root

    def predict(self, X_test):
        return self.clf.predict(X_test)


class PopOutDecisionTree:
    """Árvore de decisão especializada para o dataset PopOut."""

    def __init__(self):
        self.root = None
        self.clf = None
        self.train()

    def train(self):
        df = read_csv("datasets/popout_dt.csv")
        X = df.iloc[:, :-1]
        y = df.iloc[:, -1]
        self.clf = DecisionTreeClassifier(max_depth=15, min_samples_split=2, criterium='entropy')
        self.clf.fit(X, y)
        self.root = self.clf.root

    def predict(self, X_test):
        return self.clf.predict(X_test)
