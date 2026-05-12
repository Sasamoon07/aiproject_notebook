import numpy as np
from game import constants as c
from dataclasses import dataclass, field


@dataclass
class Board:
    """Representa o tabuleiro do jogo PopOut."""

    rows: int = c.ROWS
    columns: int = c.COLUMNS
    board: np.ndarray = field(default_factory=lambda: np.zeros((6,7)))

    def get_board(self) -> np.ndarray:
        """Retorna a matriz numpy que representa o tabuleiro."""
        return self.board

    def print_board(self) -> None:
        """Imprime o tabuleiro no terminal invertendo as linhas para visualização."""
        flipped = np.flip(self.board, 0)
        for row in flipped:
            for cell in row:
                if cell == 0:
                    print("-", end="")
                elif cell == 1:
                    print("X", end="")
                elif cell == 2:
                    print("O", end="")
            print()
