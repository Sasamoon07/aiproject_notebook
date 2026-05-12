from game.board import Board
from game.interface import Interface


def main() -> None:
    """Ponto de entrada do programa: cria o tabuleiro e inicia a interface de jogo."""
    board = Board()
    interface = Interface()
    interface.start_game(board)


if __name__ == "__main__":
    main()
