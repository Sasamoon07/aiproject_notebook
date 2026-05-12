from game import rules as game
from game import constants as c


class Interface:
    """Interface de texto para jogar o PopOut no terminal."""

    def __init__(self):
        self.screen = None  # Compatibilidade com interfaces gráficas futuras
        self.width = 700
        self.pixels = 100

    def start_game(self, board_obj):
        """Loop principal do jogo que alterna entre jogadores e verifica fim de partida."""
        board = board_obj.get_board()
        turn = c.PLAYER1_PIECE
        game_mode = self.select_game_mode()

        while True:
            print(f"\nIt is now {'X' if turn == 1 else 'O'}’s turn.")
            board_obj.print_board()

            if game_mode == 1:
                move = self.get_human_move(board, turn)
            elif game_mode == 2:
                if turn == c.PLAYER1_PIECE:
                    move = self.get_human_move(board, turn)
                else:
                    move = game.get_ai_move(board, game_mode, turn)
            elif game_mode == 3:
                move = game.get_ai_move(board, game_mode, turn)

            game.make_move(board_obj, self, board, turn, move)

            if game.winning_move(board, turn):
                print(f"Player {'X' if turn == 1 else 'O'} wins!")
                break
            elif game.is_game_tied(board):
                print("It's a draw!")
                break

            turn = c.PLAYER2_PIECE if turn == c.PLAYER1_PIECE else c.PLAYER1_PIECE

    def select_game_mode(self):
        """Solicita ao usuário o modo de jogo desejado."""
        print("Select game mode:")
        print("1. Human vs Human")
        print("2. Human vs Computer")
        print("3. Computer vs Computer")
        return int(input("Enter mode (1-3): "))

    def get_human_move(self, board, turn):
        """Solicita ao jogador humano que escolha um movimento válido."""
        moves = game.available_moves(board, turn)
        print("Available moves:")
        column_actions = {}
        for move in moves:
            col, action = move
            column_actions.setdefault(col, []).append(action)

        for col in sorted(column_actions.keys()):
            actions = ', '.join(column_actions[col])
            print(f"Column {col+1}: {actions}")

        while True:
            try:
                inp = input("Enter move (e.g., 'drop 1' or 'pop 3'): ").strip().lower()
                parts = inp.split()
                if len(parts) != 2:
                    print("Invalid format. Use 'action column' like 'drop 1'.")
                    continue
                action, col_str = parts
                col = int(col_str) - 1
                if action not in ['drop', 'pop']:
                    print("Invalid action. Use 'drop' or 'pop'.")
                    continue
                if col not in column_actions or action not in column_actions[col]:
                    print("Invalid move. Check available moves.")
                    continue
                return (col, action)
            except ValueError:
                print("Invalid input. Enter like 'drop 1'.")

    def draw_new_piece(self, row, col, turn):
        """Placeholder para interface gráfica; aqui não desenha nada."""
        pass
