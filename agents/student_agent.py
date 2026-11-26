"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
import constants
from helpers import LINES, check_winner, copy_state, execute_move, get_valid_moves, top_view
import time

LINE_WEIGHTS = (0, 1, 4, 12)
WIN_SCORE = 100000  # Larger than any possible non-terminal line evaluation.
TIME_MARGIN = 0.2


class SearchTimeout(Exception):
    """Internal signal: abandon an unfinished depth, not the whole step()."""


def evaluate(board, reserves, player):
    """从 player 的视角评估非终局，正分有利，负分不利。"""
    # 保留 reserves 参数，后续可以把库存加入评估。
    # 只看每格最上层的棋子，被盖住的棋子不计入连线。
    owners, _ = top_view(board)
    owners = owners.tolist()
    opponent = 3 - player
    win_length = constants.WIN_LENGTH
    score = 0

    for line in LINES[win_length]:
        line_owners = [owners[row][col] for row, col in line]
        if constants.OBSTACLE in line_owners:
            continue

        own_count = line_owners.count(player)
        opponent_count = line_owners.count(opponent)

        # 一条线只含一方棋子和空格时才计分。双方共用同一组权重。
        # 已经连成的线交给胜负判定处理。
        if opponent_count == 0 and own_count < win_length:
            score += LINE_WEIGHTS[own_count]
        elif own_count == 0 and opponent_count < win_length:
            score -= LINE_WEIGHTS[opponent_count]

    return score


@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """One agent instance per game; all runtime logic stays in this file."""
        super().__init__()
        self.name = "StudentAgent"
        self.turn_count = 0
        self.completed_depth = 0
        self.nodes_searched = 0
        self.last_score = None

    def _check_time(self):
        if time.perf_counter() >= self.deadline:
            raise SearchTimeout

    def _winner_score(self, winner, ply):
        # Prefer earlier wins and, when loss is forced, later losses.
        if winner == self.root_player:
            return WIN_SCORE - ply
        return -WIN_SCORE + ply

    def _minimax(self, board, reserves, player, depth, alpha, beta, ply):
        """Alpha-beta minimax; every score is from root_player's perspective."""
        self._check_time()
        self.nodes_searched += 1

        # The previous mover is 3 - player. The helper checks their opponent
        # first, including moves that leave BOTH players with a winning line.
        winner = check_winner(board, 3 - player)
        if winner:
            return self._winner_score(winner, ply)
        # A win on the final ply takes priority over the draw limit.
        if ply >= constants.MAX_PLIES:
            return 0

        moves = get_valid_moves(board, reserves, player)
        if not moves:
            if constants.ALLOW_MOVES:
                return self._winner_score(3 - player, ply)
            # Optional placement-only rules: pass, or draw if both are stuck.
            if not get_valid_moves(board, reserves, 3 - player):
                return 0
            if depth > 0:
                return self._minimax(board, reserves, 3 - player, depth - 1,
                                     alpha, beta, ply + 1)

        # Terminal rules must be checked even at the depth boundary.
        if depth == 0:
            self._check_time()
            return evaluate(board, reserves, self.root_player)

        maximizing = player == self.root_player
        value = float("-inf") if maximizing else float("inf")
        for move in moves:
            self._check_time()
            next_board, next_reserves = copy_state(board, reserves)
            execute_move(next_board, next_reserves, player, move)
            score = self._minimax(next_board, next_reserves, 3 - player,
                                  depth - 1, alpha, beta, ply + 1)
            if maximizing:
                value = max(value, score)
                alpha = max(alpha, value)
            else:
                value = min(value, score)
                beta = min(beta, value)
            if alpha >= beta:
                break
        return value

    def _search_root(self, board, reserves, moves, depth, ply):
        """Return a result only after this entire depth has been resolved."""
        alpha, beta = float("-inf"), float("inf")
        best_move, best_score = moves[0], float("-inf")
        ranked = []
        for move in moves:
            self._check_time()
            next_board, next_reserves = copy_state(board, reserves)
            execute_move(next_board, next_reserves, self.root_player, move)
            score = self._minimax(next_board, next_reserves, 3 - self.root_player,
                                  depth - 1, alpha, beta, ply + 1)
            self._check_time()
            ranked.append((score, move))
            if score > best_score:
                best_move, best_score = move, score
            alpha = max(alpha, best_score)

        # Cut-off scores can be bounds; use them ONLY for move ordering.
        # A fresh full-window root search is performed at each depth.
        ranked.sort(key=lambda item: item[0], reverse=True)
        self._check_time()
        return best_move, best_score, [move for _, move in ranked]

    def step(self, board, reserves, player, opponent):
        """Return the last completed iteration's move before the 2 s limit."""
        start = time.perf_counter()
        self.deadline = start + max(0.0, constants.STEP_TIME_LIMIT - TIME_MARGIN)
        self.root_player = player
        # With tournament movement rules every player is called on every turn.
        ply = 2 * self.turn_count + player - 1
        self.turn_count += 1
        self.completed_depth = 0
        self.nodes_searched = 0
        self.last_score = None

        moves = get_valid_moves(board, reserves, player)
        # The framework calls step() only when at least one legal move exists.
        best_move = moves[0]
        try:
            for depth in range(1, constants.MAX_PLIES - ply + 1):
                self._check_time()
                move, score, ordered_moves = self._search_root(
                    board, reserves, moves, depth, ply)
                self._check_time()
                # Commit the new choice atomically only after a complete depth.
                best_move = move
                moves = ordered_moves
                self.completed_depth = depth
                self.last_score = score
                # A terminal-valued root result proves a forced win/loss.
                if abs(score) >= WIN_SCORE - constants.MAX_PLIES:
                    break
        except SearchTimeout:
            pass
        return best_move


