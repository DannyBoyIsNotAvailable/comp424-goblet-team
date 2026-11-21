"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
import constants
from helpers import LINES, check_winner, copy_state, execute_move, get_valid_moves, top_view
import numpy as np
import time

LINE_WEIGHTS = (0, 1, 4, 12)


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
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.
        # 下面的 TODO 是原模板对后续搜索实现的提醒。
        # TODO: replace with your search. Keep (time.perf_counter() - start) < STEP_TIME_LIMIT - margin.

        # 预留 0.2 秒给检查开销和返回走法。
        deadline = time.perf_counter() + constants.STEP_TIME_LIMIT - 0.2
        moves = get_valid_moves(board, reserves, player)
        candidates = []

        # 进攻：能一步取胜就直接走，其他未分胜负的局面留给防守检查。
        for move in moves:
            if time.perf_counter() >= deadline:
                break

            # 在棋盘和库存的副本上试走，避免影响原局面和其他候选。
            next_board, next_reserves = copy_state(board, reserves)
            execute_move(next_board, next_reserves, player, move)

            # player 是刚走棋的人。若这步露出对手的四连，框架会判对手胜。
            winner = check_winner(next_board, player)
            if winner == player:
                return move
            if winner == 0:
                candidates.append((move, next_board, next_reserves))

        # 防守：用第一轮保存的局面模拟对手的每个合法回复。
        best_safe_moves = []
        best_score = float("-inf")
        for move, next_board, next_reserves in candidates:
            if time.perf_counter() >= deadline:
                break

            for reply in get_valid_moves(next_board, next_reserves, opponent):
                if time.perf_counter() >= deadline:
                    break

                reply_board, reply_reserves = copy_state(next_board, next_reserves)
                execute_move(reply_board, reply_reserves, opponent, reply)
                if check_winner(reply_board, opponent) == opponent:
                    break
            else:
                # 对手的回复全部检查完且没有一步胜招，这步才算安全。
                score = evaluate(next_board, next_reserves, player)
                if score > best_score:
                    best_score = score
                    best_safe_moves = [move]
                elif score == best_score:
                    best_safe_moves.append(move)

        # 最高分并列时随机选。没找到安全走法时，优先避免当场判负。
        pool = best_safe_moves or [move for move, _, _ in candidates] or moves
        return pool[np.random.randint(len(pool))]
