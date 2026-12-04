"""Student agent: iterative-deepening alpha-beta (negamax) on bitboards.

Design summary
- State: 6 bitboards (player 1 S/M/L, player 2 S/M/L) + 6 reserve counters + obstacle mask.
- Search: iterative deepening negamax with alpha-beta, a transposition table, killer moves and
  a history heuristic for move ordering. Stops at a time budget well under the 2 s limit.
- Terminal checks follow the referee: after a move the opponent's line is checked first
  (uncovering rule), then the mover's.
- Evaluation: open-line counting from the side to move, plus a bonus for large/medium pieces
  still in reserve (they can cover threats later).
"""
from agents.agent import Agent
from store import register_agent
import constants
from helpers import LINES, Move, get_valid_moves
import time
import random

TIME_BUDGET = 1.55          # seconds of search per move (limit is 2.0 s)
MAX_DEPTH = 64
FULL = 0xFFFF
WIN = 1_000_000
INF = 2 * WIN

# Weight of an open line by number of own top pieces in it (index = count).
LINE_W = {3: (0, 2, 20, 0), 4: (0, 2, 10, 60, 0)}
# Value of a piece still in reserve, by size (S, M, L).
RESERVE_W = (0, 3, 7)
# Bonus when a 3-of-4 line's missing cell can be taken right now by the side to move.
THREAT_W = 40

EXACT, LOWER, UPPER = 0, 1, 2


class _Timeout(Exception):
    pass


def _to_bits(board, reserves):
    bb = [0] * 6
    obs = 0
    for r in range(4):
        for c in range(4):
            bit = 1 << (r * 4 + c)
            for s in range(3):
                v = int(board[r, c, s])
                if v == 1:
                    bb[s] |= bit
                elif v == 2:
                    bb[3 + s] |= bit
                elif v == 3:
                    obs |= bit
    res = [int(reserves[1, s]) for s in range(3)] + [int(reserves[2, s]) for s in range(3)]
    return bb, res, obs


def _tops(bb):
    s1, m1, l1, s2, m2, l2 = bb
    L = l1 | l2
    ML = m1 | m2 | L
    return l1 | (m1 & ~L) | (s1 & ~ML), l2 | (m2 & ~L) | (s2 & ~ML)


@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        super().__init__()
        self.name = "StudentAgent"
        self.rng = random.Random()
        self.calls = 0
        # Zobrist keys: 6 bitboards x 16 cells, reserves (6 x 4 counts), side to move.
        z = random.Random(424)
        self.zp = [[z.getrandbits(64) for _ in range(16)] for _ in range(6)]
        self.zr = [[z.getrandbits(64) for _ in range(4)] for _ in range(6)]
        self.zside = z.getrandbits(64)

    # ------------------------------------------------------------------ helpers
    def _hash(self, bb, res, player):
        h = self.zside if player == 2 else 0
        for k in range(6):
            b = bb[k]
            while b:
                low = b & -b
                h ^= self.zp[k][low.bit_length() - 1]
                b ^= low
            h ^= self.zr[k][res[k]]
        return h

    def _gen(self, bb, res, player):
        s1, m1, l1, s2, m2, l2 = bb
        L = l1 | l2
        ML = m1 | m2 | L
        free = FULL & ~self.obs
        dest = (free & ~(s1 | s2 | ML), free & ~ML, free & ~L)
        k = 0 if player == 1 else 3
        out = []
        # Larger pieces first: they are usually the most forcing.
        for s in (2, 1, 0):
            if res[k + s]:
                d = dest[s]
                while d:
                    low = d & -d
                    out.append((-1, low.bit_length() - 1, s))
                    d ^= low
        if self.allow_moves:
            own = (bb[k] & ~ML, bb[k + 1] & ~L, bb[k + 2])
            for s in (2, 1, 0):
                src = own[s]
                while src:
                    sb = src & -src
                    src ^= sb
                    si = sb.bit_length() - 1
                    d = dest[s] & ~sb
                    while d:
                        low = d & -d
                        out.append((si, low.bit_length() - 1, s))
                        d ^= low
        return out

    def _apply(self, bb, res, player, mv, h):
        src, dst, s = mv
        k = (0 if player == 1 else 3) + s
        if src < 0:
            h ^= self.zr[k][res[k]]
            res[k] -= 1
            h ^= self.zr[k][res[k]]
        else:
            bb[k] &= ~(1 << src)
            h ^= self.zp[k][src]
        bb[k] |= 1 << dst
        h ^= self.zp[k][dst] ^ self.zside
        return h

    @staticmethod
    def _undo(bb, res, player, mv):
        src, dst, s = mv
        k = (0 if player == 1 else 3) + s
        bb[k] &= ~(1 << dst)
        if src < 0:
            res[k] += 1
        else:
            bb[k] |= 1 << src

    def _winner_after(self, bb, mover):
        t1, t2 = _tops(bb)
        mine, theirs = (t1, t2) if mover == 1 else (t2, t1)
        for m in self.lines:
            if theirs & m == m:
                return 3 - mover
        for m in self.lines:
            if mine & m == m:
                return mover
        return 0

    def _has_move(self, bb, res, player):
        """True if `player` has at least one legal move (bit tests only, no move list)."""
        s1, m1, l1, s2, m2, l2 = bb
        L = l1 | l2
        ML = m1 | m2 | L
        free = FULL & ~self.obs
        dest = (free & ~(s1 | s2 | ML), free & ~ML, free & ~L)
        k = 0 if player == 1 else 3
        for s in range(3):
            if res[k + s] and dest[s]:
                return True
        if self.allow_moves:
            # A top piece of size s never sits on a cell of dest[s] (its top is not smaller),
            # so any own top piece plus any destination cell is a legal move.
            own = (bb[k] & ~ML, bb[k + 1] & ~L, bb[k + 2])
            for s in range(3):
                if own[s] and dest[s]:
                    return True
        return False

    def _no_moves(self, bb, res, player, depth, alpha, beta, dist, h):
        """Value for `player` to move with no legal move, following the referee."""
        if self.allow_moves:
            return -(WIN - dist)              # moves allowed: no legal move = loss
        # Placement-only mode: both stuck = draw; only this player stuck = pass.
        if not self._has_move(bb, res, 3 - player):
            return 0
        if self.ply0 + dist + 1 >= constants.MAX_PLIES:
            return 0
        return -self._negamax(bb, res, 3 - player, depth - 1, -beta, -alpha, dist + 1,
                              h ^ self.zside)

    def _evaluate(self, bb, res, player):
        """Score for `player`, who is to move."""
        t1, t2 = _tops(bb)
        mine, theirs = (t1, t2) if player == 1 else (t2, t1)
        w = self.weights
        need = self.win_length - 1
        score = 0
        # Cells the side to move can reach with a large piece (reserve or own top large elsewhere).
        k = 0 if player == 1 else 3
        s1, m1, l1, s2, m2, l2 = bb
        L = l1 | l2
        can_large = res[k + 2] > 0 or (self.allow_moves and bb[k + 2] != 0)
        for m in self.lines:
            a = mine & m
            b = theirs & m
            if a and not b:
                n = a.bit_count()
                score += w[n]
                if n == need:
                    score += THREAT_W  # side to move: an open 3 is nearly a win
            elif b and not a:
                score -= w[b.bit_count()]
            elif a and b and can_large and a.bit_count() == need:
                # The one opponent cell may be coverable by our large piece.
                if (b & ~L) and (b & ~L) == b:
                    score += w[need] // 2
        for s in (1, 2):
            score += RESERVE_W[s] * (res[k + s] - res[(3 - k) + s])
        return score

    # ------------------------------------------------------------------ search
    def step(self, board, reserves, player, opponent):
        start = time.perf_counter()
        self.deadline = start + TIME_BUDGET
        self.allow_moves = constants.ALLOW_MOVES
        self.win_length = constants.WIN_LENGTH
        bb, res, self.obs = _to_bits(board, reserves)
        self.lines = []
        for line in LINES[self.win_length]:
            m = 0
            for r, c in line:
                m |= 1 << (r * 4 + c)
            if not m & self.obs:
                self.lines.append(m)
        self.weights = LINE_W[self.win_length]
        # Approximate ply count (agent is created fresh each game).
        self.ply0 = 2 * self.calls + player - 1
        self.calls += 1
        self.nodes = 0
        self.tt = {}
        self.killers = [[None, None] for _ in range(MAX_DEPTH + 2)]
        self.history = {}

        root = self._gen(bb, res, player)
        if not root:  # cannot happen with moves allowed; fall back to the referee's generator
            return get_valid_moves(board, reserves, player)[0]
        self.rng.shuffle(root)
        h = self._hash(bb, res, player)

        # Immediate win / avoid immediate self-loss at the root (cheap, always completes).
        safe = []
        for mv in root:
            self._apply(bb, res, player, mv, h)
            w = self._winner_after(bb, player)
            self._undo(bb, res, player, mv)
            if w == player:
                return self._to_move(mv)
            if w == 0:
                safe.append(mv)
        moves = safe or root
        best = moves[0]
        self.last_depth = 0
        for depth in range(1, MAX_DEPTH + 1):
            try:
                val, mv = self._root(bb, res, player, depth, moves, h)
            except _Timeout:
                break
            best = mv
            self.last_depth = depth
            moves.remove(mv)
            moves.insert(0, mv)
            if abs(val) >= WIN - 1000:
                break
            # Don't start an iteration we almost certainly cannot finish.
            if time.perf_counter() - start > TIME_BUDGET * 0.45:
                break
        return self._to_move(best)

    @staticmethod
    def _to_move(mv):
        src, dst, s = mv
        return Move(None if src < 0 else divmod(src, 4), divmod(dst, 4), s)

    def _root(self, bb, res, player, depth, moves, h):
        alpha, beta = -INF, INF
        best_val, best_mv = -INF, moves[0]
        for mv in moves:
            v = self._child(bb, res, player, mv, depth, alpha, beta, 0, h)
            # Strict '>' only: after a cutoff, a move whose value equals alpha is just an
            # upper bound, so a random tie-break here could pick a worse move.
            if v > best_val:
                best_val, best_mv = v, mv
            if v > alpha:
                alpha = v
        return best_val, best_mv

    def _child(self, bb, res, player, mv, depth, alpha, beta, dist, h):
        h2 = self._apply(bb, res, player, mv, h)
        w = self._winner_after(bb, player)
        if w == player:
            v = WIN - dist
        elif w:
            v = -(WIN - dist)
        elif self.ply0 + dist + 1 >= constants.MAX_PLIES:
            v = 0
        else:
            v = -self._negamax(bb, res, 3 - player, depth - 1, -beta, -alpha, dist + 1, h2)
        self._undo(bb, res, player, mv)
        return v

    def _negamax(self, bb, res, player, depth, alpha, beta, dist, h):
        self.nodes += 1
        if self.nodes & 511 == 0 and time.perf_counter() > self.deadline:
            raise _Timeout
        if depth <= 0:
            # A leaf can still be terminal: the side to move may have no legal move. With moves
            # allowed this cannot happen (each side's large pieces, in reserve or on top on the
            # board, always have a cell without a large to go to: at most 6 larges, 15 cells),
            # so the check is skipped there to keep leaves fast.
            if not self.allow_moves and not self._has_move(bb, res, player):
                return self._no_moves(bb, res, player, depth, alpha, beta, dist, h)
            return self._evaluate(bb, res, player)

        alpha0 = alpha
        # The result depends on how many plies remain before the 100-ply draw, so that is part
        # of the key (same position at ply 93 and ply 97 can have different values).
        tt_key = (h, constants.MAX_PLIES - (self.ply0 + dist))
        entry = self.tt.get(tt_key)
        tt_move = None
        if entry is not None:
            e_depth, e_val, e_flag, tt_move = entry
            if e_depth >= depth:
                if e_flag == EXACT:
                    return e_val
                if e_flag == LOWER and e_val > alpha:
                    alpha = e_val
                elif e_flag == UPPER and e_val < beta:
                    beta = e_val
                if alpha >= beta:
                    return e_val

        moves = self._gen(bb, res, player)
        if not moves:
            return self._no_moves(bb, res, player, depth, alpha, beta, dist, h)

        # Move ordering: TT move, killers, then history score.
        hist = self.history
        kl = self.killers[dist] if dist < len(self.killers) else [None, None]

        def key(m):
            if m == tt_move:
                return 1 << 30
            if m == kl[0] or m == kl[1]:
                return 1 << 29
            return hist.get(m, 0)

        moves.sort(key=key, reverse=True)

        best, best_mv = -INF, moves[0]
        for mv in moves:
            v = self._child(bb, res, player, mv, depth, alpha, beta, dist, h)
            if v > best:
                best, best_mv = v, mv
                if v > alpha:
                    alpha = v
                    if alpha >= beta:
                        if dist < len(self.killers) and kl[0] != mv:
                            kl[1] = kl[0]
                            kl[0] = mv
                        hist[mv] = hist.get(mv, 0) + depth * depth
                        break

        flag = EXACT
        if best <= alpha0:
            flag = UPPER
        elif best >= beta:
            flag = LOWER
        # Mate scores depend on distance; only store non-mate values as-is.
        if abs(best) < WIN - 1000:
            self.tt[tt_key] = (depth, best, flag, best_mv)
        else:
            self.tt[tt_key] = (0, best, flag, best_mv)
        return best
