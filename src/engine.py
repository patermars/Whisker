"""UCI adapter for the Whisker policy network."""

from __future__ import annotations

import argparse
from collections import OrderedDict
from dataclasses import dataclass
import math
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any

import chess
import chess.polyglot
import numpy as np
import torch

from .prepare_data import encode_board
from .paths import PROJECT_ROOT
from .train import Whisker

MAX_BROWSER_THINK_TIME_SECONDS = 1.0
MIN_THINK_TIME_SECONDS = 0.02
MAX_QUIESCENCE_DEPTH = 8
DEFAULT_TT_ENTRIES = 32_768
MATE_SCORE_THRESHOLD = 0.98
SEARCH_EPSILON = 1e-6


@dataclass(frozen=True)
class TTEntry:
    depth: int
    score: float
    bound: int
    best_move: chess.Move | None


@dataclass(frozen=True)
class SearchLine:
    move: chess.Move
    score: float
    pv: tuple[chess.Move, ...]


@dataclass(frozen=True)
class SearchResult:
    lines: tuple[SearchLine, ...]
    depth: int
    nodes: int
    elapsed: float


TT_EXACT = 0
TT_LOWER = 1
TT_UPPER = 2
TTKey = tuple[int, int, int]


class _SearchTimeout(Exception):
    """Raised internally when a search reaches its time budget."""


def clock_time_budget(
    remaining_ms: int,
    increment_ms: int = 0,
    moves_to_go: int = 30,
    maximum_seconds: float | None = MAX_BROWSER_THINK_TIME_SECONDS,
) -> float:
    """Allocate a per-move budget, optionally applying a product-specific cap."""
    remaining = max(0, remaining_ms) / 1000.0
    increment = max(0, increment_ms) / 1000.0
    moves = max(8, moves_to_go)
    allocation = remaining / (moves + 5) + increment * 0.8
    allocation = max(MIN_THINK_TIME_SECONDS, allocation)
    return min(maximum_seconds, allocation) if maximum_seconds is not None else allocation


def uci_time_budget(
    command: str,
    board: chess.Board,
    maximum_seconds: float | None = None,
) -> tuple[float | None, int | None]:
    """Return (time budget, optional depth limit) for a UCI ``go`` command."""
    tokens = command.split()
    values: dict[str, int] = {}
    for index, token in enumerate(tokens[:-1]):
        if token in {"wtime", "btime", "winc", "binc", "movestogo", "movetime", "depth"}:
            try:
                values[token] = int(tokens[index + 1])
            except ValueError:
                continue

    depth_limit = max(1, values["depth"]) if "depth" in values else None
    if "movetime" in values:
        requested = max(0, values["movetime"]) / 1000.0 * 0.9
        budget = max(MIN_THINK_TIME_SECONDS, requested)
        return (min(maximum_seconds, budget) if maximum_seconds is not None else budget), depth_limit

    clock_key = "wtime" if board.turn == chess.WHITE else "btime"
    increment_key = "winc" if board.turn == chess.WHITE else "binc"
    if clock_key not in values:
        # A depth-limited search ends at that depth; an unbounded go command
        # continues until UCI sends stop.
        return maximum_seconds, depth_limit
    return (
        clock_time_budget(
            values[clock_key],
            values.get(increment_key, 0),
            values.get("movestogo", 30),
            maximum_seconds=maximum_seconds,
        ),
        depth_limit,
    )


def _material_and_endgame_score(board: chess.Board) -> tuple[float, float]:
    """Return a white-perspective heuristic score and remaining phase weight."""
    piece_values = {
        chess.PAWN: 1.0,
        chess.KNIGHT: 3.15,
        chess.BISHOP: 3.3,
        chess.ROOK: 5.0,
        chess.QUEEN: 9.0,
    }
    phase_values = {
        chess.KNIGHT: 1,
        chess.BISHOP: 1,
        chess.ROOK: 2,
        chess.QUEEN: 4,
    }
    score = 0.0
    phase = 0
    pawns_by_color = {
        chess.WHITE: list(board.pieces(chess.PAWN, chess.WHITE)),
        chess.BLACK: list(board.pieces(chess.PAWN, chess.BLACK)),
    }

    for square, piece in board.piece_map().items():
        if piece.piece_type in piece_values:
            value = piece_values[piece.piece_type]
            score += value if piece.color == chess.WHITE else -value
            phase += phase_values.get(piece.piece_type, 0)
        elif piece.piece_type == chess.KING:
            file_index = chess.square_file(square)
            rank_index = chess.square_rank(square)
            center_distance = max(abs(file_index - 3.5), abs(rank_index - 3.5))
            centrality = (3.5 - center_distance) / 3.5
            score += (0.22 * centrality) if piece.color == chess.WHITE else -(0.22 * centrality)

    kings = {color: board.king(color) for color in (chess.WHITE, chess.BLACK)}

    # Reward passed-pawn progress, support, and promotion races. These terms
    # matter most when there is little material left, where one tempo decides
    # whether the defender can reach the promotion square.
    for color in (chess.WHITE, chess.BLACK):
        enemy_pawns = pawns_by_color[not color]
        sign = 1.0 if color == chess.WHITE else -1.0
        for square in pawns_by_color[color]:
            file_index = chess.square_file(square)
            rank_index = chess.square_rank(square)
            direction = 1 if color == chess.WHITE else -1
            is_passed = not any(
                abs(chess.square_file(enemy_square) - file_index) <= 1
                and (chess.square_rank(enemy_square) - rank_index) * direction > 0
                for enemy_square in enemy_pawns
            )
            if is_passed:
                progress = rank_index - 1 if color == chess.WHITE else 6 - rank_index
                promotion_rank = 7 if color == chess.WHITE else 0
                promotion_steps = abs(promotion_rank - rank_index)
                enemy_king = kings[not color]
                own_king = kings[color]
                enemy_distance = max(
                    abs(chess.square_file(enemy_king) - file_index),
                    abs(chess.square_rank(enemy_king) - promotion_rank),
                ) if enemy_king is not None else 7
                own_distance = max(
                    abs(chess.square_file(own_king) - file_index),
                    abs(chess.square_rank(own_king) - rank_index),
                ) if own_king is not None else 7
                race_margin = max(-4, min(4, enemy_distance - promotion_steps))
                support = max(0, 4 - own_distance) * 0.025
                score += sign * (
                    0.12
                    + 0.035 * progress * progress
                    + 0.055 * race_margin
                    + support
                )

    white_material = sum(
        piece_values[piece.piece_type]
        for piece in board.piece_map().values()
        if piece.color == chess.WHITE and piece.piece_type in piece_values
    )
    black_material = sum(
        piece_values[piece.piece_type]
        for piece in board.piece_map().values()
        if piece.color == chess.BLACK and piece.piece_type in piece_values
    )
    material_advantage = white_material - black_material
    white_king = board.king(chess.WHITE)
    black_king = board.king(chess.BLACK)
    if white_king is not None and black_king is not None and abs(material_advantage) >= 1.0:
        king_distance = max(
            abs(chess.square_file(white_king) - chess.square_file(black_king)),
            abs(chess.square_rank(white_king) - chess.square_rank(black_king)),
        )
        approach_bonus = (7 - king_distance) * (0.04 if phase <= 8 else 0.025)
        score += approach_bonus if material_advantage > 0 else -approach_bonus

        if phase <= 8:
            advantaged_color = chess.WHITE if material_advantage > 0 else chess.BLACK
            disadvantaged_king = kings[not advantaged_color]
            if disadvantaged_king is not None:
                edge_distance = min(
                    chess.square_file(disadvantaged_king),
                    7 - chess.square_file(disadvantaged_king),
                    chess.square_rank(disadvantaged_king),
                    7 - chess.square_rank(disadvantaged_king),
                )
                edge_bonus = (3.5 - edge_distance) * 0.025
                score += edge_bonus if advantaged_color == chess.WHITE else -edge_bonus

    return score, min(24.0, float(phase))


class _NeuralSearch:
    """Policy-guided alpha-beta search with iterative-deepening support."""

    def __init__(
        self,
        model: Whisker,
        device: torch.device,
        deadline: float | None,
        transposition_table: OrderedDict[TTKey, TTEntry] | None = None,
        max_tt_entries: int = DEFAULT_TT_ENTRIES,
        stop_event: threading.Event | None = None,
    ) -> None:
        self.model = model
        self.device = device
        self.deadline = deadline
        self.tt = transposition_table if transposition_table is not None else OrderedDict()
        self.max_tt_entries = max_tt_entries
        self.history: dict[tuple[chess.Color, int, int], int] = {}
        self.killers: dict[int, list[chess.Move]] = {}
        self.stop_event = stop_event
        self.prediction_cache: OrderedDict[tuple[int, int], tuple[np.ndarray, float]] = OrderedDict()
        self.max_prediction_cache_entries = 4096
        self.nodes = 0

    def _check_time(self) -> None:
        if self.stop_event is not None and self.stop_event.is_set():
            raise _SearchTimeout
        if self.deadline is not None and time.perf_counter() >= self.deadline:
            raise _SearchTimeout

    def _predict(self, board: chess.Board) -> tuple[np.ndarray, float]:
        self._check_time()
        # The network sees the en-passant plane even when the target cannot be
        # captured, while Polyglot hashes may omit that target. Include it here.
        key = (chess.polyglot.zobrist_hash(board), board.ep_square or -1)
        cached = self.prediction_cache.get(key)
        if cached is not None:
            self.prediction_cache.move_to_end(key)
            return cached
        board_array = np.asarray(encode_board(board), dtype=np.float32)
        board_tensor = torch.from_numpy(board_array).unsqueeze(0).to(self.device)
        policy_logits, value = self.model(board_tensor)
        prediction = (
            policy_logits[0].float().cpu().numpy().copy(),
            float(value[0, 0].item()),
        )
        self.prediction_cache[key] = prediction
        self.prediction_cache.move_to_end(key)
        while len(self.prediction_cache) > self.max_prediction_cache_entries:
            self.prediction_cache.popitem(last=False)
        return prediction

    @staticmethod
    def _terminal_score(board: chess.Board, ply: int) -> float | None:
        outcome = board.outcome(claim_draw=True)
        if outcome is None:
            return None
        if outcome.winner is None:
            return 0.0
        return (1.0 - 0.001 * ply) if outcome.winner == board.turn else (-1.0 + 0.001 * ply)

    def _find_mate_in_one(
        self,
        board: chess.Board,
        moves: list[chess.Move] | None = None,
    ) -> chess.Move | None:
        """Return a legal move that checkmates immediately, if one exists."""
        for move in moves if moves is not None else board.legal_moves:
            self._check_time()
            if not board.gives_check(move):
                continue
            board.push(move)
            try:
                if board.is_checkmate():
                    return move
            finally:
                board.pop()
        return None

    def _allows_mate_in_one(self, board: chess.Board, move: chess.Move) -> bool:
        board.push(move)
        try:
            return self._find_mate_in_one(board) is not None
        finally:
            board.pop()

    def _evaluate(self, board: chess.Board, network_value: float) -> float:
        heuristic, phase = _material_and_endgame_score(board)
        conventional = math.tanh(heuristic / 4.0)
        endgame_fraction = max(0.0, (12.0 - phase) / 12.0)
        heuristic_weight = 0.10 + 0.25 * endgame_fraction
        side_sign = 1.0 if board.turn == chess.WHITE else -1.0
        return (1.0 - heuristic_weight) * network_value + heuristic_weight * conventional * side_sign

    @staticmethod
    def _move_index(move: chess.Move) -> int:
        return move.from_square * 64 + move.to_square

    @staticmethod
    def _tt_key(board: chess.Board) -> TTKey:
        # Rule-50 and en-passant state affect draw and neural-evaluation results.
        return chess.polyglot.zobrist_hash(board), board.halfmove_clock, board.ep_square or -1

    @staticmethod
    def _score_to_tt(score: float, ply: int) -> float:
        if score >= MATE_SCORE_THRESHOLD:
            return score + ply * 0.001
        if score <= -MATE_SCORE_THRESHOLD:
            return score - ply * 0.001
        return score

    @staticmethod
    def _score_from_tt(score: float, ply: int) -> float:
        if score >= MATE_SCORE_THRESHOLD:
            return score - ply * 0.001
        if score <= -MATE_SCORE_THRESHOLD:
            return score + ply * 0.001
        return score

    def _store_tt(
        self,
        key: TTKey,
        depth: int,
        score: float,
        bound: int,
        best_move: chess.Move | None,
        ply: int,
    ) -> None:
        old = self.tt.get(key)
        if old is not None and old.depth > depth and bound != TT_EXACT:
            self.tt.move_to_end(key)
            return
        self.tt[key] = TTEntry(depth, self._score_to_tt(score, ply), bound, best_move)
        self.tt.move_to_end(key)
        while len(self.tt) > self.max_tt_entries:
            self.tt.popitem(last=False)

    def _move_order_score(
        self,
        board: chess.Board,
        move: chess.Move,
        logits: np.ndarray,
        tt_move: chess.Move | None,
        ply: int = 0,
    ) -> float:
        if move == tt_move:
            return 1_000_000_000.0
        capture = board.is_capture(move)
        victim = board.piece_at(move.to_square)
        if board.is_en_passant(move):
            victim_value = 1
        else:
            victim_value = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
                            chess.ROOK: 5, chess.QUEEN: 9}.get(
                                victim.piece_type, 0
                            ) if victim else 0
        mover = board.piece_at(move.from_square)
        mover_value = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
                       chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 20}.get(
                           mover.piece_type, 0
                       ) if mover else 0
        capture_score = 50_000 + 100 * victim_value - mover_value if capture else 0
        promotion_score = (40_000 + {chess.QUEEN: 900, chess.ROOK: 500,
                                     chess.BISHOP: 330, chess.KNIGHT: 315}.get(
                                         move.promotion, 0
                                     )) if move.promotion else 0
        gives_check = int(board.gives_check(move))
        history_score = self.history.get((board.turn, move.from_square, move.to_square), 0)
        killer_moves = self.killers.get(ply, ())
        killer_score = 30_000 - 1000 * killer_moves.index(move) if move in killer_moves else 0
        policy_score = logits[self._move_index(move)]
        return float(
            capture_score + promotion_score + killer_score + gives_check * 20_000
            + min(10_000, history_score) + float(policy_score)
        )

    def _ordered_moves(
        self,
        board: chess.Board,
        moves: list[chess.Move],
        logits: np.ndarray,
        *,
        tt_move: chess.Move | None = None,
        pv_move: chess.Move | None = None,
        root: bool = False,
        ply: int = 0,
    ) -> list[chess.Move]:
        if not moves:
            return []
        ranked = sorted(
            moves,
            key=lambda move: (
                int(move == tt_move),
                int(move == pv_move),
                self._move_order_score(board, move, logits, tt_move, ply),
            ),
            reverse=True,
        )
        return ranked

    def _quiescence(
        self,
        board: chess.Board,
        alpha: float,
        beta: float,
        ply: int,
        remaining: int,
        logits: np.ndarray,
        network_value: float,
    ) -> float:
        self._check_time()
        self.nodes += 1
        terminal = self._terminal_score(board, ply)
        if terminal is not None:
            return terminal
        if self._find_mate_in_one(board) is not None:
            return 1.0 - 0.001 * (ply + 1)
        stand_pat = self._evaluate(board, network_value)
        in_check = board.is_check()
        if not in_check:
            if stand_pat >= beta:
                return stand_pat
            alpha = max(alpha, stand_pat)
            if remaining <= 0:
                return stand_pat
            moves = [move for move in board.legal_moves
                     if board.is_capture(move) or move.promotion is not None or board.gives_check(move)]
        else:
            moves = list(board.legal_moves)
        moves = self._ordered_moves(board, moves, logits, ply=ply)
        best = -math.inf if in_check else stand_pat
        for move in moves:
            self._check_time()
            board.push(move)
            try:
                if in_check and remaining <= 0:
                    terminal_child = self._terminal_score(board, ply + 1)
                    if terminal_child is not None:
                        score = -terminal_child
                    else:
                        _, child_value = self._predict(board)
                        score = -self._evaluate(board, child_value)
                else:
                    child_logits, child_value = self._predict(board)
                    score = -self._quiescence(
                        board, -beta, -alpha, ply + 1, remaining - 1, child_logits, child_value
                    )
            finally:
                board.pop()
            best = max(best, score)
            alpha = max(alpha, score)
            if alpha >= beta:
                break
        return best

    def _negamax(
        self,
        board: chess.Board,
        depth: int,
        alpha: float,
        beta: float,
        ply: int,
    ) -> float:
        self._check_time()
        self.nodes += 1
        terminal = self._terminal_score(board, ply)
        if terminal is not None:
            return terminal
        if self._find_mate_in_one(board) is not None:
            return 1.0 - 0.001 * (ply + 1)

        key = self._tt_key(board)
        repeated = board.is_repetition(2) if board.halfmove_clock else False
        entry = self.tt.get(key) if not repeated else None
        tt_move = entry.best_move if entry is not None else None
        alpha_original = alpha
        if entry is not None and entry.depth >= depth:
            cached = self._score_from_tt(entry.score, ply)
            if entry.bound == TT_EXACT:
                self.tt.move_to_end(key)
                return cached
            if entry.bound == TT_LOWER and cached >= beta:
                self.tt.move_to_end(key)
                return cached
            if entry.bound == TT_UPPER and cached <= alpha:
                self.tt.move_to_end(key)
                return cached

        logits, network_value = self._predict(board)
        if depth <= 0:
            return self._quiescence(
                board, alpha, beta, ply, MAX_QUIESCENCE_DEPTH, logits, network_value
            )

        in_check = board.is_check()
        moves = self._ordered_moves(
            board, list(board.legal_moves), logits, tt_move=tt_move, ply=ply
        )
        if not moves:
            return -1.0 if board.is_check() else 0.0
        best = -math.inf
        best_move = None
        for index, move in enumerate(moves):
            self._check_time()
            quiet = not board.is_capture(move) and move.promotion is None and not board.gives_check(move)
            board.push(move)
            try:
                if index == 0:
                    score = -self._negamax(board, depth - 1, -beta, -alpha, ply + 1)
                elif depth >= 3 and index >= 3 and quiet and not in_check:
                    # Search late quiet moves one ply shallower first. Re-search
                    # at full depth whenever the reduced line improves alpha.
                    score = -self._negamax(
                        board, depth - 2, -alpha - SEARCH_EPSILON, -alpha, ply + 1
                    )
                    if score > alpha:
                        score = -self._negamax(
                            board, depth - 1, -beta, -alpha, ply + 1
                        )
                else:
                    score = -self._negamax(
                        board, depth - 1, -alpha - SEARCH_EPSILON, -alpha, ply + 1
                    )
                    if alpha < score < beta:
                        score = -self._negamax(board, depth - 1, -beta, -alpha, ply + 1)
            finally:
                board.pop()
            if score > best:
                best, best_move = score, move
            alpha = max(alpha, score)
            if alpha >= beta:
                if quiet:
                    hkey = (board.turn, move.from_square, move.to_square)
                    self.history[hkey] = min(32_000, self.history.get(hkey, 0) + depth * depth * 32)
                    killers = self.killers.setdefault(ply, [])
                    if move not in killers:
                        killers.insert(0, move)
                        del killers[2:]
                break

        if not repeated:
            bound = TT_UPPER if best <= alpha_original else TT_LOWER if best >= beta else TT_EXACT
            self._store_tt(key, depth, best, bound, best_move, ply)
        return best

    def _extract_pv(
        self,
        board: chess.Board,
        first_move: chess.Move,
        depth: int,
    ) -> tuple[chess.Move, ...]:
        pv = [first_move]
        pushed = 0
        seen = {self._tt_key(board)}
        try:
            board.push(first_move)
            pushed += 1
            for _ in range(max(0, depth - 1)):
                key = self._tt_key(board)
                if key in seen:
                    break
                seen.add(key)
                entry = self.tt.get(key)
                move = entry.best_move if entry is not None else None
                if move is None or move not in board.legal_moves:
                    break
                pv.append(move)
                board.push(move)
                pushed += 1
        finally:
            for _ in range(pushed):
                board.pop()
        return tuple(pv)

    def _root_search(
        self,
        board: chess.Board,
        root_moves: list[chess.Move],
        depth: int,
        alpha: float,
        beta: float,
        multipv: int,
        pv_hint: chess.Move | None,
    ) -> list[SearchLine]:
        logits, _ = self._predict(board)
        alpha_original = alpha
        root_key = self._tt_key(board)
        root_entry = self.tt.get(root_key)
        tt_move = root_entry.best_move if root_entry is not None else None
        moves = self._ordered_moves(
            board, root_moves, logits, tt_move=tt_move, pv_move=pv_hint, root=True
        )
        lines: list[SearchLine] = []
        best_score = -math.inf
        best_move = None
        for index, move in enumerate(moves):
            self._check_time()
            board.push(move)
            try:
                if multipv > 1 or index == 0:
                    score = -self._negamax(board, depth - 1, -beta, -alpha, 1)
                else:
                    score = -self._negamax(board, depth - 1, -alpha - 1e-6, -alpha, 1)
                    if alpha < score < beta:
                        score = -self._negamax(board, depth - 1, -beta, -alpha, 1)
            finally:
                board.pop()
            pv = self._extract_pv(board, move, depth)
            lines.append(SearchLine(move, score, pv))
            if score > best_score:
                best_score, best_move = score, move
            if multipv == 1:
                alpha = max(alpha, score)
                if alpha >= beta:
                    break
        if best_move is not None:
            bound = TT_UPPER if best_score <= alpha_original else TT_LOWER if best_score >= beta else TT_EXACT
            self._store_tt(root_key, depth, best_score, bound, best_move, 0)
        lines.sort(key=lambda line: line.score, reverse=True)
        return lines[:multipv]


def analyse_position(
    board: chess.Board,
    model: Whisker,
    device: torch.device,
    candidates: list[chess.Move] | None = None,
    time_limit_seconds: float | None = MAX_BROWSER_THINK_TIME_SECONDS,
    max_depth: int | None = None,
    multipv: int = 1,
    transposition_table: OrderedDict[TTKey, TTEntry] | None = None,
    max_tt_entries: int = DEFAULT_TT_ENTRIES,
    info_callback: Any = None,
    stop_event: threading.Event | None = None,
) -> SearchResult:
    """Search a position and retain principal variations for UCI analysis."""
    legal_moves = candidates if candidates is not None else list(board.legal_moves)
    if not legal_moves:
        return SearchResult((), 0, 0, 0.0)

    multipv = max(1, min(int(multipv), len(legal_moves)))
    if time_limit_seconds is not None:
        time_limit_seconds = max(MIN_THINK_TIME_SECONDS, time_limit_seconds)
    started = time.perf_counter()
    search = _NeuralSearch(
        model,
        device,
        started + time_limit_seconds if time_limit_seconds is not None else None,
        transposition_table=transposition_table,
        max_tt_entries=max_tt_entries,
        stop_event=stop_event,
    )
    fallback = max(legal_moves, key=lambda move: int(move.promotion == chess.QUEEN))
    best_lines = [SearchLine(fallback, 0.0, (fallback,))]
    completed_depth = 0
    try:
        mate_move = search._find_mate_in_one(board, legal_moves)
        if mate_move is not None:
            return SearchResult((SearchLine(mate_move, 1.0, (mate_move,)),), 1, search.nodes,
                                time.perf_counter() - started)

        with torch.inference_mode():
            logits, value = search._predict(board)
            fallback = max(
                legal_moves,
                key=lambda move: (logits[search._move_index(move)],
                                  int(move.promotion == chess.QUEEN)),
            )
            best_lines = [SearchLine(fallback, search._evaluate(board, value), (fallback,))]

            safe_moves: list[chess.Move] = []
            try:
                for move in legal_moves:
                    search._check_time()
                    if not search._allows_mate_in_one(board, move):
                        safe_moves.append(move)
            except _SearchTimeout:
                safe_moves = []
            if safe_moves:
                legal_moves = safe_moves
                fallback = max(
                    legal_moves,
                    key=lambda move: (logits[search._move_index(move)],
                                      int(move.promotion == chess.QUEEN)),
                )
                best_lines = [SearchLine(fallback, search._evaluate(board, value), (fallback,))]

            previous_score = best_lines[0].score
            previous_move = fallback
            depth_limit = max_depth
            depth = 1
            while depth_limit is None or depth <= depth_limit:
                try:
                    if multipv > 1:
                        lines = search._root_search(
                            board, legal_moves, depth, -math.inf, math.inf, multipv, previous_move
                        )
                    else:
                        delta = 0.15
                        alpha = max(-1.1, previous_score - delta)
                        beta = min(1.1, previous_score + delta)
                        while True:
                            lines = search._root_search(
                                board, legal_moves, depth, alpha, beta, 1, previous_move
                            )
                            score = lines[0].score
                            if score <= alpha and alpha > -1.1:
                                alpha = max(-1.1, alpha - delta)
                                delta *= 2
                            elif score >= beta and beta < 1.1:
                                beta = min(1.1, beta + delta)
                                delta *= 2
                            else:
                                break
                except _SearchTimeout:
                    break

                if lines:
                    best_lines = lines
                    previous_score = lines[0].score
                    previous_move = lines[0].move
                    completed_depth = depth
                    if info_callback is not None:
                        info_callback(SearchResult(
                            tuple(lines), depth, search.nodes, time.perf_counter() - started
                        ))
                if search.deadline is not None and time.perf_counter() >= search.deadline:
                    break
                depth += 1
    except _SearchTimeout:
        pass

    return SearchResult(
        tuple(best_lines), completed_depth, search.nodes, time.perf_counter() - started
    )


def select_move(
    board: chess.Board,
    model: Whisker,
    device: torch.device,
    candidates: list[chess.Move] | None = None,
    time_limit_seconds: float = MAX_BROWSER_THINK_TIME_SECONDS,
    max_depth: int | None = None,
    transposition_table: OrderedDict[TTKey, TTEntry] | None = None,
    max_tt_entries: int = DEFAULT_TT_ENTRIES,
) -> chess.Move | None:
    """Use the network policy and value heads in a bounded, shallow search."""
    result = analyse_position(
        board,
        model,
        device,
        candidates=candidates,
        time_limit_seconds=time_limit_seconds,
        max_depth=max_depth,
        transposition_table=transposition_table,
        max_tt_entries=max_tt_entries,
    )
    return result.lines[0].move if result.lines else None


def load_model(checkpoint_path: Path, device: torch.device) -> Whisker:
    """Load either this project's training checkpoint or a plain state dict."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")

    # These checkpoints are local files created by train.py. Its checkpoint
    # includes optimizer/scaler metadata in addition to the model weights.
    payload: Any = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    if not isinstance(payload, dict):
        raise ValueError("checkpoint must contain a state dict or a checkpoint dictionary")

    state = payload
    for key in ("model", "model_state_dict", "state_dict"):
        if key in payload and isinstance(payload[key], dict):
            state = payload[key]
            break

    # Also accept DataParallel and torch.compile state dicts.
    normalized_state = {}
    for key, value in state.items():
        while key.startswith("module.") or key.startswith("_orig_mod."):
            key = key.split(".", 1)[1]
        normalized_state[key] = value

    try:
        channels = int(normalized_state["stem_conv.weight"].shape[0])
        policy_size = int(normalized_state["policy_fc.weight"].shape[0])
        policy_channels = int(normalized_state["policy_conv.weight"].shape[0])
        value_channels = int(normalized_state["value_conv.weight"].shape[0])
        block_ids = {
            int(key.split(".")[1])
            for key in normalized_state
            if key.startswith("tower.") and key.endswith(".conv1.weight")
        }
    except (KeyError, IndexError, ValueError) as exc:
        raise ValueError("checkpoint does not match the Whisker architecture") from exc

    if not block_ids:
        raise ValueError("checkpoint has no Whisker residual blocks")

    model = Whisker(
        channels=channels,
        num_blocks=max(block_ids) + 1,
        policy_size=policy_size,
        policy_channels=policy_channels,
        value_channels=value_channels,
        use_se=any(key.startswith("tower.0.se_fc1.") for key in normalized_state),
    )
    model.load_state_dict(normalized_state)
    model.to(device)
    model.eval()
    return model


def find_checkpoint() -> Path | None:
    """Choose the most recently updated validation-best checkpoint if present."""
    checkpoint_dir = PROJECT_ROOT / "checkpoints"
    if not checkpoint_dir.is_dir():
        return None
    candidates = [
        path
        for pattern in ("*.pt", "*.pth")
        for path in checkpoint_dir.rglob(pattern)
        if not path.stem.endswith("_emergency")
    ]
    if not candidates:
        return None
    best = [path for path in candidates if path.stem == "best_checkpoint"]
    if best:
        return max(best, key=lambda path: (path.stat().st_mtime_ns, str(path)))

    def rank(path: Path) -> tuple[int, int, str]:
        match = re.search(r"(?:step|iter)[_-]?(\d+)", path.stem, re.IGNORECASE)
        return (int(match.group(1)) if match else -1, path.stat().st_mtime_ns, str(path))

    return max(candidates, key=rank)


def parse_position(command: str) -> chess.Board:
    """Parse a UCI position command, including an optional move list."""
    tokens = command.split()
    if len(tokens) < 2 or tokens[0] != "position":
        raise ValueError("expected a UCI position command")

    if tokens[1] == "startpos":
        board = chess.Board()
        moves_at = 2
    elif tokens[1] == "fen":
        try:
            moves_at = tokens.index("moves", 2)
        except ValueError:
            moves_at = len(tokens)
        fen = " ".join(tokens[2:moves_at])
        board = chess.Board(fen)
    else:
        raise ValueError("position must use startpos or fen")

    if moves_at < len(tokens):
        if tokens[moves_at] != "moves":
            raise ValueError("unexpected data after position")
        for uci_move in tokens[moves_at + 1 :]:
            board.push_uci(uci_move)

    return board


def allowed_search_moves(command: str, board: chess.Board) -> set[chess.Move] | None:
    """Read an optional UCI `searchmoves` restriction."""
    tokens = command.split()
    try:
        start = tokens.index("searchmoves") + 1
    except ValueError:
        return None

    legal = set(board.legal_moves)
    selected: set[chess.Move] = set()
    for token in tokens[start:]:
        try:
            move = board.parse_uci(token)
        except ValueError:
            continue
        if move in legal:
            selected.add(move)
    return selected


def emit(line: str) -> None:
    print(line, flush=True)


def _emit_search_info(result: SearchResult) -> None:
    elapsed_ms = max(1, int(result.elapsed * 1000))
    nps = int(result.nodes * 1000 / elapsed_ms)
    for index, line in enumerate(result.lines, start=1):
        if abs(line.score) >= MATE_SCORE_THRESHOLD:
            mate_plies = max(1, round((1.0 - abs(line.score)) / 0.001))
            mate_moves = max(1, (mate_plies + 1) // 2)
            score = f"score mate {mate_moves if line.score > 0 else -mate_moves}"
        else:
            bounded = max(-0.99, min(0.99, line.score))
            centipawns = int(400.0 * math.atanh(bounded))
            score = f"score cp {centipawns}"
        pv = " ".join(move.uci() for move in line.pv)
        emit(
            f"info depth {result.depth} seldepth {result.depth} multipv {index} "
            f"{score} nodes {result.nodes} nps {nps} time {elapsed_ms} pv {pv}"
        )


def run_uci(
    model: Whisker,
    device: torch.device,
    maximum_think_time_seconds: float | None = None,
) -> None:
    board = chess.Board()
    multipv = 1
    hash_mb = 32
    transposition_table: OrderedDict[TTKey, TTEntry] = OrderedDict()
    max_tt_entries = DEFAULT_TT_ENTRIES
    active: dict[str, Any] = {}

    def finish_search() -> None:
        thread = active.get("thread")
        stop_event = active.get("stop_event")
        if thread is None:
            return
        if stop_event is not None:
            stop_event.set()
        thread.join()
        active.clear()

    def launch_search(
        search_board: chess.Board,
        moves: list[chess.Move],
        time_budget: float | None,
        depth_limit: int | None,
    ) -> None:
        stop_event = threading.Event()

        def search() -> None:
            try:
                result = analyse_position(
                    search_board,
                    model,
                    device,
                    candidates=moves,
                    time_limit_seconds=time_budget,
                    max_depth=depth_limit,
                    multipv=multipv,
                    transposition_table=transposition_table,
                    max_tt_entries=max_tt_entries,
                    info_callback=_emit_search_info,
                    stop_event=stop_event,
                )
                move = result.lines[0].move if result.lines else None
            except Exception as exc:
                emit(f"info string search failed: {exc}")
                move = moves[0] if moves else None
            emit(f"bestmove {move.uci() if move is not None else '0000'}")

        thread = threading.Thread(target=search, name="whisker-uci-search", daemon=True)
        active["stop_event"] = stop_event
        active["thread"] = thread
        thread.start()

    for raw_line in sys.stdin:
        command = raw_line.strip()
        if not command:
            continue

        if command == "uci":
            emit("id name Whisker Policy")
            emit("id author local")
            emit("option name MultiPV type spin default 1 min 1 max 8")
            emit("option name Hash type spin default 32 min 1 max 512")
            emit("uciok")
        elif command == "isready":
            emit("readyok")
        elif command.startswith("setoption name "):
            finish_search()
            match = re.fullmatch(r"setoption name (MultiPV|Hash) value (\d+)", command)
            if match is None:
                emit("info string unsupported option; use MultiPV or Hash")
                continue
            name, raw_value = match.groups()
            value = int(raw_value)
            if name == "MultiPV":
                if not 1 <= value <= 8:
                    emit("info string MultiPV must be between 1 and 8")
                else:
                    multipv = value
            else:
                if not 1 <= value <= 512:
                    emit("info string Hash must be between 1 and 512 MB")
                else:
                    hash_mb = value
                    max_tt_entries = hash_mb * 1024
                    while len(transposition_table) > max_tt_entries:
                        transposition_table.popitem(last=False)
        elif command.startswith("position "):
            finish_search()
            try:
                board = parse_position(command)
            except (ValueError, IndexError) as exc:
                emit(f"info string invalid position: {exc}")
        elif command == "go" or command.startswith("go "):
            finish_search()
            moves = list(board.legal_moves)
            restricted = allowed_search_moves(command, board)
            if restricted is not None:
                moves = [move for move in moves if move in restricted]

            if not moves:
                emit("bestmove 0000")
                continue

            time_budget, depth_limit = uci_time_budget(
                command, board, maximum_seconds=maximum_think_time_seconds
            )
            launch_search(board.copy(stack=True), moves, time_budget, depth_limit)
        elif command == "ucinewgame":
            finish_search()
            transposition_table.clear()
        elif command == "stop":
            finish_search()
        elif command == "ponderhit":
            # Whisker does not currently enter ponder mode; keep the active
            # search running until its clock budget expires or UCI sends stop.
            continue
        elif command == "quit":
            finish_search()
            break
        # UCI option commands are ignored because this model has no runtime
        # search or evaluation options.

    finish_search()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Whisker as a UCI chess engine.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "checkpoints" / "best_checkpoint.pt",
        help="training checkpoint (.pt) or model state dict (.pth); defaults to the latest best checkpoint",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="inference device (default: CUDA when available, otherwise CPU)",
    )
    parser.add_argument("--threads", type=int, default=1, help="PyTorch CPU threads")
    parser.add_argument(
        "--max-think-time",
        type=float,
        default=None,
        help="optional UCI per-move time cap in seconds; default follows the UCI clock",
    )
    args = parser.parse_args()

    if args.threads < 1:
        parser.error("--threads must be at least 1")
    if args.max_think_time is not None and (
        not math.isfinite(args.max_think_time)
        or args.max_think_time < MIN_THINK_TIME_SECONDS
    ):
        parser.error(f"--max-think-time must be at least {MIN_THINK_TIME_SECONDS:g} seconds")

    checkpoint_path = args.checkpoint.expanduser() if args.checkpoint is not None else find_checkpoint()
    if checkpoint_path is None:
        parser.error("no checkpoint found under checkpoints/; pass --checkpoint explicitly")
    if not checkpoint_path.is_absolute():
        checkpoint_path = PROJECT_ROOT / checkpoint_path
    checkpoint_path = checkpoint_path.resolve()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda was requested, but CUDA is unavailable")

    torch.set_num_threads(args.threads)
    try:
        model = load_model(checkpoint_path, device)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Whisker: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1) from exc

    run_uci(model, device, maximum_think_time_seconds=args.max_think_time)


if __name__ == "__main__":
    main()
