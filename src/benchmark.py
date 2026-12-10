"""Run paired local gauntlets against Stockfish's UCI_Elo strength limits."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import chess
import chess.pgn
import h5py
import numpy as np

from .paths import PROJECT_ROOT

def find_executable(command: str, label: str) -> str:
    """Resolve a command name or executable path, with a useful error."""
    resolved = shutil.which(command)
    if resolved is None:
        raise SystemExit(
            f"{label} executable {command!r} was not found. "
            f"Install it or pass its full path with the matching option."
        )
    return resolved


def get_uci_elo_range(stockfish: str) -> tuple[int, int]:
    """Read this Stockfish binary's advertised UCI_Elo bounds."""
    try:
        result = subprocess.run(
            [stockfish],
            input="uci\nquit\n",
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise SystemExit(f"Could not query Stockfish UCI options: {exc}") from exc

    output = result.stdout + "\n" + result.stderr
    match = re.search(
        r"(?im)^option name UCI_Elo type spin .*?\bmin\s+(\d+)\s+max\s+(\d+)\s*$",
        output,
    )
    if match is None:
        raise SystemExit(
            "This Stockfish binary did not advertise a UCI_Elo spin option. "
            "Use a Stockfish build that supports UCI_LimitStrength/UCI_Elo."
        )
    return int(match.group(1)), int(match.group(2))


def get_uci_identity(stockfish: str) -> dict[str, str]:
    """Read Stockfish's advertised UCI engine identity for the run manifest."""
    try:
        result = subprocess.run(
            [stockfish],
            input="uci\nquit\n",
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise SystemExit(f"Could not query Stockfish identity: {exc}") from exc
    identity: dict[str, str] = {}
    for line in (result.stdout + "\n" + result.stderr).splitlines():
        match = re.match(r"^id (name|author)\s+(.+)$", line.strip(), re.IGNORECASE)
        if match:
            identity[match.group(1).lower()] = match.group(2).strip()
    return identity


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(path: Path, manifest: dict[str, object]) -> None:
    """Atomically persist benchmark inputs and results for reproducibility."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _decode_board(
    encoded: np.ndarray,
    *,
    minimum_pieces: int = 2,
    allow_check: bool = True,
) -> chess.Board | None:
    """Rebuild a legal position from Whisker's 18-plane board representation."""
    board = chess.Board(None)
    planes = (
        (chess.WHITE, chess.PAWN), (chess.WHITE, chess.KNIGHT),
        (chess.WHITE, chess.BISHOP), (chess.WHITE, chess.ROOK),
        (chess.WHITE, chess.QUEEN), (chess.WHITE, chess.KING),
        (chess.BLACK, chess.PAWN), (chess.BLACK, chess.KNIGHT),
        (chess.BLACK, chess.BISHOP), (chess.BLACK, chess.ROOK),
        (chess.BLACK, chess.QUEEN), (chess.BLACK, chess.KING),
    )
    for plane, (color, piece_type) in enumerate(planes):
        for row, col in zip(*np.nonzero(encoded[plane])):
            board.set_piece_at(chess.square(int(col), int(row)), chess.Piece(piece_type, color))
    board.turn = bool(np.any(encoded[17]))
    rights = 0
    for plane, rook_square in ((12, chess.H1), (13, chess.A1), (14, chess.H8), (15, chess.A8)):
        if np.any(encoded[plane]):
            rights |= chess.BB_SQUARES[rook_square]
    board.castling_rights = rights
    ep_squares = np.argwhere(encoded[16])
    board.ep_square = chess.square(int(ep_squares[0][1]), int(ep_squares[0][0])) if len(ep_squares) else None
    board.halfmove_clock = 0
    board.fullmove_number = 1
    board.castling_rights = board.clean_castling_rights()
    if not board.is_valid() or len(board.piece_map()) < minimum_pieces or (board.is_check() and not allow_check):
        return None
    return board


def _local_game_positions(data_dir: Path, count: int, rng: random.Random) -> list[chess.Board]:
    buckets: dict[str, dict[str, chess.Board]] = {
        "opening": {},
        "middlegame": {},
        "endgame": {},
    }
    bucket_seen = {name: 0 for name in buckets}
    files = sorted(data_dir.rglob("*.h5")) if data_dir.is_dir() else []
    if not files:
        return []
    per_file_sample = max(64, math.ceil(count * 8 / len(files)))
    pool_limit = max(count * 2, 32)
    for path in files:
        try:
            with h5py.File(path, "r") as dataset:
                if "boards" not in dataset or dataset["boards"].ndim != 4:
                    continue
                rows = int(dataset["boards"].shape[0])
                sample_count = min(rows, per_file_sample)
                indices = sorted(rng.sample(range(rows), sample_count))
                for index in indices:
                    board = _decode_board(dataset["boards"][index])
                    if board is None or board.is_game_over(claim_draw=True):
                        continue
                    piece_count = len(board.piece_map())
                    bucket = (
                        "opening" if piece_count >= 24
                        else "middlegame" if piece_count >= 16
                        else "endgame"
                    )
                    candidates = buckets[bucket]
                    fen = board.fen()
                    if fen in candidates:
                        continue
                    bucket_seen[bucket] += 1
                    if len(candidates) < pool_limit:
                        candidates[fen] = board
                    else:
                        replacement = rng.randrange(bucket_seen[bucket])
                        if replacement < pool_limit:
                            old_fen = rng.choice(tuple(candidates))
                            del candidates[old_fen]
                            candidates[fen] = board
        except (OSError, KeyError, ValueError):
            continue

    # Balance material phases so the gauntlet doesn't silently become an
    # opening-only test when the source games contain many early positions.
    target_per_bucket = max(1, math.ceil(count * 2 / 3))
    selected: list[chess.Board] = []
    for bucket in buckets.values():
        values = list(bucket.values())
        rng.shuffle(values)
        selected.extend(values[:target_per_bucket])
    rng.shuffle(selected)
    return selected


def _fallback_openings(plies: int) -> list[chess.Board]:
    """Conventional start-position lines used when no local HDF5 data exists."""
    lines = (
        "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6",
        "d2d4 d7d5 c2c4 e7e6 b1c3 g8f6",
        "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4",
        "c2c4 e7e5 b1c3 g8f6 g2g3 d7d5",
        "g1f3 d7d5 d2d4 g8f6 c2c4 e7e6",
        "e2e4 e7e6 d2d4 d7d5 b1c3 g8f6",
        "d2d4 g8f6 c2c4 g7g6 b1c3 f8g7",
        "e2e4 c7c6 d2d4 d7d5 b1c3 d5e4",
    )
    result = []
    for line in lines:
        board = chess.Board()
        for uci in line.split()[:plies]:
            board.push_uci(uci)
        result.append(board)
    for fen in (
        "8/8/8/8/8/2k5/8/4K2R w - - 0 1",
        "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1",
        "6k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1",
        "8/8/8/8/2k5/8/3P4/4K3 w - - 0 1",
    ):
        board = chess.Board(fen)
        if board.is_valid() and not board.is_game_over(claim_draw=True):
            result.append(board)
    return result


def write_openings(
    path: Path,
    count: int,
    plies: int,
    seed: int,
    data_dir: Path | None = None,
) -> None:
    """Write reproducible openings from local game positions or normal lines."""
    rng = random.Random(seed)
    boards = _local_game_positions(data_dir, count, rng) if data_dir is not None else []
    if len(boards) < count:
        boards.extend(_fallback_openings(plies))
    if len(boards) < count:
        boards = (boards * (count // len(boards) + 1))[:count]
    else:
        boards = rng.sample(boards, count)
    with path.open("w", encoding="utf-8") as out:
        for number, board in enumerate(boards):
            game = chess.pgn.Game()
            game.headers["Event"] = "Whisker local benchmark openings"
            game.headers["Site"] = "Local"
            game.headers["Round"] = str(number + 1)
            game.setup(board)
            # Preserve the exact en-passant plane from the model input. The
            # default legal-only FEN can omit a target after a double push.
            game.headers["FEN"] = board.fen(en_passant="fen")
            out.write(str(game))
            out.write("\n\n")


def create_run_directory(root: Path, checkpoint_hash: str) -> Path:
    """Create a unique directory so a new gauntlet preserves earlier results."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = f"run-{stamp}-{checkpoint_hash[:12]}"
    for suffix in range(10_000):
        name = base if suffix == 0 else f"{base}-{suffix}"
        run_dir = root / name
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            continue
        return run_dir
    raise FileExistsError(f"could not create a unique benchmark directory under {root}")


def score_pgn(path: Path, engine_name: str) -> tuple[int, float, float, float]:
    """Return completed games, points, raw score, and smoothed score."""
    points: list[float] = []
    with path.open("r", encoding="utf-8", errors="replace") as pgn:
        while game := chess.pgn.read_game(pgn):
            result = game.headers.get("Result", "*")
            if result not in {"1-0", "0-1", "1/2-1/2"}:
                continue

            white = game.headers.get("White", "")
            black = game.headers.get("Black", "")
            if engine_name == white:
                points.append({"1-0": 1.0, "1/2-1/2": 0.5, "0-1": 0.0}[result])
            elif engine_name == black:
                points.append({"0-1": 1.0, "1/2-1/2": 0.5, "1-0": 0.0}[result])

    count = len(points)
    if count == 0:
        raise RuntimeError(f"no completed {engine_name} games found in {path}")

    raw_score = sum(points) / count
    # Half-point smoothing avoids infinite ratings after a clean sweep.
    adjusted_score = (sum(points) + 0.5) / (count + 1)
    return count, sum(points), raw_score, adjusted_score


def score_pgn_with_interval(
    path: Path,
    engine_name: str,
) -> tuple[int, float, float, float, float, float]:
    """Score paired games and calculate a 95% interval over opening pairs."""
    points: list[float] = []
    pairs: dict[str, list[float]] = defaultdict(list)
    with path.open("r", encoding="utf-8", errors="replace") as pgn:
        while game := chess.pgn.read_game(pgn):
            result = game.headers.get("Result", "*")
            white, black = game.headers.get("White", ""), game.headers.get("Black", "")
            if result not in {"1-0", "0-1", "1/2-1/2"}:
                continue
            if engine_name == white:
                point = {"1-0": 1.0, "1/2-1/2": 0.5, "0-1": 0.0}[result]
            elif engine_name == black:
                point = {"0-1": 1.0, "1/2-1/2": 0.5, "1-0": 0.0}[result]
            else:
                continue
            points.append(point)
            pairs[game.headers.get("Round", str(len(points)))].append(point)
    if not points:
        raise RuntimeError(f"no completed {engine_name} games found in {path}")
    raw_score = sum(points) / len(points)
    adjusted_score = (sum(points) + 0.5) / (len(points) + 1)
    pair_scores = np.asarray([sum(values) / len(values) for values in pairs.values()], dtype=np.float64)
    mean = float(pair_scores.mean())
    if len(pair_scores) > 1:
        margin = 1.96 * float(pair_scores.std(ddof=1)) / math.sqrt(len(pair_scores))
    else:
        margin = 0.0
    return len(points), sum(points), raw_score, adjusted_score, max(0.0, mean - margin), min(1.0, mean + margin)


def performance_rating(opponent_elo: int, score: float) -> float:
    return opponent_elo + 400.0 * math.log10(score / (1.0 - score))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Play Whisker against Stockfish at several calibrated UCI_Elo settings."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "checkpoints" / "best_checkpoint.pt",
        help="checkpoint to benchmark; explicit selection is recorded in the manifest",
    )
    parser.add_argument("--stockfish", default="stockfish", help="Stockfish executable")
    parser.add_argument("--cutechess", default="cutechess-cli", help="Cute Chess CLI executable")
    parser.add_argument("--python", default=sys.executable, help="Python executable used for the engine")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=1, help="PyTorch CPU threads")
    parser.add_argument(
        "--max-think-time",
        type=float,
        default=None,
        help="optional per-move cap in seconds; default uses the full UCI clock allocation",
    )
    parser.add_argument("--elos", type=int, nargs="+", default=[1500, 1800, 2100, 2400])
    parser.add_argument("--games", type=int, default=400, help="games per Stockfish target; use an even number")
    parser.add_argument("--tc", default="60+0.6", help="Cute Chess time control, e.g. 60+0.6")
    parser.add_argument("--plies", type=int, default=8,
                        help="fallback opening-line length when no usable local data is found")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--opening-data",
        type=Path,
        default=PROJECT_ROOT / "data/processed",
        help="local processed HDF5 datasets used to source representative opening positions",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "benchmark-results"
    )
    args = parser.parse_args()
    args.checkpoint = args.checkpoint.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    args.opening_data = args.opening_data.expanduser().resolve()

    if args.games < 2 or args.games % 2:
        parser.error("--games must be an even number of at least 2")
    if not args.elos or any(elo <= 0 for elo in args.elos):
        parser.error("--elos must contain positive ratings")
    if args.threads < 1 or args.plies < 1:
        parser.error("--threads and --plies must be positive")
    if args.max_think_time is not None and (
        not math.isfinite(args.max_think_time) or args.max_think_time < 0.02
    ):
        parser.error("--max-think-time must be at least 0.02 seconds")
    if not args.checkpoint.is_file():
        parser.error(f"checkpoint not found: {args.checkpoint}")

    cutechess = find_executable(args.cutechess, "Cute Chess CLI")
    stockfish = find_executable(args.stockfish, "Stockfish")
    elo_min, elo_max = get_uci_elo_range(stockfish)
    stockfish_identity = get_uci_identity(stockfish)
    out_of_range = [elo for elo in args.elos if not elo_min <= elo <= elo_max]
    if out_of_range:
        invalid = ", ".join(map(str, out_of_range))
        raise SystemExit(
            f"Stockfish accepts UCI_Elo values from {elo_min} to {elo_max}; "
            f"out of range: {invalid}."
        )

    checkpoint_hash = sha256_file(args.checkpoint)
    stockfish_hash = sha256_file(Path(stockfish))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = create_run_directory(args.output_dir, checkpoint_hash)
    opening_file = run_dir / "openings.pgn"
    write_openings(opening_file, args.games // 2, args.plies, args.seed, args.opening_data)

    engine_name = f"Whisker-{checkpoint_hash[:12]}"
    engine_args = [
        f"cmd={args.python}",
        f"dir={PROJECT_ROOT}",
        "arg=-m",
        "arg=src.engine",
        "arg=--checkpoint",
        f"arg={args.checkpoint.resolve()}",
        "arg=--device",
        f"arg={args.device}",
        "arg=--threads",
        f"arg={args.threads}",
        *(
            ["arg=--max-think-time", f"arg={args.max_think_time}"]
            if args.max_think_time is not None
            else []
        ),
        f"name={engine_name}",
        "proto=uci",
    ]

    manifest_path = run_dir / "benchmark-manifest.json"
    manifest: dict[str, object] = {
        "run_directory": str(run_dir),
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": checkpoint_hash,
        "engine_name": engine_name,
        "stockfish_path": stockfish,
        "stockfish_sha256": stockfish_hash,
        "stockfish_identity": stockfish_identity,
        "stockfish_uci_elo_range": [elo_min, elo_max],
        "cutechess_path": cutechess,
        "python_executable": args.python,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "device": args.device,
        "torch_threads": args.threads,
        "max_think_time_seconds": args.max_think_time,
        "elos": args.elos,
        "games_per_elo": args.games,
        "time_control": args.tc,
        "seed": args.seed,
        "opening_data": str(args.opening_data),
        "opening_file": str(opening_file),
        "opening_file_sha256": sha256_file(opening_file),
        "results": {},
    }
    if args.games < 400:
        manifest["sample_warning"] = (
            "Fewer than 400 games were requested; the performance estimate may be noisy."
        )
        print("Warning: fewer than 400 games gives a noisy Elo estimate.", file=sys.stderr)
    manifest["whisker_uci_arguments"] = engine_args
    write_manifest(manifest_path, manifest)

    for elo in args.elos:
        pgn_path = run_dir / f"stockfish-{elo}.pgn"
        engine_log_path = run_dir / f"whisker-{elo}.stderr.log"
        command = [
            cutechess,
            "-engine",
            *engine_args,
            f"stderr={engine_log_path}",
            "-engine",
            f"cmd={stockfish}",
            f"name=Stockfish-{elo}",
            "proto=uci",
            "option.UCI_LimitStrength=true",
            f"option.UCI_Elo={elo}",
            "-each",
            f"tc={args.tc}",
            "-rounds",
            str(args.games // 2),
            "-games",
            "2",
            "-concurrency",
            "1",
            "-openings",
            f"file={opening_file}",
            "format=pgn",
            "order=sequential",
            "-repeat",
            "-pgnout",
            str(pgn_path),
        ]

        print(f"\n[{elo}] Running {args.games} games at tc={args.tc} ...", flush=True)
        try:
            subprocess.run(command, check=True, cwd=PROJECT_ROOT)
        except subprocess.CalledProcessError as exc:
            engine_error = (
                engine_log_path.read_text(encoding="utf-8", errors="replace").strip()
                if engine_log_path.is_file()
                else ""
            )
            raise SystemExit(
                f"Cute Chess exited with status {exc.returncode}; see its output above."
                + (f"\nWhisker stderr ({engine_log_path}):\n{engine_error}" if engine_error else "")
            ) from exc

        if not pgn_path.is_file():
            engine_error = (
                engine_log_path.read_text(encoding="utf-8", errors="replace").strip()
                if engine_log_path.is_file()
                else ""
            )
            raise SystemExit(
                f"Cute Chess did not create {pgn_path}. Check that both engines started "
                "and that the match completed."
                + (f"\nWhisker stderr ({engine_log_path}):\n{engine_error}" if engine_error else "")
            )

        try:
            completed, points, raw_score, adjusted_score, ci_low, ci_high = score_pgn_with_interval(
                pgn_path, engine_name
            )
        except RuntimeError as exc:
            raise SystemExit(f"Could not score the match: {exc}") from exc
        if completed != args.games:
            raise SystemExit(
                f"Expected {args.games} completed games, found {completed} in {pgn_path}. "
                "Check the Cute Chess output before trusting this estimate."
            )
        estimate = performance_rating(elo, adjusted_score)
        print(
            f"[{elo}] {points:g}/{completed} points ({raw_score:.1%}); "
            f"paired 95% CI {ci_low:.1%}–{ci_high:.1%}; "
            f"rough performance estimate {estimate:.0f} Elo; PGN: {pgn_path}",
            flush=True,
        )
        manifest["results"][str(elo)] = {
            "pgn": str(pgn_path),
            "pgn_sha256": sha256_file(pgn_path),
            "games": completed,
            "points": points,
            "score": raw_score,
            "smoothed_score": adjusted_score,
            "paired_95_percent_score_interval": [ci_low, ci_high],
            "performance_estimate": estimate,
        }
        write_manifest(manifest_path, manifest)

    print(
        "\nTreat these as local estimates. Stockfish's UCI_Elo targets are calibrated "
        "to engine rating lists and time controls; they are not Lichess human ratings.",
        flush=True,
    )


if __name__ == "__main__":
    main()
