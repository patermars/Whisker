"""Create a Stockfish-teacher HDF5 dataset from locally prepared positions."""

from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

import chess
import chess.engine
import h5py
import numpy as np

from .benchmark import _decode_board
from .paths import PROJECT_ROOT
from .prepare_data import HDF5Writer, move_to_index


def _source_files(sources: list[Path]) -> list[Path]:
    files: list[Path] = []
    for source in sources:
        if source.is_dir():
            files.extend(sorted(source.rglob("*.h5")))
        elif source.is_file() and source.suffix.lower() in {".h5", ".hdf5"}:
            files.append(source)
        else:
            raise FileNotFoundError(f"input dataset does not exist or is not HDF5: {source}")
    return files


def distill(
    sources: list[Path],
    output: Path,
    stockfish: str,
    depth: int,
    max_positions: int,
    sample_rate: float,
    seed: int,
) -> int:
    """Relabel a uniform sample with a best move and soft expected-WDL value."""
    files = _source_files(sources)
    if not files:
        raise ValueError("no HDF5 source files were found")
    if output.exists():
        raise FileExistsError(f"output already exists; choose a new path: {output}")
    if output in files:
        raise ValueError("output path must be separate from the source datasets")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output.with_name(output.name + ".tmp")
    if temporary_output.exists():
        raise FileExistsError(
            f"temporary output already exists; inspect or remove it before retrying: {temporary_output}"
        )

    # Reservoir sampling keeps the cap representative across every source
    # file; the previous file-by-file cap could label only the first band.
    rng = random.Random(seed)
    sample_rng = np.random.default_rng(seed)
    selected: list[tuple[int, int, int]] = []
    candidate_count = 0
    game_offsets: list[int] = []
    game_offset = 0
    for file_index, path in enumerate(files):
        with h5py.File(path, "r") as dataset:
            if "boards" not in dataset or dataset["boards"].ndim != 4:
                game_offsets.append(game_offset)
                continue
            count = int(dataset["boards"].shape[0])
            has_game_ids = "game_ids" in dataset
            if has_game_ids and dataset["game_ids"].shape[0] != count:
                print(f"[skip] {path}: board/game ID counts differ", file=sys.stderr)
                game_offsets.append(game_offset)
                continue
            ids = dataset["game_ids"] if has_game_ids else None
            game_offsets.append(game_offset)
            file_game_max = int(np.max(ids[:])) if has_game_ids and count else count - 1
            game_offset += max(0, file_game_max + 1)

            for start in range(0, count, 65_536):
                end = min(count, start + 65_536)
                rows = np.arange(start, end, dtype=np.int64)
                sampled = rows[sample_rng.random(len(rows)) < sample_rate]
                if not len(sampled):
                    continue
                game_ids = ids[sampled] if has_game_ids else sampled
                for row_index, source_game_id in zip(sampled.tolist(), game_ids.tolist()):
                    candidate_count += 1
                    item = (file_index, row_index,
                            game_offsets[-1] + int(source_game_id))
                    if len(selected) < max_positions:
                        selected.append(item)
                    else:
                        replacement = rng.randrange(candidate_count)
                        if replacement < max_positions:
                            selected[replacement] = item

    selected.sort(key=lambda item: (item[0], item[1]))
    if not selected:
        raise ValueError("sampling selected no positions; increase --sample-rate")

    engine = None
    writer = None
    processed = 0
    try:
        engine = chess.engine.SimpleEngine.popen_uci(stockfish)
        writer = HDF5Writer(str(temporary_output))
        writer.f.attrs["source"] = "Stockfish teacher distillation"
        writer.f.attrs["teacher_depth"] = depth
        writer.f.attrs["sample_rate"] = sample_rate
        writer.f.attrs["seed"] = seed
        writer.f.attrs["teacher_target"] = "soft_expected_wdl_from_stockfish"
        writer.f.attrs["teacher_engine"] = engine.id.get("name", stockfish)

        selected_by_file: dict[int, list[tuple[int, int]]] = {}
        for file_index, row_index, game_id in selected:
            selected_by_file.setdefault(file_index, []).append((row_index, game_id))

        for file_index, row_game_ids in selected_by_file.items():
            path = files[file_index]
            with h5py.File(path, "r") as dataset:
                for row_index, game_id in row_game_ids:
                    encoded = np.asarray(dataset["boards"][row_index], dtype=np.float16)
                    board = _decode_board(encoded, minimum_pieces=2, allow_check=True)
                    if board is None or board.is_game_over(claim_draw=True):
                        continue
                    try:
                        info = engine.analyse(board, chess.engine.Limit(depth=depth))
                    except (chess.engine.EngineError, chess.engine.EngineTerminatedError) as exc:
                        raise RuntimeError(f"Stockfish analysis failed at {path}:{row_index}: {exc}") from exc
                    pv = info.get("pv") or []
                    if not pv:
                        continue
                    # The stored board planes do not encode the original ply;
                    # use python-chess's documented midgame default instead
                    # of the reconstructed FEN's synthetic ply 0 or 1.
                    wdl = info["score"].pov(board.turn).wdl(model="sf", ply=30)
                    total = max(1, wdl.wins + wdl.draws + wdl.losses)
                    expected = (wdl.wins - wdl.losses) / total
                    writer.add(
                        encoded[np.newaxis, ...],
                        np.asarray([move_to_index(pv[0])], dtype=np.int16),
                        np.asarray([expected], dtype=np.float32),
                        game_id,
                    )
                    processed += 1
                    if processed % 250 == 0:
                        print(f"[teacher] labeled {processed:,} positions", flush=True)
        if processed == 0:
            raise RuntimeError("no usable positions were labeled")
        writer.close(complete=True)
        writer = None
        os.replace(temporary_output, output)
    except BaseException:
        if writer is not None:
            try:
                writer.close(complete=False)
            except Exception:
                pass
        temporary_output.unlink(missing_ok=True)
        raise
    finally:
        if engine is not None:
            engine.quit()
    print(f"[complete] wrote {processed:,} teacher-labeled positions to {output}", flush=True)
    return processed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, nargs="+", default=[PROJECT_ROOT / "data/processed"],
                        help="one or more HDF5 files or folders of existing local datasets")
    parser.add_argument("--output", type=Path, required=True,
                        help="teacher-labeled HDF5 output file")
    parser.add_argument("--stockfish", default="stockfish")
    parser.add_argument("--depth", type=int, default=18)
    parser.add_argument("--max-positions", type=int, default=100_000)
    parser.add_argument("--sample-rate", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.depth < 1 or args.max_positions < 1:
        parser.error("--depth and --max-positions must be positive")
    if not 0 < args.sample_rate <= 1:
        parser.error("--sample-rate must be in (0, 1]")
    try:
        distill(
            [path.expanduser().resolve() for path in args.data],
            args.output.expanduser().resolve(),
            args.stockfish,
            args.depth,
            args.max_positions,
            args.sample_rate,
            args.seed,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
