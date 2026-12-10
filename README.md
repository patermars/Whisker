# Whisker

Whisker trains its chess model from rated PGN games and provides a local web
app and UCI engine. The policy learns recorded moves and the value head learns
game results. During play, Whisker combines both heads with a bounded search.

## Play locally

```bash
python -m pip install -r requirements.txt
python -m src.serve --checkpoint checkpoints/your-checkpoint.pt
```

Open <http://127.0.0.1:8000>. Without a checkpoint, the app opens in preview
mode. It supports bullet, blitz, and rapid controls. A checkpoint in
`checkpoints/` can be selected automatically, or choose one with
`--checkpoint`.

Run the UCI engine with `python -m src.engine`; it selects the most recently
updated `best_checkpoint.pt` under `checkpoints/`, or pass `--checkpoint` to
pin a specific model.

Whisker uses iterative deepening, alpha-beta/PVS, a transposition table,
quiescence search, and late-move reductions. Endgame leaf scores account for
material, king activity, and passed pawns. Browser games retain their
transposition table and use a one-second default cap. UCI play follows the
clock allocation without a cap by default; pass `--max-think-time SECONDS` to
set an optional UCI cap. UCI search responds to `stop` and supports `MultiPV`.

## Train

Download and parse monthly archives into four rating bands through 2200 Elo, then train a base model:

```bash
python -m src.download_months --year 2024
# Limit this run to one month from the selected range:
python -m src.download_months --year 2024 --start-month 1 --end-month 12 --month-count 1
# Collect up to 50,000 complete games in each Elo band:
python -m src.download_months --year 2024 --target-games-per-band 50000
python -m src.train --data data/processed/elo-1000-1200 \
  --output-dir checkpoints/elo1000 --steps 50000
# Defaults to batch size 512 and zero DataLoader subprocesses:
BATCH_SIZE=1024 bash train_curriculum.sh
# Set WORKERS above zero only if you want parallel data loading:
WORKERS=4 bash train_curriculum.sh
```

`train_curriculum.sh` downloads and parses data for all four Elo bands before
training, targeting 50,000 games per band by default, then runs the four
training and fine-tuning stages. Set `DATA_YEAR`, `DATA_START_MONTH`, and
`DATA_END_MONTH` to choose the archive range; set `GAMES_PER_BAND` to change
the target. Set `DOWNLOAD_DATA=0` to train from prepared datasets instead.

The downloader processes one month at a time: it completes that month's
download, parses it into all four bands, and only then downloads another month.
It reuses/resumes temporary archives and removes each after all four band files
are complete. Use `--month-count 1` to limit a run to one month. Band limits are
inclusive.

`--target-games-per-band` counts complete games already present under the
selected output directory and stops when every band reaches the target. If one
year does not provide enough games, run another year with the same output
directory. Training uses a deterministic 80/20 split grouped by game, and
later curriculum stages replay 25% of sampled positions from earlier bands.
Each stage writes `best_checkpoint.pt` using validation legal-move accuracy;
the curriculum starts in a new `curriculum-v2-*` output directory by default.
The current parser writes game IDs into HDF5, so old HDF5 files must be rebuilt
once with `src.download_months.py` before this training script can use them.

Fine-tune on a stronger band with optional replay from the base set using
`python -m src.train --fine-tune CHECKPOINT --replay-data DATA --replay-ratio 0.25`.
Use `--resume` to continue an interrupted run; fine-tuning starts a new stage.

## Evaluate

Run `python -m src.engine --checkpoint CHECKPOINT` as a UCI engine for a
quick smoke test. To estimate playing strength locally, install
`cutechess-cli` and Stockfish, then run:

```bash
python -m src.benchmark --checkpoint CHECKPOINT --stockfish stockfish \
  --elos 1500 1800 2100 --games 400 --tc 60+0.6
```

The benchmark plays both colors from balanced opening, middlegame, and endgame
positions sampled from local processed games when available. It writes PGNs,
paired score confidence intervals, and a `benchmark-manifest.json` containing
checkpoint and opening hashes plus engine and time-control details in a fresh
timestamped run folder under `benchmark-results/`, preserving older results.
Use an even game count; 400 games per Stockfish setting is the recommended
minimum. Results depend on the Stockfish build and time control and are not an
online rating.

To make a small Stockfish-labeled supplement from prepared local positions:

```bash
python -m src.distill_stockfish \
  --data data/processed/recent-2026-02-04/elo-1800-2200 \
  --output data/processed/stockfish-teacher.h5 --depth 18 \
  --max-positions 100000 --sample-rate 0.05
```

The tool takes a reproducible reservoir sample across all input files and labels
positions with Stockfish's best move and a continuous expected-WDL value from
the teacher's WDL estimate. New HDF5 value labels use `float32`; existing
integer game-result datasets remain readable. It does not change or replace
the original datasets. Fine-tune the same model on this supplemental HDF5 with:

```bash
python -m src.train --data data/processed/stockfish-teacher.h5 \
  --fine-tune CHECKPOINT \
  --replay-data data/processed/recent-2026-02-04/elo-1800-2200 \
  --replay-ratio 0.25 --output-dir checkpoints/teacher --steps 10000
```

Model architecture and checkpoint format remain compatible. Distillation
requires a local Stockfish executable and can take substantial time at higher
depths. The tool refuses to overwrite an existing output file.

## Build the deployment image

The root `Dockerfile` builds a CPU-only web image and starts it with
`python -m src.container_start`. For local testing, provide a non-empty
checkpoint at `WHISKER_CHECKPOINT_PATH`; when it is absent, startup downloads
the object named by `WHISKER_CHECKPOINT_BUCKET` and `WHISKER_CHECKPOINT_KEY`
using the standard AWS credential chain. In ECS, grant the task role read access
to that S3 object. The container listens on `PORT` (8080 by default), and
`/api/health` returns 503 until the model loads. Set
`WHISKER_COOKIE_SECURE=0` only for local plain-HTTP testing; the image defaults
to secure cookies for HTTPS deployments.

CodeBuild can build and push the image with the root `buildspec.yml`. Configure
its `AWS_DEFAULT_REGION`, grant its role permission to push to the `whisker`
ECR repository, enable privileged mode for Docker builds, and create the
repository before the first build.

## Third-party assets

The MP3 sounds and the profile king SVGs in `src/web/assets/` come from
[WintrChess](https://github.com/WintrCat/wintrchess), specifically
`client/public/audio/` and `client/public/img/pieces/standard/`. WintrChess is
licensed under GPL-3.0; its license is included at
[`src/web/assets/WINTRCHESS-GPL-3.0.txt`](src/web/assets/WINTRCHESS-GPL-3.0.txt).

The Cburnett board-piece SVGs in `src/web/assets/pieces/cburnett/` are
reformatted exports of the default piece art bundled by WintrChess's pinned
`react-chessboard` 4.7.3 dependency. The art is by Colin M. L. Burnett
(Cburnett), adapted from the
[Wikimedia Commons SVG chess pieces](https://commons.wikimedia.org/wiki/Category:SVG_chess_pieces)
and distributed under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
