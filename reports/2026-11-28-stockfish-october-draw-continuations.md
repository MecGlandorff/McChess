# October Stockfish Benchmark Draw Continuations

The 38 games stopped by claim-based adjudication continued to **5 wins, 8 draws, and 25 losses** for
McChess. They scored 9 points in place of the original 19.

Keeping all recorded prefixes and the other 162 results fixed gives
**62.50%** (117 W / 16 D / 67 L), versus 67.5% in the archived run. This measures
continuations of the archived games. The corrected MCTS can also change
decisions before those stopping positions.

| Stockfish UCI Elo | Wins | Draws | Losses | Ply-limit draws |
|---:|---:|---:|---:|---:|
| 1800 | 1 | 0 | 0 | 0 |
| 2000 | 0 | 0 | 1 | 0 |
| 2200 | 0 | 0 | 2 | 0 |
| 2400 | 0 | 1 | 3 | 0 |
| 2600 | 2 | 2 | 2 | 0 |
| 2800 | 2 | 1 | 5 | 0 |
| 3000 | 0 | 2 | 5 | 2 |
| 3190 | 0 | 2 | 7 | 0 |

The source was the [October 28 benchmark](2026-10-28-stockfish-resnet-c-epoch30-wide-ladder.md).
Each continuation replayed the recorded moves to recover repetition history. The
400-ply cap includes that history. Every game started a fresh Stockfish
process. The two workers shared an RTX 4060 Laptop GPU and used 1,000
simulations per move with inference batch 8. Stockfish 18 used the original
one-second, one-thread, 16 MiB hash settings. The workers played 2,649 new plies
in 32 min 48 s wall time, measured from the first game start to the last
completion. All 38 games passed legal replay and result checks.

The [result JSON](data/stockfish_resnet_c_epoch30_october_draw_continuations.json) records
the original game IDs, new moves, engine and model checksums, configuration,
and hardware. It also stores the original and fixed-prefix logistic fits as
diagnostics for this Stockfish handicap scale.

- Evaluation commit: `e50e37f29e112fc1482ddf5ad5f4cf05bded10da`
- Result SHA-256: `d48a54aece40f0ce69659971a36f4cdd87a87da805d7b03a63811100557235e1`
