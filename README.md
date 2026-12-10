# openfront-ai-model

Inference-only Python strategy for the
[OpenFront headless client](../openfront_headless_client), powered by the
pretrained PPO policy from
[djmango/openfront-ai](https://github.com/djmango/openfront-ai): checkpoint
`ppo_v11/latest.safetensors` (update 2561, stage 26, 38,619,462 params,
133 tensors) with the frozen `ae_v32_nostatic` tile autoencoders
(32ch @ 1/8 fine + 1/16 coarse). This repo contains **no training code and
no weights** — it ports the trained model's observation builder, recurrent
policy network, action sampling and intent translation to Python/ONNX and
feeds it from our own engine sidecar.

## License — read before redistributing

Checked 2026-12-10 against the actual sources:

- **GitHub `djmango/openfront-ai` has no LICENSE file** (GitHub API:
  `license: null`). Absent a license, default copyright applies to their
  code. This repo therefore does **not** copy their Rust/Python/TS code.
  The observation/action *specification* (channel layouts, tables, shapes —
  facts extracted by reading their sources, cited per-module below) is
  reimplemented from scratch in Python/TS.
- **HuggingFace model cards declare `license: mit`** for both
  `djmango/openfront-rl` and `djmango/openfront-tile-autoencoder`
  (repos currently at `2e76d885…` and `e4e4d954…`). The weights are used
  under MIT: this repo downloads them by repo ID at setup time and does
  not vendor them (`.gitignore` excludes `*.safetensors`, `*.onnx`,
  `models/`, `weights/`). Keep the HF attribution if you redistribute
  exported ONNX derived from them.
- **This package's own code is AGPL-3.0-or-later**, matching the headless
  client it builds on (which is itself a clean-room Python reimplementation
  of the AGPL OpenFrontIO protocol/engine-facing code).
- The game engine (OpenFrontIO, AGPL) runs via the headless client's
  existing sidecar; nothing engine-side is added beyond one read-only
  observation query.

Model provenance (verified by download):

| Artifact | Source | SHA-256 |
| --- | --- | --- |
| policy | `djmango/openfront-rl` `ppo_v11/latest.safetensors` @ `2e76d885` | `7836a2c31aa71617e681ac64db147cae88c20bd1c1382a0c258f0a87fdb1a266` |
| AE fine | `djmango/openfront-tile-autoencoder` `ae_v32_nostatic_d8c32.encoder.safetensors` @ `e4e4d954` | `3ee22529f299c8a8bcb6cd978697764cd5e4ed2ff7a7015672f9e193827128bb` |
| AE coarse | same repo, `ae_v32_nostatic_d16c32.encoder.safetensors` | `288d018b887259d59188691d8ad977cd43c0bb7c81b6d4b3895f620154785ce5` |

No ready-made ONNX exists upstream for this checkpoint: neither HF repo
ships `.onnx` files, and the ONNX in their fork's
`resources/webbot/models/` belongs to an older feedforward checkpoint
family (their `webbot_export/` exporter explicitly rejects recurrent
schema-v2/v3 checkpoints). The exporter here (`policy_onnx.py`) is written
against `rust/oftrain/src/policy.rs` directly.

## Architecture

```
sidecar rl_obs (base repo, sidecar/main.ts)
  packed u16 tile state + terrain (base64) | players/units/attacks/
  alliances | legality for the agent          (mirrors rust/engine/src/obs.rs)
        |
        v
openfront_ai.obs.build_obs  (numpy port of ofcore feat.rs @4096034b +
  oftrain engine.rs/batch.rs/policy.rs foveation)
  owner relabel smallID -> slots | 99ch grid = AE latent32 + static6 +
  ego3 + defense1 + transient57 | coarse /16 pooled | 28 player feats |
  32 unit tokens | 11 scalars | 5x64x64 local crop | legal masks
        |
        v
ONNX (policy_onnx.export_all): ae_encoder_d8/d16 + recurrent policy
  (grid towers GC384x6, player transformer, unit tokens, LSTM 512
   with action-outcome-v1 context, all heads; state [h|c] explicit I/O)
        |
        v
openfront_ai.decode: policy.rs act_from_forward sampling (masked
  action/player/unit/build/nuke, hierarchical coarse->fine tile,
  Beta quantity) + ofcore translate.rs -> openfront_client intents
```

Spec source map (checkpoint-era code, commit
`4096034bdb6077e6a66737abefe2fd58fb6433c2`, the state at HF sync time;
upstream HEAD has since diverged for a separate duo run):

- Channels/dims/tables: `rust/ofcore/src/feat.rs` (28 player feats —
  note upstream HEAD is 30 after duo additions; this checkpoint's
  `player_in.weight` is `[160,28]` and trunk input 1131 ⇒ 11 scalars).
- Policy net: `rust/oftrain/src/policy.rs` (foveate 48, LSTM, heads).
- Grid assembly/coarse pooling: `rust/oftrain/src/batch.rs`.
- Tile trim/slot/pool: `rust/oftrain/src/engine.rs`.
- Entities/legality over live state: `rust/engine/src/obs.rs`
  (our sidecar emits the same JSON shape from the TS engine).
- Intent translation: `rust/ofcore/src/translate.rs`.
- Context (`action-outcome-v1`, 14 floats): `rust/oftrain/src/vecenv.rs`
  `ActionOutcome`/`churn_action` + `policy.rs` context column constants.

### Faithful vs approximated

Faithful (direct ports, cited above): tensor layouts and normalization,
owner relabeling to sorted spawn slots, ego classes, transient planes,
player/unit features, legal masks, AE inputs (owners + land/mag/fallout),
coarse pooling rules, foveation crop, masked hierarchical sampling,
Beta quantity, LSTM step, intent translation tile filters.

Known approximations/deviations (each also marked in code):

1. **Neighbor border stats are bug-for-bug.** Upstream
   `neighbor_border_stats` indexes full-res arrays with the /8 stride, so
   f21–f27 sample a scrambled strip. The policy trained on that, so we
   replicate it exactly rather than fix it.
2. **Context `wasted`/`success`** use `engine_wasted=0`: upstream counts
   intents the engine would discard (`count_wasted`); our sidecar does
   not replicate that, so only their empty-intent term is reproduced.
3. **Spawn fallback:** after 8 unspawned model decisions we use the
   headless client's dense-candidate `pick_spawn` (upstream trainer
   force-spawns randomly at the same point). Also, duplicate spawn
   intents are suppressed once we own tiles (multiplayer spawn phase
   outlasts our spawn; training's singleplayer phase ends on spawn).
4. **Tile-region stride:** upstream translator decodes regions with
   `max(GW_MAX, gw)`; policy ids are encoded with fixed `GW_MAX=250`.
   Identical on all training maps (gw≤250); our pinned engine's World
   map is 258 wide at /8, so we decode with the encoding stride (250).
5. **Relations (player feature f25)** are computed from the TS engine's
   relation scores when available; the training engine's relation values
   may drift.
6. **Engine version drift:** upstream trained against their fork
   (`58c536b`, based on ~#4500-era upstream). Our sidecar uses pinned
   `5593bffd` (#6660). Map sizes and engine behavior have moved (e.g.
   World is now 2064×1032). Behavior parity with their published
   `ppo_v11` win rates is **not** claimed and cannot be proven here.
7. Inference is f32; training used bf16 autocast on the conv towers.
   Sampling is stochastic by default (as in training/watch); `--onnx-greedy`
   gives argmax, which upstream notes freezes near spawn — debug only.

## Setup

```powershell
pip install -e ../openfront_headless_client   # sibling base client (editable)
pip install -e ".[ai]"                        # onnxruntime + huggingface_hub + numpy
pip install -e ".[export]"                    # optional, once: torch/safetensors to export ONNX
./scripts/setup_sidecar.ps1  (in ../openfront_headless_client)  # Node sidecar, once
```

This package depends on the headless client as a normal package
dependency satisfied by the editable sibling install above (no vendored
copy, no submodule — the two repos share the sidecar/runner changes that
live in the base repo; see "Base repo changes" below). The core headless
client works without this package; `--strategy onnx-ai` fails with a
pointed message if `openfront_ai` is not installed.

First ONNX use downloads the MIT weights from HF and exports locally
(cached under `~/.cache/openfront-ai-model/`):

```powershell
openfront-ai export --verify    # needs .[export]; ~155 MB download, seconds to export
```

## Run

```powershell
# 1) standalone harness against a real local sidecar game (Onion):
python -m openfront_ai.harness --model-path ~/.cache/openfront-ai-model/onnx --decisions 30

# 2) live dev-server game via the headless client CLI:
python -m openfront_client create --dev-base http://localhost:3001 --dev-workers 2 `
  --username OnnxBot --git-commit DEV --duration 90 --start-immediately `
  --strategy onnx-ai --model-path ~/.cache/openfront-ai-model/onnx
#    (or --model-id djmango/openfront-rl to download+export on first use;
#     ./scripts/dev_e2e_onnx.ps1 wraps the dev-server boot)

# 3) tests:
python -m pytest tests -q
```

Decisions run every 15 ticks (the training cadence). CPU latency measured
on this machine: ~0.5 s/decision on Onion (512×512) including both AE
encoders; large maps (World 2064×1032) are several times slower — the
runner queues turns meanwhile, so expect lag on big maps without a GPU.

## Verification (actually run, 2026-12-10)

- Export: strict safetensors load (all 133 policy tensors + both AE
  encoders, shapes checked), ONNX export, torch↔onnxruntime parity on
  random inputs: max abs diff ≤ 6.1e-05 across all heads/state (AE ≤ 2.5e-06).
- `pytest tests -q` (this repo): **16 passed, 1 skipped** (the skip is the
  opt-in real-checkpoint load test; run it with
  `OPENFRONT_PPO_SAFETENSORS=<path>`). Base client suite unchanged:
  **108 passed, 1 skipped**.
- Harness (real sidecar, Onion, 30 decisions): obs shapes
  grid_fine `(100,48,48)`, grid_coarse `(99,32,32)`, players `(128,28)`,
  units `(32,12)`, local `(5,64,64)`, scalars `(11,)` — all finite;
  action distribution spawn×14 → expand/boat with intent emission every
  decision; median decide latency 526 ms.
- Live dev-server game (Onion config, 90 s): joined, spawned (zero
  `cannot spawn` warnings), 842 turns relayed, model intents included
  attack ×26, allianceRequest ×3, targetPlayer ×2, donate ×3, embargo.
  A World-map run exposed the gw>250 stride deviation (#4 above) and
  repeated spawn rejections; see Limitations.

## Limitations

- Exact observation parity with upstream's trainer cannot be proven
  without their native-engine harness; the ports above are line-cited but
  engine drift (fork `58c536b` vs our pin `5593bffd`) changes game values
  the policy reads. Play strength ≠ published ppo_v11 results.
- World-size maps: gw=258 exceeds the policy's GW_MAX=250 training
  envelope; tile picks decode correctly now, but the policy still sees
  out-of-distribution grid widths.
- CPU-only inference is slow on large maps (see latency note).
- Spawn success depends on engine cluster validation; the model's region
  picks often fail it on the current engine, hence the fallback (#3).
- Attack-source transient planes rely on `Attack.sourceTile()`, which is
  null for most land attacks in the TS engine (upstream TS obsCore had
  the same source), so attack_src planes are mostly empty — same as
  their webbot path, possibly different from their native trainer.

## Base repo changes (../openfront_headless_client, committed separately)

- `sidecar/main.ts`: new read-only `rl_obs` query (entities + legality +
  base64 packed tile state/terrain) mirroring upstream `obs.rs`.
- `strategy.py`: `State.rl_obs` field; `make_strategy("onnx-ai")` lazy
  import of this package.
- `runner.py`: `rl_obs` query hook for strategies with `wants_rl_obs`,
  at the strategy's cadence.
- `cli.py`: `--strategy onnx-ai`, `--model-path`, `--model-id`,
  `--ae-model-id`, `--onnx-greedy` on join/create.
