# Note on commit hashes in run.json

The `picotron_commit` field in `results/runs/*/run.json` records the short hash of the picotron checkout used
for each run. After the experiments, the fix commits were re-authored (author e-mail only) before publishing,
which changed their hashes. `git diff` between the old and new heads is empty, so the code that produced
these results is exactly the code in `patches/`:

| Checkout | Hash at run time | Published head |
| --- | --- | --- |
| `third_party/picotron` (lab/instrument, patches 0001–0003) | 3118c62 | rebuilt by `setup.sh` |
| `third_party/picotron-fixed` (lab/all-fixes, patches 0001–0008) | 5e7f5ec (E1 `fx` rerun, E2); earlier E1 `fx`/`tpfix` used 7de95be, i.e. without patch 0008 | rebuilt by `setup.sh` |

The first E1 `fx` pass (before patch 0008) was overwritten by the rerun under the same run names, so the
8.6e-4 PP residual described in the README is not kept as loss curves. The evidence for that issue is kept in
`results/runs/dbg_base`, `dbg_pp2` (gradients 4x too large, squared norms 16x) and `dbg_pp2_fixed` (identical
after patch 0008), all produced with `LAB_DUMP_STEP1=1`. `results/archive/` keeps the very first exploratory pass.
