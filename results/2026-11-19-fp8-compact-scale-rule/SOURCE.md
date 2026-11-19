# Source lines read for this check

Repository: tpurtell/cuteafd. v5.0.0 = d8e566e85; v6.0.0 = 15148d339. Line numbers at those tags.

## v5.0.0

rust/crates/cuteafd-daemon/src/shared/native_attention.rs:74 (runtime path; the file's test module starts at line 88):

        let rule = if mode == AttentionMode::Fp8Compact { crate::shared::fp8_linear::Fp8Scales::Amax } else { rule };

rust/crates/cuteafd-daemon/src/families/glm5_flash/weights.rs:882-883 (GLM-5.3-Flash caller; passes the configured FP8_SCALES rule):

                    let records = attention_records(&self.checkpoint.snapshot, &selected, self.checkpoint.attention_mode(),
                        &layout, self.fp8_scales, values.buffer, scales.as_ref().map(|s| s.buffer))?;

rust/crates/cuteafd-loader/src/plan/checkpoint/view.rs:14 (recipe identity of the fp8-compact view):

    pub const FP8_RECIPE: &str = "row-major-e4m3-f32-block128-rne-amax448-v1";

rust/crates/cuteafd-daemon/src/families/glm5_flash/mod.rs:296-304 (GLM-5.3-Flash FP8_SCALES default and its documented reason):

        /// Scale rule of the FP8 copies made from BF16 weights at load (KDA
        /// projections, LM head, drafter): amax / 448, the smallest power of two
        /// >= it (pow2), or per block whichever of the two leaves the smaller
        /// error (best). pow2: 84-86% of the KDA q/k/v/o weights have at most
        /// E4M3's 3 mantissa bits and quantize exactly (relative RMS 2.4e-2 ->
        /// 4.5e-4); the decode-path gate passed (NLL 1.1443 -> 1.1429, KL 0.0443
        /// -> 0.0386).
        #[arg(long, value_enum, default_value_t = crate::shared::fp8_linear::Fp8Scales::Pow2)]
        pub fp8_scales: crate::shared::fp8_linear::Fp8Scales,

rust/crates/cuteafd-daemon/src/families/glm5_flash/weights.rs:1551 and :1567 (unit test: requests Pow2, asserts the fp8-compact conversion job uses Amax):

                                Fp8Scales::Pow2, buffer(256*256*2), fp8.then(|| buffer(256)));
                                assert_eq!(*rule,Fp8Scales::Amax);

docs/options.md:303 (FP8_SCALES row; no exception for fp8-compact is stated):

    | `FP8_SCALES` | `amax` | `amax`, `pow2`, `best` | Scale rule for FP8 copies made at load. |

## v6.0.0

rust/crates/cuteafd-daemon/src/shared/native_attention.rs:91:

        let rule = if mode == CoreView::Fp8Compact { crate::shared::fp8_linear::Fp8Scales::Amax } else { rule };

rust/crates/cuteafd-daemon/src/families/glm5_flash/weights.rs:870-871 (caller):

                    let records = attention_records(&self.checkpoint.snapshot, &selected, self.checkpoint.projection_view(&layout.stem),
                        &layout, cuteafd_loader::formats::native_attention::Fp8Role::exact("projection", true), self.fp8_scales, values.buffer, scales.as_ref().map(|s| s.buffer))?;

rust/crates/cuteafd-daemon/src/families/glm5_flash/weights.rs:1635 and :1651 (unit test):

                                Fp8Scales::Pow2, buffer(256*256*2), fp8.then(|| buffer(256)));
                                assert_eq!(*rule,Fp8Scales::Amax);

rust/crates/cuteafd-loader/src/plan/checkpoint/view.rs:10:

    pub const FP8_RECIPE: &str = "row-major-e4m3-f32-block128-rne-amax448-qualified-mtp-v3";

rust/crates/cuteafd-daemon/src/families/glm5_flash/mod.rs:294 (GLM-5.3-Flash default, unchanged):

        #[arg(long, value_enum, default_value_t = crate::shared::fp8_linear::Fp8Scales::Pow2)]

docs/options.md:904 (FP8_SCALES row, unchanged):

    | `FP8_SCALES` | `amax` | `amax`, `pow2`, `best` | Scale rule for FP8 copies made at load. |

## Launch logs (2026-11-15 run, arms fp8c and k325-fp8c)

receipts/fp8c-launch-logs.txt holds 13 server-log file names (fp8c and k325-fp8c serving and scoring launches of results/2026-11-15-fp8-core-contrasts), each of which logs the recipe below, followed by that recipe line as logged once. Those launches set only ATTENTION_MODE=fp8-compact and no FP8_SCALES (the run's code/run_stage.sh), so the GLM-5.3-Flash default (pow2) was the configured rule.

    fp8_recipe="row-major-e4m3-f32-block128-rne-amax448-v1"

## v5.0.0: FP8 copies of the MLA and shared/dense FFN weights on every GLM-5.3-Flash arm

rust/crates/cuteafd-daemon/src/families/glm5_flash/weights.rs:393-401 (the fp8() helper: native FP8 blocks are used as stored; BF16 sources are converted on the GPU at load, with no setting that keeps them BF16):

        fn fp8(&self, names: &[String], layout: super::fp8::Layout) -> Result<(DeviceAllocation<'a>, DeviceAllocation<'a>)> {
            let _memory_format = cuteafd_ffi::memory_ledger::format("fp8");
            if layout == super::fp8::Layout::Block && self.all_native_blocks(names)? {
                return self.native_blocks(0, names, None);
            }
            if self.all_bf16(names)? {
                let parts = names.iter().map(|n| QuantPart::Tensor(n)).collect::<Vec<_>>();
                return self.gpu_fp8(&parts, layout, false, 0);
            }

rust/crates/cuteafd-daemon/src/families/glm5_flash/weights.rs:523 (the conversion job takes the configured FP8_SCALES rule):

                let job = Job::Quant { rows: 0..rows.len(), pitch, col0, cols, layout, rule: self.fp8_scales,

rust/crates/cuteafd-daemon/src/families/glm5_flash/weights.rs:757-762 (MLA projections through fp8()):

            let projections: Vec<_> = cuteafd_loader::families::glm5_flash::core_fp8_projections("mla")
                .iter().map(|name| a(name)).collect();
            let (q, s) = self.fp8(&projections[..2], block)?;
            ops.insert("w_qkv_a_fp8", q);
            ops.insert("w_qkv_a_scale", s);
            let (q, s) = self.fp8(&projections[2..3], block)?;

rust/crates/cuteafd-daemon/src/families/glm5_flash/weights.rs:975-980 (shared/dense FFN through fp8()):

                let projections: Vec<_> = cuteafd_loader::families::glm5_flash::core_fp8_projections("mlp")
                    .iter().map(|name| format!("{mlp}.{name}")).collect();
                let (q, s) = self.fp8(&projections[..2], block)?;
                ops.insert("w_gate_up_fp8", q);
                ops.insert("w_gate_up_scale", s);
                let (q, s) = self.fp8(&projections[2..3], block)?;

docs/options.md:310 (the prefill setting selects the activation format; it has no effect on whether these weight copies are made):

    | `GLM5_FLASH_FP8_PREFILL` (alias `GLMF_FP8_PREFILL`) | unset | pass list (`kda-o`, …) | GLM Flash prefill layers run W8A8. |

With the setting on, these layers run W8A8 in prefill; with it off, the same FP8 weight copies run with BF16 activations (W8A16).

## v6.0.0: can a plain checkpoint select fp8-compact?

docs/mc-checkpoints.md:68 (v6.0.0):

    A repository is MC only when `cuteafd-mc.json` exists. Its size and every selected

docs/options.md:739 (v6.0.0, CORE_VIEW row, start):

    | `CORE_VIEW` | unset (= `original`) | `original`, `k8-compact`, `k6-compact`, `fp8-compact` | Immutable MC dense-core view. Plain checkpoints support original only. FP8 converts exactly original `core_tensors` from its BF16 index with the shared block-128 recipe; no alternate index reads. Flash supports its full MC core. Muse s …

On v6.0.0 the core views are selected through CORE_VIEW and require a multi-core checkpoint (cuteafd-mc.json); the HQA checkpoint used here has no such file. Whether a plain HQA checkpoint can select fp8-compact on v6.0.0 is not established by this reading.

## v3.0.1 and v4.0.0: the same load-time FP8 copies of MLA and FFN weights

v4.0.0 (tag 55dc4e242), rust/crates/cuteafd-daemon/src/families/glm5_flash/weights.rs:305-312 (fp8() helper; BF16 sources converted on the GPU):

        fn fp8(&self, names: &[String], layout: super::fp8::Layout) -> Result<(DeviceAllocation<'a>, DeviceAllocation<'a>)> {
            let _memory_format = cuteafd_ffi::memory_ledger::format("fp8");
            if layout == super::fp8::Layout::Block && self.all_native_blocks(names)? {
                return self.native_blocks(0, names, None);
            }
            if self.all_bf16(names)? {
                let parts = names.iter().map(|n| QuantPart::Tensor(n)).collect::<Vec<_>>();
                return self.gpu_fp8(&parts, layout, false, 0);

rust/crates/cuteafd-daemon/src/families/glm5_flash/weights.rs:656 and :860 (MLA and FFN through fp8()):

            let projections: Vec<_> = cuteafd_loader::families::glm5_flash::core_fp8_projections("mla")
                let projections: Vec<_> = cuteafd_loader::families::glm5_flash::core_fp8_projections("mlp")

v3.0.1 (tag 9098781f7), rust/crates/cuteafd-daemon/src/families/glm5_flash/weights.rs:318-327 (fp8(): native FP8 blocks when the source stores them, else quantized on the host and uploaded):

        fn fp8(&self, names: &[String], layout: super::fp8::Layout) -> Result<(DeviceAllocation<'a>, DeviceAllocation<'a>)> {
            let _memory_format = cuteafd_ffi::memory_ledger::format("fp8");
            if layout == super::fp8::Layout::Block {
                if let Some(copy) = self.fp8_blocks(names)? {
                    return Ok(copy);
                }
            }
            let (values, scales, _) = self.fp8_host(names, layout)?;
            Ok((self.upload(&values)?, self.upload(&scales)?))
        }

rust/crates/cuteafd-daemon/src/families/glm5_flash/weights.rs:489 and :580 (MLA and FFN through fp8()):

            let (q, s) = self.fp8(&[a("q_a_proj.weight"), a("kv_a_proj_with_mqa.weight")], block)?;
                let (q, s) = self.fp8(&[format!("{mlp}.gate_proj.weight"), format!("{mlp}.up_proj.weight")], block)?;

## Two-GPU (TP2) loader path: what the runs on this site executed

Every run here used two GPUs. On that path the MLA and FFN weights go through fp8_on / fp8_split, which convert BF16 sources to FP8 at load the same way.

v5.0.0 rust/crates/cuteafd-daemon/src/families/glm5_flash/weights.rs:591-600 (fp8_on) and :1159-1166 (fp8_split):

        fn fp8_on(&self, rank: usize, names: &[String], layout: super::fp8::Layout)
            -> Result<(DeviceAllocation<'a>, DeviceAllocation<'a>)> {
            if rank == 0 { return self.fp8(names, layout); }
            if layout == super::fp8::Layout::Block && self.all_native_blocks(names)? {
                return self.native_blocks(rank, names, None);
            }
            ensure!(self.all_bf16(names)?, "{names:?}: FP8 {layout:?} replicas take BF16 or native block sources");
            let parts = names.iter().map(|n| QuantPart::Tensor(n)).collect::<Vec<_>>();
            self.on_rank(rank, || self.gpu_fp8(&parts, layout, false, rank))
        }

        fn fp8_split(&self, names: &[String], axis: Axis, ranks: usize)
            -> Result<Vec<(DeviceAllocation<'a>, DeviceAllocation<'a>)>> {
            ensure!(axis == Axis::Rows || names.len() == 1, "{names:?}: concatenated weights split by rows");
            if self.all_bf16(names)? {
                return self.gpu_fp8_split(names, axis, ranks);
            }
            ensure!(self.all_native_blocks(names)?, "{names:?}: split FP8 blocks require BF16 or native E4M3 sources");
            (0..ranks).map(|rank| self.native_blocks(rank, names, Some((axis, ranks)))).collect()

v5.0.0 rust/crates/cuteafd-daemon/src/families/glm5_flash/weights.rs:1346-1356 (MLA, two GPUs) and :1369-1375 (FFN, two GPUs):

                    let projections: Vec<_> = cuteafd_loader::families::glm5_flash::core_fp8_projections("mla")
                        .iter().map(|name| a(name)).collect();
                    let (q, s): (Vec<_>, Vec<_>) = self.on_every_rank_pair(|r| self.fp8_on(r, &projections[..2],
                        super::fp8::Layout::Block))?.into_iter().unzip();
                    put(&mut ops, "w_qkv_a_fp8", q);
                    put(&mut ops, "w_qkv_a_scale", s);
                    let (q, s): (Vec<_>, Vec<_>) = self.fp8_split(&projections[2..3], Axis::Rows, ranks)?.into_iter().unzip();
                    put(&mut ops, "w_q_b_fp8", q);
                    put(&mut ops, "w_q_b_scale", s);
                    let (q, s): (Vec<_>, Vec<_>) = self.fp8_split(&projections[3..4], Axis::Cols, ranks)?.into_iter().unzip();
                    put(&mut ops, "w_o_fp8", q);

            if !(dense && self.nvfp4_dense(cfg, &mlp, &mut ops[0])?) {
                let projections: Vec<_> = cuteafd_loader::families::glm5_flash::core_fp8_projections("mlp")
                    .iter().map(|name| format!("{mlp}.{name}")).collect();
                let (q, s): (Vec<_>, Vec<_>) = self.fp8_split(&projections[..2], Axis::Rows, ranks)?.into_iter().unzip();
                put(&mut ops, "w_gate_up_fp8", q);
                put(&mut ops, "w_gate_up_scale", s);
                let (q, s): (Vec<_>, Vec<_>) = self.fp8_split(&projections[2..3], Axis::Cols, ranks)?

v4.0.0 rust/crates/cuteafd-daemon/src/families/glm5_flash/weights.rs:1230-1236 (MLA, two GPUs) and :1254-1258 (FFN, two GPUs); fp8_on at :490, fp8_split at :1043:

                    let projections: Vec<_> = cuteafd_loader::families::glm5_flash::core_fp8_projections("mla")
                        .iter().map(|name| a(name)).collect();
                    let (q, s): (Vec<_>, Vec<_>) = self.on_every_rank_pair(|r| self.fp8_on(r, &projections[..2],
                        super::fp8::Layout::Block))?.into_iter().unzip();
                    put(&mut ops, "w_qkv_a_fp8", q);
                    put(&mut ops, "w_qkv_a_scale", s);
                    let (q, s): (Vec<_>, Vec<_>) = self.fp8_split(&projections[2..3], Axis::Rows, ranks)?.into_iter().unzip();

                let projections: Vec<_> = cuteafd_loader::families::glm5_flash::core_fp8_projections("mlp")
                    .iter().map(|name| format!("{mlp}.{name}")).collect();
                let (q, s): (Vec<_>, Vec<_>) = self.fp8_split(&projections[..2], Axis::Rows, ranks)?.into_iter().unzip();
                put(&mut ops, "w_gate_up_fp8", q);
                put(&mut ops, "w_gate_up_scale", s);

v3.0.1 rust/crates/cuteafd-daemon/src/families/glm5_flash/weights.rs:837-842 (MLA, two GPUs) and :858-862 (FFN, two GPUs); fp8_split at :703:

                    let (q, s) = self.fp8(&[a("q_a_proj.weight"), a("kv_a_proj_with_mqa.weight")], super::fp8::Layout::Block)?;
                    put(&mut ops, "w_qkv_a_fp8", self.replicate(q)?);
                    put(&mut ops, "w_qkv_a_scale", self.replicate(s)?);
                    let (q, s): (Vec<_>, Vec<_>) = self.fp8_split(&[a("q_b_proj.weight")], Axis::Rows, ranks)?.into_iter().unzip();
                    put(&mut ops, "w_q_b_fp8", q);
                    put(&mut ops, "w_q_b_scale", s);

                let (q, s): (Vec<_>, Vec<_>) = self.fp8_split(&[format!("{mlp}.gate_proj.weight"),
                    format!("{mlp}.up_proj.weight")], Axis::Rows, ranks)?.into_iter().unzip();
                put(&mut ops, "w_gate_up_fp8", q);
                put(&mut ops, "w_gate_up_scale", s);
                let (q, s): (Vec<_>, Vec<_>) = self.fp8_split(&[format!("{mlp}.down_proj.weight")], Axis::Cols, ranks)?
