# NOTICE

This repository is licensed under the **Mozilla Public License 2.0** (see `LICENSE`).
The notice below is retained under MPL-2.0 §3.4 and must be preserved in
redistributions.

## Reference implementation

| Project | License | Relationship |
|---|---|---|
| [openvpi/DiffSinger](https://github.com/openvpi/DiffSinger) | **Apache-2.0** | Numerical reference for the MiniNSF sine source (`Generator.fastsinegen(f0)`, `modules/nsf_hifigan/models.py`). |

This repository is an **independent C implementation** of the algorithm. It
reproduces DiffSinger's phase-accumulation and sine-source semantics (float32
phase accumulation, `fmod`, no CUDA prefix-scan adjustment) so that exported
vocoder weights produce matching output, but no DiffSinger source code is copied
included here. Only the algorithm is referenced, so no Apache-2.0 source-code
obligations attach to this repository.

> Correction: earlier revisions of `README.md` listed OpenVPI DiffSinger as MIT.
> It is licensed under **Apache License 2.0**.

The full Apache-2.0 text is available at
<https://www.apache.org/licenses/LICENSE-2.0>.

## Scope

This project implements only the MiniNSF sine source used by DiffSinger's
exported vocoder path. It is not a full implementation of the original NSF model
family.

## Trademarks

"DiffSinger" and "OpenUTAU" are trademarks of their respective owners; this
project is not affiliated with them.
