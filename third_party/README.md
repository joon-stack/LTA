# Vendored upstream code

`minWM` holds the files of the upstream commit below that Wan training uses, unmodified
(taken from a `git archive` export), plus its license files, so Wan training needs no
network checkout. `UPSTREAM.json` records the same commit for
`wan_lta.upstream`, which checks it at startup.

| Path | Upstream | Commit | License | Left out |
| --- | --- | --- | --- | --- |
| `minWM` | https://github.com/shengshu-ai/minWM | `75322cc41e1d` | Apache-2.0 | `assets/`, docs, tests, tools, demos, docker, CI, HunyuanVideo model code and configs, text encoder, data preprocessing |

The HunyuanVideo model code (`minwm/modeling/hy15/`) and its Tencent license are left out. `NOTICE` and `THIRD_PARTY_LICENSES.md` are kept as upstream wrote them, so they still list it.

Model weights are not vendored.
