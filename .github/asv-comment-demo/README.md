# ASV comment demo (temporary, do not merge)

Test harness for UXARRAY/uxarray#1872 on a fork. It never runs benchmarks.

`.github/workflows/asv-comment-demo.yml` uploads one of these recorded
`asv compare --split` outputs as the `asv-benchmark-results-Linux` artifact, the
same artifact `asv-benchmarking-pr.yml` produces. The real, unmodified comment
script in `asv-benchmarking-comment.yml` then runs through `workflow_run` and
posts to the PR or issue you name. The only change to that workflow is one extra
name in its `workflows:` trigger list.

| Fixture | Source |
|---|---|
| `real-pr1872.txt` | Real ASV output: the comparison the bot posted on UXARRAY/uxarray#1872 (run 41550193524). Only "stayed the same" and "got worse" sections. |
| `synthetic-all-categories.txt` | Synthetic values in the exact `asv compare --split` layout, covering all four sections and every change mark (`-` `*` `+` `!` `x`). Not a performance claim. |

To use it: make this branch the fork's default branch (`workflow_run` and
`workflow_dispatch` only see workflows on the default branch), open a PR or issue
in the fork, then run "ASV Comment Demo" from the Actions tab with its number.
Re-running updates the same bot comment, so use a separate PR or issue for each
fixture you want to keep side by side.
