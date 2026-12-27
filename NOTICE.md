# Source and Distribution Notes

SAMOT is installed separately from the [authors' repository](https://github.com/happylife-pk/SAMOT).
`scripts/setup_samot.sh` pins release `v1.0.1`, commit
`ed78892928229ef218e2a34ca8f3848877f783e2`. The local `SAMOT/` checkout is ignored by Git.

The audio sample alignment in `object_conditioned_avis/video_inputs.py` is adapted from
`samot/video.py` in that release. The [SAMOT MIT notice](docs/licenses/SAMOT-MIT.txt)
is included for that portion. SAMOT itself retains its upstream license
and third-party notices in the dependency checkout.

Third-party datasets and external weights are obtained from their
distributors. The small activity head checkpoint is included separately.

Before publishing, assign the license for your additions, confirm the
rights to redistribute the included head checkpoint,
and add the final manuscript citation if available.
