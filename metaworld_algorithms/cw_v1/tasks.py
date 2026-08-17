CW10_V1 = [
    "hammer-v1",
    "push-wall-v1",
    "faucet-close-v1",
    "push-back-v1",
    "stick-pull-v1",
    "handle-press-side-v1",
    "push-v1",
    "shelf-place-v1",
    "window-close-v1",
    "peg-unplug-side-v1",
]

CW20_V1 = CW10_V1 + CW10_V1

CW_TASK_SEQS = {
    "CW10": CW10_V1,
    "CW20": CW20_V1,
}
