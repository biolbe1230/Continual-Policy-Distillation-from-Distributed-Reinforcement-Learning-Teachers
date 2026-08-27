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


def task_instance_keys(tasks: list[str]) -> tuple[list[str], dict[str, str]]:
    """Give repeated benchmark tasks stable, occurrence-specific identities.

    CW20 intentionally repeats the CW10 sequence.  Environment construction
    still needs the original task name, while training metadata and evaluation
    matrices need one unique column per occurrence.
    """
    totals = {task: tasks.count(task) for task in set(tasks)}
    seen: dict[str, int] = {}
    keys: list[str] = []
    key_to_task: dict[str, str] = {}
    for task in tasks:
        seen[task] = seen.get(task, 0) + 1
        key = task if totals[task] == 1 else f"{task}#{seen[task]}"
        keys.append(key)
        key_to_task[key] = task
    return keys, key_to_task
