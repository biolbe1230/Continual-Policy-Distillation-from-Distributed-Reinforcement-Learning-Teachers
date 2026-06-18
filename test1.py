#!/usr/bin/env python3
"""
重命名Meta-World worker模型文件为任务名称。
用法：
    python test1.py           # 实际执行重命名
    python test1.py --dry-run # 仅预览操作，不实际修改
"""

import os
import sys
import glob
import argparse

# 任务名称列表（顺序与worker_0至worker_49对应）
ALL_V3_ENVIRONMENTS = [
    "reach-v3", "push-v3", "pick-place-v3", "door-open-v3",
    "drawer-open-v3", "drawer-close-v3", "button-press-topdown-v3", "peg-insert-side-v3",
    "window-open-v3", "window-close-v3", "coffee-pull-v3", "pick-out-of-hole-v3",
    "disassemble-v3", "pick-place-wall-v3", "basketball-v3", "stick-pull-v3",
    "button-press-wall-v3", "faucet-open-v3", "door-lock-v3", "lever-pull-v3",
    "sweep-into-v3", "faucet-close-v3", "coffee-button-v3", "button-press-topdown-wall-v3",
    "dial-turn-v3", "assembly-v3", "bin-picking-v3", "box-close-v3",
    "button-press-v3", "coffee-push-v3", "door-close-v3", "door-unlock-v3",
    "hand-insert-v3", "hammer-v3", "handle-press-side-v3", "handle-press-v3",
    "handle-pull-side-v3", "handle-pull-v3", "plate-slide-v3", "plate-slide-side-v3",
    "plate-slide-back-v3", "plate-slide-back-side-v3", "peg-unplug-side-v3", "soccer-v3",
    "stick-push-v3", "push-wall-v3", "push-back-v3", "reach-wall-v3",
    "shelf-place-v3", "sweep-v3",
]

BASE_DIR = "/data/models/hqj/metaworld/teachers"

def extract_index(filename):
    """从文件名中提取worker编号"""
    basename = os.path.basename(filename)
    # 去掉扩展名
    name_part = basename.split('.')[0]
    if name_part.startswith('worker_'):
        try:
            return int(name_part[len('worker_'):])
        except ValueError:
            return -1
    return -1

def main():
    parser = argparse.ArgumentParser(description="重命名worker模型文件为任务名称")
    parser.add_argument('--dry-run', action='store_true', help="仅打印预览，不执行重命名")
    args = parser.parse_args()

    # 获取所有worker文件（支持任意扩展名）
    pattern = os.path.join(BASE_DIR, "worker_*")
    worker_files = glob.glob(pattern)

    # 按编号排序
    worker_files.sort(key=extract_index)

    # 过滤出有效编号（0-49）的文件
    valid_files = []
    for f in worker_files:
        idx = extract_index(f)
        if 0 <= idx < len(ALL_V3_ENVIRONMENTS):
            valid_files.append((idx, f))
    valid_files.sort(key=lambda x: x[0])  # 按索引排序

    if len(valid_files) != 50:
        print(f"警告: 找到 {len(valid_files)} 个有效worker文件，预期50个。")
        # 仍继续处理现有文件，但可能不完整

    print(f"工作目录: {BASE_DIR}")
    print(f"共找到 {len(valid_files)} 个文件\n")

    # 执行重命名
    for idx, old_path in valid_files:
        env_name = ALL_V3_ENVIRONMENTS[idx]
        dirname = os.path.dirname(old_path)
        basename = os.path.basename(old_path)
        # 分离扩展名
        root, ext = os.path.splitext(basename)
        new_name = env_name + ext
        new_path = os.path.join(dirname, new_name)

        # 检查目标文件是否已存在
        if os.path.exists(new_path):
            print(f"跳过: {new_path} 已存在，无法覆盖")
            continue

        print(f"{old_path} -> {new_path}")
        if not args.dry_run:
            try:
                os.rename(old_path, new_path)
            except Exception as e:
                print(f"  错误: {e}")

    if args.dry_run:
        print("\n[DRY RUN] 以上为预览，未实际修改任何文件。")

if __name__ == "__main__":
    main()