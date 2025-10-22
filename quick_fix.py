
#!/usr/bin/env python3
# 快速修复站点信息匹配问题

import pandas as pd
import os
from glob import glob

def quick_fix_site_matching():
    """快速修复函数"""

    # 配置路径
    data_root = "D:\\ABIDE_slice_timing_corrected1"
    csv_path = "D:\\ASD原.csv"

    # 收集所有受试者
    subjects = []
    for split in ['train_r', 'val_r']:
        for label in ['0', '1']:
            subject_dirs = glob(os.path.join(data_root, split, label, '*'))
            for subject_dir in subject_dirs:
                subject_id = os.path.basename(subject_dir)
                subjects.append({
                    'subject_id': subject_id,
                    'split': split,
                    'label': int(label)
                })

    print(f"找到 {len(subjects)} 个受试者")

    # 读取CSV文件
    try:
        site_df = pd.read_csv(csv_path, encoding='utf-8')
    except:
        try:
            site_df = pd.read_csv(csv_path, encoding='gbk')
        except:
            print("无法读取CSV文件")
            return

    # 标准化列名
    site_df.columns = site_df.columns.str.strip().str.upper()

    # 创建ID映射（简化版）
    id_map = {}
    for _, row in site_df.iterrows():
        raw_id = str(row['SUB_ID']).strip()
        # 主要使用去除前导零的格式
        if raw_id.isdigit():
            key = str(int(raw_id))
        else:
            key = raw_id
        id_map[key] = str(row['SITE_ID']).strip()

    # 匹配受试者
    matched = 0
    for subject in subjects:
        subject_id = subject['subject_id']

        # 尝试匹配：去除前导零
        if subject_id.isdigit():
            test_id = str(int(subject_id))
            if test_id in id_map:
                subject['site_id'] = id_map[test_id]
                matched += 1
            else:
                subject['site_id'] = 'UNKNOWN'
        else:
            subject['site_id'] = 'UNKNOWN'

    print(f"匹配成功: {matched}/{len(subjects)}")

    # 统计站点分布
    from collections import Counter
    site_counts = Counter([s['site_id'] for s in subjects])
    print("站点分布:")
    for site, count in site_counts.most_common():
        print(f"  {site}: {count}")

    return subjects

if __name__ == "__main__":
    quick_fix_site_matching()
