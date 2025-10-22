import os
import json
import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib.pyplot as plt
from glob import glob
from tqdm import tqdm
import random
# 设置Matplotlib支持中文
plt.rcParams['font.sans-serif'] = ['SimHei', 'WenQuanYi Micro Hei', 'Heiti TC']
plt.rcParams['axes.unicode_minus'] = False

def generate_quality_reports(in_root, out_dir, num_visualize=10):
    """
    生成fMRI数据质量检查报告（优化版：只随机可视化部分受试者）
    """
    # 创建输出目录
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(out_dir, 'visual_reports'), exist_ok=True)

    # 初始化数据结构
    detailed_report = {}
    summary_stats = {
        'total_subjects': 0,
        'valid_subjects': 0,
        'dimension_issues': 0,
        'affine_issues': 0,
        'tr_issues': 0,
        'data_validity_issues': 0,
        'mask_issues': 0,
        'site_info_missing': 0,
        'categories': {
            'train_normal': 0, 'train_asd': 0,
            'val_normal': 0, 'val_asd': 0
        },
        'visualized_subjects': []  # 记录被可视化的受试者
    }

    # 收集所有受试者路径
    subjects = []
    for split in ['train_r', 'val_r']:
        for label in ['0', '1']:
            subject_dirs = glob(os.path.join(in_root, split, label, '*'))
            for subject_dir in subject_dirs:
                subject_id = os.path.basename(subject_dir)
                nii_path = os.path.join(subject_dir, 'rest.nii.gz')

                if os.path.exists(nii_path):
                    subjects.append({
                        'split': split,
                        'label': label,
                        'subject_id': subject_id,
                        'nii_path': nii_path
                    })

    summary_stats['total_subjects'] = len(subjects)

    # 随机选择要可视化的受试者
    if len(subjects) > num_visualize:
        visualized_subjects = random.sample(subjects, num_visualize)
    else:
        visualized_subjects = subjects

    summary_stats['visualized_subjects'] = [s['subject_id'] for s in visualized_subjects]

    # 处理每个受试者
    report_data = []
    for subj in tqdm(subjects, desc="Processing subjects"):
        subject_id = subj['subject_id']
        nii_path = subj['nii_path']
        split = subj['split']
        label = subj['label']

        # 更新类别统计
        if split == 'train_r':
            if label == '0':
                summary_stats['categories']['train_normal'] += 1
            else:
                summary_stats['categories']['train_asd'] += 1
        else:
            if label == '0':
                summary_stats['categories']['val_normal'] += 1
            else:
                summary_stats['categories']['val_asd'] += 1

        try:
            # 加载fMRI数据
            img = nib.load(nii_path)
            data = img.get_fdata()
            header = img.header
            affine = img.affine

            # ① 检查维度/方向一致性
            dims = data.shape
            affine_ok = bool(np.all(np.isfinite(affine)))  # 转换为Python布尔值

            # ② 获取TR值 (重复时间)
            tr = header.get_zooms()[3] if len(header.get_zooms()) > 3 else None
            tr_ok = tr is not None and tr > 0

            # ③ 检查是否有缺帧/损坏
            data_valid = bool(np.all(np.isfinite(data)) and not np.any(np.isnan(data)))  # 转换为Python布尔值

            # ④ 检查是否已有mask (通过数据范围判断)
            data_range = np.ptp(data)  # 值范围
            likely_masked = bool(data_range < 1000)  # 转换为Python布尔值

            # ⑤ 提取站点信息 (从文件名或路径推断)
            site_info = 'Unknown'
            if 'site' in nii_path:
                path_parts = nii_path.split(os.sep)
                for part in path_parts:
                    if 'site' in part.lower():
                        site_info = part
                        break

            # 只在被选中的受试者中生成可视化报告
            if subj in visualized_subjects:
                fig = generate_visual_report(data, subject_id, split, label)
                visual_path = os.path.join(out_dir, 'visual_reports', f"{subject_id}_{split}_{label}.png")
                fig.savefig(visual_path)
                plt.close(fig)
            else:
                visual_path = 'Not visualized'

            # 检查结果汇总
            all_checks_passed = all([affine_ok, tr_ok, data_valid])

            # 更新详细报告
            detailed_report[subject_id] = {
                'split': split,
                'label': label,
                'dimensions': dims,
                'affine_ok': affine_ok,
                'tr': float(tr) if tr else None,  # 确保TR是浮点数或None
                'tr_ok': tr_ok,
                'data_valid': data_valid,
                'likely_masked': likely_masked,
                'site_info': site_info,
                'visual_report': visual_path,
                'all_checks_passed': all_checks_passed
            }

            # 更新CSV报告数据
            report_data.append({
                'Subject_ID': subject_id,
                'Split': split,
                'Label': 'Normal' if label == '0' else 'ASD',
                'Dimensions': f"{dims[0]}x{dims[1]}x{dims[2]}x{dims[3]}",
                'Affine_OK': 'Yes' if affine_ok else 'No',
                'TR(s)': f"{tr:.4f}" if tr else 'Unknown',
                'Data_Valid': 'Yes' if data_valid else 'No',
                'Likely_Masked': 'Yes' if likely_masked else 'No',
                'Site_Info': site_info,
                'Visualized': 'Yes' if subj in visualized_subjects else 'No',
                'All_Checks_Passed': 'Yes' if all_checks_passed else 'No'
            })

            # 更新统计信息
            if all_checks_passed:
                summary_stats['valid_subjects'] += 1
            else:
                if not affine_ok: summary_stats['affine_issues'] += 1
                if not tr_ok: summary_stats['tr_issues'] += 1
                if not data_valid: summary_stats['data_validity_issues'] += 1

            if not affine_ok: summary_stats['dimension_issues'] += 1
            if likely_masked: summary_stats['mask_issues'] += 1
            if site_info == 'Unknown': summary_stats['site_info_missing'] += 1

        except Exception as e:
            # 处理加载失败的情况
            detailed_report[subject_id] = {
                'split': split,
                'label': label,
                'error': str(e),
                'all_checks_passed': False
            }

            report_data.append({
                'Subject_ID': subject_id,
                'Split': split,
                'Label': 'Normal' if label == '0' else 'ASD',
                'Dimensions': 'Failed to load',
                'Affine_OK': 'No',
                'TR(s)': 'Unknown',
                'Data_Valid': 'No',
                'Likely_Masked': 'Unknown',
                'Site_Info': 'Unknown',
                'Visualized': 'No',
                'All_Checks_Passed': 'No'
            })

    # 计算通过率
    if summary_stats['total_subjects'] > 0:
        summary_stats['pass_rate'] = float(summary_stats['valid_subjects'] / summary_stats['total_subjects'])
    else:
        summary_stats['pass_rate'] = 0.0

    # 保存报告
    # 1. CSV简要报告
    df_report = pd.DataFrame(report_data)
    csv_path = os.path.join(out_dir, 'abide_data_quality_report.csv')
    df_report.to_csv(csv_path, index=False)

    # 2. 详细JSON报告
    detailed_path = os.path.join(out_dir, 'abide_data_quality_detailed.json')
    with open(detailed_path, 'w') as f:
        # 确保所有值都是JSON可序列化的
        serializable_report = {}
        for key, value in detailed_report.items():
            serializable_value = {}
            for k, v in value.items():
                if isinstance(v, np.ndarray):
                    serializable_value[k] = v.tolist()  # 将numpy数组转换为列表
                elif isinstance(v, np.generic):
                    serializable_value[k] = v.item()  # 将numpy标量转换为Python标量
                else:
                    serializable_value[k] = v
            serializable_report[key] = serializable_value

        json.dump(serializable_report, f, indent=4)

    # 3. 统计摘要JSON
    summary_path = os.path.join(out_dir, 'abide_data_quality_summary.json')
    with open(summary_path, 'w') as f:
        # 确保所有值都是JSON可序列化的
        serializable_summary = {}
        for key, value in summary_stats.items():
            if isinstance(value, np.generic):
                serializable_summary[key] = value.item()
            elif key == 'categories':
                serializable_summary[key] = value  # 字典已经是可序列化的
            else:
                serializable_summary[key] = value
        json.dump(serializable_summary, f, indent=4)

    print(f"质量检查完成！报告已保存至: {out_dir}")
    print(f"总受试者数: {summary_stats['total_subjects']}")
    print(f"通过所有检查的受试者: {summary_stats['valid_subjects']} ({summary_stats['pass_rate'] * 100:.2f}%)")
    print(f"随机可视化受试者数: {len(visualized_subjects)}")

    return df_report, detailed_report, summary_stats


def generate_visual_report(data, subject_id, split, label):
    """
    为每个受试者生成可视化质量报告
    """
    # 获取中间时间点
    timepoint = data.shape[3] // 2
    mid_volume = data[..., timepoint]

    # 获取中间切片
    x_mid = mid_volume.shape[0] // 2
    y_mid = mid_volume.shape[1] // 2
    z_mid = mid_volume.shape[2] // 2

    fig = plt.figure(figsize=(15, 10))
    fig.suptitle(f"Subject: {subject_id} | Split: {split} | Label: {'Normal' if label == '0' else 'ASD'}",
                 fontsize=16)

    # 轴向视图
    ax1 = fig.add_subplot(231)
    ax1.imshow(mid_volume[:, :, z_mid].T, cmap='gray', origin='lower')
    ax1.set_title(f"Axial View (z={z_mid})")
    ax1.axis('off')

    # 矢状视图
    ax2 = fig.add_subplot(232)
    ax2.imshow(mid_volume[x_mid, :, :].T, cmap='gray', origin='lower')
    ax2.set_title(f"Sagittal View (x={x_mid})")
    ax2.axis('off')

    # 冠状视图
    ax3 = fig.add_subplot(233)
    ax3.imshow(mid_volume[:, y_mid, :].T, cmap='gray', origin='lower')
    ax3.set_title(f"Coronal View (y={y_mid})")
    ax3.axis('off')

    # 时间序列示例
    ax4 = fig.add_subplot(212)
    voxel_values = data[x_mid, y_mid, z_mid, :]
    ax4.plot(voxel_values)
    ax4.set_title(f"Time Series at Voxel ({x_mid}, {y_mid}, {z_mid})")
    ax4.set_xlabel("Time Points")
    ax4.set_ylabel("Signal Intensity")

    plt.tight_layout()
    return fig


def generate_comprehensive_summary(summary_stats, out_dir):
    """
    生成综合统计摘要可视化
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    # 1. 数据分布饼图
    categories = summary_stats['categories']
    labels = ['Train Normal', 'Train ASD', 'Val Normal', 'Val ASD']
    sizes = [categories['train_normal'], categories['train_asd'],
             categories['val_normal'], categories['val_asd']]

    axes[0, 0].pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90)
    axes[0, 0].set_title('Data Distribution by Category')

    # 2. 质量问题条形图
    issues = {
        'Dimension Issues': summary_stats['dimension_issues'],
        'Affine Issues': summary_stats['affine_issues'],
        'TR Issues': summary_stats['tr_issues'],
        'Data Validity Issues': summary_stats['data_validity_issues'],
        'Mask Issues': summary_stats['mask_issues'],
        'Site Info Missing': summary_stats['site_info_missing']
    }

    axes[0, 1].bar(issues.keys(), issues.values())
    axes[0, 1].set_title('Quality Issues Summary')
    axes[0, 1].tick_params(axis='x', rotation=45)

    # 3. 通过率图表
    pass_data = [summary_stats['valid_subjects'],
                 summary_stats['total_subjects'] - summary_stats['valid_subjects']]
    axes[1, 0].bar(['Passed', 'Failed'], pass_data, color=['green', 'red'])
    axes[1, 0].set_title('Quality Check Results')

    # 4. 详细统计表格
    table_data = [
        ['Total Subjects', summary_stats['total_subjects']],
        ['Valid Subjects', summary_stats['valid_subjects']],
        ['Pass Rate', f"{summary_stats['pass_rate'] * 100:.2f}%"],
        ['Visualized Subjects', len(summary_stats['visualized_subjects'])]
    ]

    axes[1, 1].axis('off')
    table = axes[1, 1].table(cellText=table_data,
                             colLabels=['Metric', 'Value'],
                             loc='center',
                             cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'comprehensive_summary.png'))
    plt.close()


if __name__ == "__main__":
    # 配置路径
    in_root = "D:\\ABIDE数据2025.9.20"
    out_dir = "D:\\ABIDE_quality_reports"

    # 设置随机种子以确保结果可重现
    random.seed(42)

    # 生成质量报告
    df_report, detailed_report, summary_stats = generate_quality_reports(in_root, out_dir, num_visualize=10)

    # 生成综合摘要可视化
    generate_comprehensive_summary(summary_stats, out_dir)

    # 打印摘要统计
    print("\n=== 质量检查摘要 ===")
    print(f"总受试者数: {summary_stats['total_subjects']}")
    print(f"训练集正常: {summary_stats['categories']['train_normal']}")
    print(f"训练集ASD: {summary_stats['categories']['train_asd']}")
    print(f"验证集正常: {summary_stats['categories']['val_normal']}")
    print(f"验证集ASD: {summary_stats['categories']['val_asd']}")
    print(f"通过所有检查: {summary_stats['valid_subjects']} ({summary_stats['pass_rate'] * 100:.2f}%)")
    print(f"维度问题: {summary_stats['dimension_issues']}")
    print(f"仿射矩阵问题: {summary_stats['affine_issues']}")
    print(f"TR值问题: {summary_stats['tr_issues']}")
    print(f"数据有效性问题: {summary_stats['data_validity_issues']}")
    print(f"可能已有mask: {summary_stats['mask_issues']}")
    print(f"站点信息缺失: {summary_stats['site_info_missing']}")
    print(f"随机可视化受试者: {', '.join(summary_stats['visualized_subjects'])}")

    # 保存不合格受试者列表
    if not df_report[df_report['All_Checks_Passed'] == 'Yes'].empty:
        failed_subjects = df_report[df_report['All_Checks_Passed'] == 'No']
        failed_path = os.path.join(out_dir, 'failed_subjects.csv')
        failed_subjects.to_csv(failed_path, index=False)
        print(f"\n{len(failed_subjects)}个受试者未通过检查，列表已保存至: {failed_path}")

    # 保存被可视化受试者列表
    visualized_df = df_report[df_report['Visualized'] == 'Yes']
    visualized_path = os.path.join(out_dir, 'visualized_subjects.csv')
    visualized_df.to_csv(visualized_path, index=False)
    print(f"可视化受试者列表已保存至: {visualized_path}")

    print(f"\n所有报告文件已保存至: {out_dir}")
    print("1. abide_data_quality_report.csv - 简要检查报告")
    print("2. abide_data_quality_detailed.json - 详细检查结果")
    print("3. abide_data_quality_summary.json - 统计摘要")
    print("4. visual_reports/ - 随机10个受试者的可视化报告")
    print("5. comprehensive_summary.png - 综合统计摘要图")