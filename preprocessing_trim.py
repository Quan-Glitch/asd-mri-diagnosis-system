import os
import numpy as np
import nibabel as nib
import pandas as pd
from glob import glob
from tqdm import tqdm
import matplotlib.pyplot as plt
import json
# 设置Matplotlib支持中文
plt.rcParams['font.sans-serif'] = ['SimHei', 'WenQuanYi Micro Hei', 'Heiti TC']
plt.rcParams['axes.unicode_minus'] = False

def trim_first_10_timepoints(in_root, out_root):
    """
    剔除每个fMRI数据的前10个时间点
    """
    # 创建输出目录结构
    os.makedirs(out_root, exist_ok=True)

    # 初始化报告
    trim_report = {
        'total_subjects': 0,
        'successful_trim': 0,
        'failed_subjects': [],
        'subjects_info': {}
    }

    # 遍历所有数据
    subjects_processed = 0

    for split in ['train_r', 'val_r']:
        for label in ['0', '1']:
            input_dir = os.path.join(in_root, split, label)
            output_dir = os.path.join(out_root, split, label)
            os.makedirs(output_dir, exist_ok=True)

            # 获取所有受试者文件夹
            subject_dirs = [d for d in os.listdir(input_dir)
                            if os.path.isdir(os.path.join(input_dir, d))]

            for subject_id in tqdm(subject_dirs, desc=f"处理 {split}/{label}"):
                input_path = os.path.join(input_dir, subject_id, 'rest.nii.gz')
                output_path = os.path.join(output_dir, subject_id, 'rest_trimmed.nii.gz')

                # 创建受试者输出目录
                os.makedirs(os.path.dirname(output_path), exist_ok=True)

                try:
                    # 加载fMRI数据
                    img = nib.load(input_path)
                    data = img.get_fdata()
                    header = img.header
                    affine = img.affine

                    # 记录原始信息
                    original_shape = data.shape
                    original_timepoints = original_shape[3] if len(original_shape) > 3 else 1

                    # 检查时间点数量是否足够
                    if original_timepoints <= 10:
                        error_msg = f"时间点不足: 只有{original_timepoints}个时间点，需要至少11个"
                        raise ValueError(error_msg)

                    # 剔除前10个时间点
                    trimmed_data = data[..., 10:]
                    trimmed_timepoints = trimmed_data.shape[3]

                    # 创建新的NIfTI图像
                    trimmed_img = nib.Nifti1Image(trimmed_data, affine, header)

                    # 保存处理后的数据
                    nib.save(trimmed_img, output_path)

                    # 生成质量检查图
                    generate_trim_visualization(data, trimmed_data, subject_id,
                                                output_dir, original_timepoints, trimmed_timepoints)

                    # 更新报告
                    trim_report['total_subjects'] += 1
                    trim_report['successful_trim'] += 1
                    trim_report['subjects_info'][subject_id] = {
                        'split': split,
                        'label': label,
                        'original_timepoints': original_timepoints,
                        'trimmed_timepoints': trimmed_timepoints,
                        'original_shape': original_shape,
                        'trimmed_shape': trimmed_data.shape,
                        'status': 'success'
                    }

                    subjects_processed += 1

                except Exception as e:
                    # 记录失败信息
                    error_info = {
                        'subject_id': subject_id,
                        'split': split,
                        'label': label,
                        'error': str(e),
                        'status': 'failed'
                    }
                    trim_report['failed_subjects'].append(error_info)
                    trim_report['subjects_info'][subject_id] = error_info

                    print(f"处理失败 {subject_id}: {str(e)}")

    # 计算成功率
    if trim_report['total_subjects'] > 0:
        trim_report['success_rate'] = trim_report['successful_trim'] / trim_report['total_subjects']
    else:
        trim_report['success_rate'] = 0

    return trim_report


def generate_trim_visualization(original_data, trimmed_data, subject_id, output_dir,
                                original_tp, trimmed_tp):
    """
    生成剔除前10个时间点的可视化对比图
    """
    # 创建对比图
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle(f'时间点剔除检查 - {subject_id}\n原始时间点: {original_tp}, 剔除后: {trimmed_tp}',
                 fontsize=16, y=0.95)

    # 选择中间时间点进行可视化
    original_mid_tp = original_tp // 2
    trimmed_mid_tp = trimmed_tp // 2

    # 原始数据 - 轴向视图
    axes[0, 0].imshow(original_data[:, :, original_data.shape[2] // 2, original_mid_tp].T,
                      cmap='gray', origin='lower')
    axes[0, 0].set_title(f'原始数据 (t={original_mid_tp})')
    axes[0, 0].axis('off')

    # 剔除后数据 - 轴向视图
    axes[1, 0].imshow(trimmed_data[:, :, trimmed_data.shape[2] // 2, trimmed_mid_tp].T,
                      cmap='gray', origin='lower')
    axes[1, 0].set_title(f'剔除后数据 (t={trimmed_mid_tp})')
    axes[1, 0].axis('off')

    # 原始数据 - 时间序列示例
    voxel_pos = (original_data.shape[0] // 2, original_data.shape[1] // 2, original_data.shape[2] // 2)
    original_ts = original_data[voxel_pos[0], voxel_pos[1], voxel_pos[2], :]

    axes[0, 1].plot(original_ts, 'b-', linewidth=1)
    axes[0, 1].axvline(x=10, color='r', linestyle='--', label='剔除点')
    axes[0, 1].set_title('原始时间序列')
    axes[0, 1].set_xlabel('时间点')
    axes[0, 1].set_ylabel('信号强度')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # 剔除后数据 - 时间序列示例
    trimmed_ts = trimmed_data[voxel_pos[0], voxel_pos[1], voxel_pos[2], :]

    axes[1, 1].plot(trimmed_ts, 'g-', linewidth=1)
    axes[1, 1].set_title('剔除后时间序列')
    axes[1, 1].set_xlabel('时间点')
    axes[1, 1].set_ylabel('信号强度')
    axes[1, 1].grid(True, alpha=0.3)

    # 信号强度分布对比
    axes[0, 2].hist(original_data.flatten(), bins=100, alpha=0.7, color='blue',
                    label=f'原始 (均值: {np.mean(original_data):.2f})')
    axes[0, 2].set_title('原始数据强度分布')
    axes[0, 2].set_xlabel('信号强度')
    axes[0, 2].set_ylabel('频数')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)

    axes[1, 2].hist(trimmed_data.flatten(), bins=100, alpha=0.7, color='green',
                    label=f'剔除后 (均值: {np.mean(trimmed_data):.2f})')
    axes[1, 2].set_title('剔除后数据强度分布')
    axes[1, 2].set_xlabel('信号强度')
    axes[1, 2].set_ylabel('频数')
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{subject_id}_trim_visualization.png'),
                dpi=150, bbox_inches='tight')
    plt.close()


def generate_trim_report(trim_report, out_root):
    """
    生成详细的剔除报告
    """
    # 保存JSON报告
    report_path = os.path.join(out_root, 'trimming_report.json')
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(trim_report, f, indent=4, ensure_ascii=False)

    # 生成CSV摘要报告
    successful_subjects = []
    for subject_id, info in trim_report['subjects_info'].items():
        if info.get('status') == 'success':
            successful_subjects.append({
                'subject_id': subject_id,
                'split': info['split'],
                'label': info['label'],
                'original_timepoints': info['original_timepoints'],
                'trimmed_timepoints': info['trimmed_timepoints'],
                'timepoints_removed': info['original_timepoints'] - info['trimmed_timepoints']
            })

    if successful_subjects:
        df_success = pd.DataFrame(successful_subjects)
        success_path = os.path.join(out_root, 'successful_trimming.csv')
        df_success.to_csv(success_path, index=False, encoding='utf-8')

    # 生成失败报告
    if trim_report['failed_subjects']:
        df_failed = pd.DataFrame(trim_report['failed_subjects'])
        failed_path = os.path.join(out_root, 'failed_trimming.csv')
        df_failed.to_csv(failed_path, index=False, encoding='utf-8')

    # 生成统计摘要
    summary = {
        '总受试者数': trim_report['total_subjects'],
        '成功处理数': trim_report['successful_trim'],
        '失败数': len(trim_report['failed_subjects']),
        '成功率': f"{trim_report['success_rate'] * 100:.2f}%",
        '按分组统计': {}
    }

    # 按分组统计
    for split in ['train_r', 'val_r']:
        for label in ['0', '1']:
            count = sum(1 for info in trim_report['subjects_info'].values()
                        if info.get('split') == split and info.get('label') == label
                        and info.get('status') == 'success')
            group_key = f"{split}_{'正常' if label == '0' else 'ASD'}"
            summary['按分组统计'][group_key] = count

    summary_path = os.path.join(out_root, 'trimming_summary.json')
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)

    return summary


def main():
    """
    主函数：执行时间点剔除处理
    """
    # 配置路径
    in_root = "D:\\ABIDE数据2025.9.20"
    out_root = "D:\\ABIDE_trimmed"

    print("开始执行fMRI数据时间点剔除处理")
    print("=" * 50)
    print(f"输入目录: {in_root}")
    print(f"输出目录: {out_root}")
    print("=" * 50)

    # 执行剔除处理
    trim_report = trim_first_10_timepoints(in_root, out_root)

    # 生成报告
    summary = generate_trim_report(trim_report, out_root)

    # 打印结果摘要
    print("\n处理完成！")
    print("=" * 50)
    print("处理结果摘要:")
    print(f"总受试者数: {summary['总受试者数']}")
    print(f"成功处理数: {summary['成功处理数']}")
    print(f"失败数: {summary['失败数']}")
    print(f"成功率: {summary['成功率']}")

    print("\n按分组统计:")
    for group, count in summary['按分组统计'].items():
        print(f"  {group}: {count}个受试者")

    print(f"\n详细报告已保存至: {out_root}")
    print("1. trimming_report.json - 完整处理报告")
    print("2. successful_trimming.csv - 成功处理受试者列表")
    if trim_report['failed_subjects']:
        print("3. failed_trimming.csv - 失败受试者列表")
    print("4. trimming_summary.json - 统计摘要")
    print("5. 各受试者可视化对比图 - 在相应输出目录中")


if __name__ == "__main__":
    main()