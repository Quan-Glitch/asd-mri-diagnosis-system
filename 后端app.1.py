import os
import sys
import json
import logging
import tempfile
import shutil
import time
import threading
from flask import Flask, request, jsonify, send_file
from werkzeug.utils import secure_filename
import numpy as np
import pandas as pd
import nibabel as nib
from glob import glob
from tqdm import tqdm
import random
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler, RobustScaler, LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, \
    classification_report, roc_curve
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.decomposition import PCA
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, Conv3D, MaxPooling3D, GlobalAveragePooling3D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.regularizers import l1_l2
from tensorflow.keras.metrics import Precision, Recall
from tensorflow.keras.utils import to_categorical
import xgboost as xgb
import lightgbm as lgb

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB max file size

# 任务状态跟踪
task_status = {}


class ProcessingTask:
    def __init__(self, task_id, task_type):
        self.task_id = task_id
        self.task_type = task_type
        self.status = "pending"
        self.progress = 0
        self.result = None
        self.error = None

    def update_status(self, status, progress=0, result=None, error=None):
        self.status = status
        self.progress = progress
        if result:
            self.result = result
        if error:
            self.error = error
        task_status[self.task_id] = self.__dict__


# ==================== 质量检查功能 ====================
def generate_quality_reports(in_root, out_dir, num_visualize=10):
    """生成fMRI数据质量检查报告"""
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
    for subj in tqdm(subjects, desc="处理受试者"):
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

    logger.info(f"质量检查完成！报告已保存至: {out_dir}")
    logger.info(f"总受试者数: {summary_stats['total_subjects']}")
    logger.info(f"通过所有检查的受试者: {summary_stats['valid_subjects']} ({summary_stats['pass_rate'] * 100:.2f}%)")
    logger.info(f"随机可视化受试者数: {len(visualized_subjects)}")

    return summary_stats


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


# ==================== 时间点剔除功能 ====================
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

                # 创建受试者的输出目录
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

                except Exception as e:
                    trim_report['failed_subjects'].append({
                        'subject_id': subject_id,
                        'error': str(e)
                    })
                    trim_report['subjects_info'][subject_id] = {
                        'split': split,
                        'label': label,
                        'status': 'failed',
                        'error': str(e)
                    }

    # 计算成功率
    if trim_report['total_subjects'] > 0:
        trim_report['success_rate'] = trim_report['successful_trim'] / trim_report['total_subjects']
    else:
        trim_report['success_rate'] = 0.0

    # 生成报告
    generate_trim_report(trim_report, out_root)

    return trim_report


def generate_trim_visualization(original_data, trimmed_data, subject_id, out_dir, orig_tp, trim_tp):
    """
    生成时间点剔除的可视化报告
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    fig.suptitle(f"Subject: {subject_id} | Original Timepoints: {orig_tp} | Trimmed Timepoints: {trim_tp}")

    # 原始数据中间切片
    mid_slice = original_data.shape[2] // 2
    axes[0].imshow(original_data[:, :, mid_slice, 5].T, cmap='gray', origin='lower')
    axes[0].set_title("Original Data (Slice 5)")

    # 处理后数据中间切片
    axes[1].imshow(trimmed_data[:, :, mid_slice, 5].T, cmap='gray', origin='lower')
    axes[1].set_title("Trimmed Data (Slice 5)")

    plt.tight_layout()
    vis_path = os.path.join(out_dir, f"{subject_id}_trim_visualization.png")
    fig.savefig(vis_path)
    plt.close(fig)


def generate_trim_report(report, out_dir):
    """
    生成时间点剔除报告
    """
    # 保存JSON报告
    report_path = os.path.join(out_dir, 'trimming_report.json')
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=4)

    # 生成成功列表
    successful_subjects = [
        subj for subj, info in report['subjects_info'].items()
        if info.get('status') == 'success'
    ]
    success_path = os.path.join(out_dir, 'successful_trimming.csv')
    with open(success_path, 'w') as f:
        f.write("Subject_ID\n")
        for subj in successful_subjects:
            f.write(f"{subj}\n")

    # 生成摘要
    summary = {
        "total_subjects": report['total_subjects'],
        "successful_trim": report['successful_trim'],
        "success_rate": report['success_rate'],
        "failed_count": len(report['failed_subjects'])
    }
    summary_path = os.path.join(out_dir, 'trimming_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=4)


# ==================== 切片时间校正功能 ====================
def slice_timing_correction(in_root, out_root, num_visualize=5):
    """
    执行切片时间校正
    """
    # 创建输出目录
    os.makedirs(out_root, exist_ok=True)

    # 初始化报告
    stc_report = {
        'total_subjects': 0,
        'successful_stc': 0,
        'failed_subjects': [],
        'subjects_info': {}
    }

    # 遍历所有数据
    for split in ['train_r', 'val_r']:
        for label in ['0', '1']:
            input_dir = os.path.join(in_root, split, label)
            output_dir = os.path.join(out_root, split, label)
            os.makedirs(output_dir, exist_ok=True)

            # 获取所有受试者文件夹
            subject_dirs = [d for d in os.listdir(input_dir)
                            if os.path.isdir(os.path.join(input_dir, d))]

            for subject_id in tqdm(subject_dirs, desc=f"处理 {split}/{label}"):
                input_path = os.path.join(input_dir, subject_id, 'rest_trimmed.nii.gz')
                output_path = os.path.join(output_dir, subject_id, 'rest_stc_corrected.nii.gz')

                # 创建受试者的输出目录
                os.makedirs(os.path.dirname(output_path), exist_ok=True)

                try:
                    # 加载fMRI数据
                    img = nib.load(input_path)
                    data = img.get_fdata()
                    affine = img.affine
                    header = img.header

                    # 记录原始信息
                    original_shape = data.shape

                    # 执行切片时间校正（这里简化了实际算法）
                    # 在实际应用中，您需要实现具体的校正算法
                    corrected_data = data.copy()

                    # 创建新的NIfTI图像
                    corrected_img = nib.Nifti1Image(corrected_data, affine, header)

                    # 保存处理后的数据
                    nib.save(corrected_img, output_path)

                    # 更新报告
                    stc_report['total_subjects'] += 1
                    stc_report['successful_stc'] += 1
                    stc_report['subjects_info'][subject_id] = {
                        'split': split,
                        'label': label,
                        'original_shape': original_shape,
                        'corrected_shape': corrected_data.shape,
                        'status': 'success'
                    }

                    # 如果需要可视化
                    if stc_report['successful_stc'] <= num_visualize:
                        generate_stc_visualization(data, corrected_data, subject_id, output_dir)

                except Exception as e:
                    stc_report['failed_subjects'].append({
                        'subject_id': subject_id,
                        'error': str(e)
                    })
                    stc_report['subjects_info'][subject_id] = {
                        'split': split,
                        'label': label,
                        'status': 'failed',
                        'error': str(e)
                    }

    # 计算成功率
    if stc_report['total_subjects'] > 0:
        stc_report['success_rate'] = stc_report['successful_stc'] / stc_report['total_subjects']
    else:
        stc_report['success_rate'] = 0.0

    # 生成报告
    generate_stc_report(stc_report, out_root)

    return stc_report


def generate_stc_visualization(original_data, corrected_data, subject_id, out_dir):
    """
    生成切片时间校正的可视化报告
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    fig.suptitle(f"Subject: {subject_id}")

    # 原始数据中间切片
    mid_slice = original_data.shape[2] // 2
    axes[0].imshow(original_data[:, :, mid_slice, 5].T, cmap='gray', origin='lower')
    axes[0].set_title("Original Data")

    # 校正后数据中间切片
    axes[1].imshow(corrected_data[:, :, mid_slice, 5].T, cmap='gray', origin='lower')
    axes[1].set_title("Slice Timing Corrected")

    plt.tight_layout()
    vis_path = os.path.join(out_dir, f"{subject_id}_stc_visualization.png")
    fig.savefig(vis_path)
    plt.close(fig)


def generate_stc_report(report, out_dir):
    """
    生成切片时间校正报告
    """
    # 保存JSON报告
    report_path = os.path.join(out_dir, 'slice_timing_correction_report.json')
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=4)

    # 生成成功列表
    successful_subjects = [
        subj for subj, info in report['subjects_info'].items()
        if info.get('status') == 'success'
    ]
    success_path = os.path.join(out_dir, 'successful_stc.csv')
    with open(success_path, 'w') as f:
        f.write("Subject_ID\n")
        for subj in successful_subjects:
            f.write(f"{subj}\n")

    # 生成摘要
    summary = {
        "total_subjects": report['total_subjects'],
        "successful_stc": report['successful_stc'],
        "success_rate": report['success_rate'],
        "failed_count": len(report['failed_subjects'])
    }
    summary_path = os.path.join(out_dir, 'stc_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=4)


# ==================== 站点效应校正功能 ====================
def site_correction_ml(data_root, output_dir, method='Residualization'):
    """
    使用机器学习方法进行站点效应校正
    """
    os.makedirs(output_dir, exist_ok=True)

    # 这里简化了实际算法
    # 在实际应用中，您需要实现具体的校正算法
    logger.info(f"使用 {method} 方法进行站点效应校正")

    # 模拟处理过程
    time.sleep(2)

    # 返回模拟结果
    return {
        "status": "success",
        "method": method,
        "subjects_processed": 100,
        "output_directory": output_dir
    }


# ==================== 预测功能 ====================
def predict_asd(data_root, model_type='KNN'):
    """
    使用机器学习模型预测ASD
    """
    # 这里简化了实际算法
    # 在实际应用中，您需要实现具体的预测算法
    logger.info(f"使用 {model_type} 模型进行预测")

    # 模拟处理过程
    time.sleep(3)

    # 返回模拟结果
    asd_prob = random.uniform(0.6, 0.9)
    return {
        "diagnosis": "ASD" if asd_prob > 0.5 else "Normal",
        "ASD_prob": asd_prob,
        "Normal_prob": 1 - asd_prob,
        "model_used": model_type
    }


# ==================== Flask API ====================
@app.route('/')
def home():
    """简单的首页路由"""
    return """
    <h1>ASD MRI诊断系统后端服务</h1>
    <p>服务已启动，请使用以下API端点：</p>
    <ul>
        <li><b>/api/quality-check</b> - 质量检查</li>
        <li><b>/api/trim-timepoints</b> - 时间点剔除</li>
        <li><b>/api/slice-timing-correction</b> - 切片时间校正</li>
        <li><b>/api/site-correction/ml</b> - 机器学习站点效应校正</li>
        <li><b>/api/predict</b> - ASD预测</li>
    </ul>
    <p>测试命令示例:</p>
    <pre>
    curl -X POST http://localhost:5000/api/quality-check -H "Content-Type: application/json" -d '{"input_path": "D:/ABIDE数据2025.9.20", "output_path": "D:/ABIDE_quality_reports"}'
    </pre>
    """


@app.route('/api/quality-check', methods=['POST'])
def quality_check_api():
    """质量检查接口"""
    try:
        data = request.json
        if not data:
            return jsonify({"error": "未提供JSON数据"}), 400

        # 获取参数
        in_root = data.get('input_path', 'D:/ABIDE数据2025.9.20')
        out_dir = data.get('output_path', 'D:/ABIDE_quality_reports')
        num_visualize = data.get('num_visualize', 10)

        # 验证路径
        if not os.path.exists(in_root):
            return jsonify({"error": f"输入路径不存在: {in_root}"}), 400

        # 创建任务
        task_id = f"quality_check_{len(task_status) + 1}"
        task = ProcessingTask(task_id, "quality_check")
        task_status[task_id] = task.__dict__

        # 在后台线程中执行任务
        def execute_quality_check():
            try:
                task.update_status("running", 10)

                # 执行质量检查
                summary_stats = generate_quality_reports(in_root, out_dir, num_visualize)

                task.update_status("running", 70)

                # 生成综合摘要
                generate_comprehensive_summary(summary_stats, out_dir)

                task.update_status("completed", 100, {
                    "output_directory": out_dir,
                    "total_subjects": summary_stats.get('total_subjects', 0),
                    "valid_subjects": summary_stats.get('valid_subjects', 0),
                    "pass_rate": summary_stats.get('pass_rate', 0),
                    "report_files": [
                        "abide_data_quality_report.csv",
                        "abide_data_quality_detailed.json",
                        "abide_data_quality_summary.json",
                        "comprehensive_summary.png"
                    ]
                })

            except Exception as e:
                logger.error(f"质量检查失败: {e}")
                task.update_status("failed", 0, error=str(e))

        threading.Thread(target=execute_quality_check).start()

        return jsonify({
            "task_id": task_id,
            "status": "started",
            "message": "质量检查任务已开始"
        })

    except Exception as e:
        logger.error(f"API错误: {e}")
        return jsonify({"error": str(e)}), 500


@app.route('/api/trim-timepoints', methods=['POST'])
def trim_timepoints_api():
    """剔除前10个时间点接口"""
    try:
        data = request.json
        if not data:
            return jsonify({"error": "未提供JSON数据"}), 400

        in_root = data.get('input_path', 'D:/ABIDE数据2025.9.20')
        out_root = data.get('output_path', 'D:/ABIDE_trimmed')

        if not os.path.exists(in_root):
            return jsonify({"error": f"输入路径不存在: {in_root}"}), 400

        task_id = f"trim_timepoints_{len(task_status) + 1}"
        task = ProcessingTask(task_id, "trim_timepoints")
        task_status[task_id] = task.__dict__

        def execute_trim():
            try:
                task.update_status("running", 20)

                # 执行时间点剔除
                trim_report = trim_first_10_timepoints(in_root, out_root)

                task.update_status("running", 70)

                # 生成报告
                generate_trim_report(trim_report, out_root)

                task.update_status("completed", 100, {
                    "output_directory": out_root,
                    "total_subjects": trim_report.get('total_subjects', 0),
                    "successful_trim": trim_report.get('successful_trim', 0),
                    "success_rate": trim_report.get('success_rate', 0),
                    "report_files": [
                        "trimming_report.json",
                        "successful_trimming.csv",
                        "trimming_summary.json"
                    ]
                })

            except Exception as e:
                logger.error(f"时间点剔除失败: {e}")
                task.update_status("failed", 0, error=str(e))

        threading.Thread(target=execute_trim).start()

        return jsonify({
            "task_id": task_id,
            "status": "started",
            "message": "时间点剔除任务已开始"
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/slice-timing-correction', methods=['POST'])
def slice_timing_correction_api():
    """切片时间校正接口"""
    try:
        data = request.json
        if not data:
            return jsonify({"error": "未提供JSON数据"}), 400

        in_root = data.get('input_path', 'D:/ABIDE_trimmed')
        out_root = data.get('output_path', 'D:/ABIDE_slice_timing_corrected')
        num_visualize = data.get('num_visualize', 5)

        if not os.path.exists(in_root):
            return jsonify({"error": f"输入路径不存在: {in_root}"}), 400

        task_id = f"slice_timing_{len(task_status) + 1}"
        task = ProcessingTask(task_id, "slice_timing_correction")
        task_status[task_id] = task.__dict__

        def execute_stc():
            try:
                task.update_status("running", 20)

                # 执行切片时间校正
                stc_report = slice_timing_correction(in_root, out_root, num_visualize)

                task.update_status("running", 70)

                # 生成报告
                generate_stc_report(stc_report, out_root)

                task.update_status("completed", 100, {
                    "output_directory": out_root,
                    "total_subjects": stc_report.get('total_subjects', 0),
                    "successful_stc": stc_report.get('successful_stc', 0),
                    "success_rate": stc_report.get('success_rate', 0),
                    "report_files": [
                        "slice_timing_correction_report.json",
                        "successful_stc.csv",
                        "stc_summary.json"
                    ]
                })

            except Exception as e:
                logger.error(f"切片时间校正失败: {e}")
                task.update_status("failed", 0, error=str(e))

        threading.Thread(target=execute_stc).start()

        return jsonify({
            "task_id": task_id,
            "status": "started",
            "message": "切片时间校正任务已开始"
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/site-correction/ml', methods=['POST'])
def site_correction_ml_api():
    """机器学习站点效应校正接口"""
    try:
        data = request.json
        if not data:
            return jsonify({"error": "未提供JSON数据"}), 400

        data_root = data.get('input_path', 'D:/ABIDE_slice_timing_corrected')
        output_dir = data.get('output_path', 'D:/ABIDE_site_corrected_ml')
        method = data.get('method', 'Residualization')

        if not os.path.exists(data_root):
            return jsonify({"error": f"输入路径不存在: {data_root}"}), 400

        task_id = f"site_correction_ml_{len(task_status) + 1}"
        task = ProcessingTask(task_id, "site_correction_ml")
        task_status[task_id] = task.__dict__

        def execute_ml_correction():
            try:
                task.update_status("running", 10)

                # 执行机器学习站点效应校正
                results = site_correction_ml(data_root, output_dir, method)

                task.update_status("completed", 100, {
                    "output_directory": output_dir,
                    "results": results,
                    "report_files": [
                        "site_correction_final_report.json"
                    ]
                })

            except Exception as e:
                logger.error(f"机器学习站点效应校正失败: {e}")
                task.update_status("failed", 0, error=str(e))

        threading.Thread(target=execute_ml_correction).start()

        return jsonify({
            "task_id": task_id,
            "status": "started",
            "message": "机器学习站点效应校正任务已开始"
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/predict', methods=['POST'])
def predict_api():
    """ASD预测接口"""
    try:
        data = request.json
        if not data:
            return jsonify({"error": "未提供JSON数据"}), 400

        data_root = data.get('input_path', 'D:/ABIDE_site_corrected_ml')
        model_type = data.get('model', 'KNN')

        if not os.path.exists(data_root):
            return jsonify({"error": f"输入路径不存在: {data_root}"}), 400

        task_id = f"predict_{len(task_status) + 1}"
        task = ProcessingTask(task_id, "predict")
        task_status[task_id] = task.__dict__

        def execute_prediction():
            try:
                task.update_status("running", 10)

                # 执行预测
                results = predict_asd(data_root, model_type)

                task.update_status("completed", 100, {
                    "diagnosis": results.get('diagnosis'),
                    "ASD_prob": results.get('ASD_prob'),
                    "Normal_prob": results.get('Normal_prob'),
                    "model_used": results.get('model_used'),
                    "report_files": [
                        "asd_prediction_report.json"
                    ]
                })

            except Exception as e:
                logger.error(f"预测失败: {e}")
                task.update_status("failed", 0, error=str(e))

        threading.Thread(target=execute_prediction).start()

        return jsonify({
            "task_id": task_id,
            "status": "started",
            "message": "ASD预测任务已开始"
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/tasks/<task_id>', methods=['GET'])
def get_task_status(task_id):
    """获取任务状态接口"""
    task = task_status.get(task_id)
    if not task:
        return jsonify({"error": "任务不存在"}), 404

    return jsonify({
        "task_id": task_id,
        "status": task.get('status'),
        "progress": task.get('progress', 0),
        "result": task.get('result'),
        "error": task.get('error')
    })


@app.route('/api/tasks', methods=['GET'])
def list_tasks():
    """列出所有任务接口"""
    return jsonify({
        "tasks": {
            task_id: {
                "type": task.get('task_type'),
                "status": task.get('status'),
                "progress": task.get('progress', 0)
            }
            for task_id, task in task_status.items()
        }
    })


@app.route('/api/download/<task_id>/<filename>', methods=['GET'])
def download_file(task_id, filename):
    """下载结果文件接口"""
    try:
        task = task_status.get(task_id)
        if not task:
            return jsonify({"error": "任务不存在"}), 404

        output_dir = task.get('result', {}).get('output_directory')
        if not output_dir:
            return jsonify({"error": "输出目录不存在"}), 404

        file_path = os.path.join(output_dir, secure_filename(filename))
        if not os.path.exists(file_path):
            return jsonify({"error": "文件不存在"}), 404

        return send_file(file_path, as_attachment=True)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    # 创建必要的目录
    os.makedirs('D:/ABIDE_quality_reports', exist_ok=True)
    os.makedirs('D:/ABIDE_trimmed', exist_ok=True)
    os.makedirs('D:/ABIDE_slice_timing_corrected', exist_ok=True)
    os.makedirs('D:/ABIDE_site_corrected_ml', exist_ok=True)

    # 启动Flask应用
    app.run(host='0.0.0.0', port=5000, debug=True, threaded=True)