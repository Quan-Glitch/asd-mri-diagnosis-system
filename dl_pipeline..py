import os
import numpy as np
import pandas as pd
import nibabel as nib
from glob import glob
from tqdm import tqdm
from scipy.ndimage import zoom
import matplotlib.pyplot as plt
import seaborn as sns
import json
import warnings

warnings.filterwarnings('ignore')

# 深度学习框架
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (Conv3D, MaxPooling3D, BatchNormalization,
                                     Dropout, Dense, GlobalAveragePooling3D)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (EarlyStopping, ReduceLROnPlateau,
                                        ModelCheckpoint, CSVLogger)
from tensorflow.keras.regularizers import l1_l2
from tensorflow.keras.metrics import Precision, Recall

# 机器学习库
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder, StandardScaler

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'WenQuanYi Micro Hei']
plt.rcParams['axes.unicode_minus'] = False


def debug_id_formats(data_root, csv_path):
    """
    深度调试ID格式不匹配问题
    """
    print("=" * 60)
    print("深度调试ID格式匹配问题")
    print("=" * 60)

    # 1. 收集数据文件夹中的所有受试者ID
    print("收集数据文件夹中的受试者ID...")
    data_subjects = []
    subject_details = []

    for split in ['train_r', 'val_r']:
        for label in ['0', '1']:
            subject_dirs = glob(os.path.join(data_root, split, label, '*'))
            for subject_dir in subject_dirs:
                subject_id = os.path.basename(subject_dir)
                data_subjects.append(subject_id)
                subject_details.append({
                    'id': subject_id,
                    'split': split,
                    'label': label,
                    'path': subject_dir
                })

    print(f"数据文件夹中找到 {len(data_subjects)} 个受试者")
    print("数据文件夹ID示例（前15个）:")
    for i, sub_id in enumerate(data_subjects[:15]):
        print(f"  {i + 1:2d}. '{sub_id}' (长度: {len(sub_id)})")

    # 2. 读取CSV文件中的受试者ID
    print("\n读取CSV文件中的受试者ID...")
    csv_subjects = []
    encodings = ['utf-8', 'gbk', 'gb2312', 'latin1', 'utf-8-sig', 'ansi']
    site_df = None

    for encoding in encodings:
        try:
            site_df = pd.read_csv(csv_path, encoding=encoding)
            print(f"成功以 {encoding} 编码读取CSV文件")
            break
        except Exception as e:
            continue

    if site_df is None:
        print("无法读取CSV文件")
        return data_subjects, [], []

    # 标准化列名
    site_df.columns = site_df.columns.str.strip().str.upper()
    print(f"CSV文件列名: {site_df.columns.tolist()}")

    # 查找ID列
    id_col = None
    possible_id_cols = ['SUB_ID', 'SUBID', 'ID', 'SUBJECT_ID', 'subject_id']

    for col in possible_id_cols:
        if col in site_df.columns:
            id_col = col
            break
        # 不区分大小写匹配
        col_upper = col.upper()
        for actual_col in site_df.columns:
            if actual_col.upper() == col_upper:
                id_col = actual_col
                break
        if id_col:
            break

    if not id_col:
        print("未找到ID列，尝试所有列...")
        # 尝试所有可能是ID的列
        for col in site_df.columns:
            sample_values = site_df[col].dropna().head(10)
            # 检查是否可能是ID（数字或数字字符串）
            if all(str(val).strip().isdigit() for val in sample_values if pd.notna(val)):
                id_col = col
                print(f"推测ID列为: {col}")
                break

    if not id_col:
        print("无法确定ID列")
        return data_subjects, [], []

    print(f"使用ID列: {id_col}")
    csv_ids = site_df[id_col].astype(str).str.strip().dropna().unique().tolist()
    csv_subjects = list(set(csv_ids))

    print(f"CSV文件中找到 {len(csv_subjects)} 个唯一受试者ID")
    print("CSV文件ID示例（前15个）:")
    for i, sub_id in enumerate(csv_subjects[:15]):
        print(f"  {i + 1:2d}. '{sub_id}' (长度: {len(sub_id)})")

    # 3. 分析ID格式差异
    print("\n分析ID格式差异...")
    data_id_lengths = [len(id) for id in data_subjects]
    csv_id_lengths = [len(id) for id in csv_subjects]

    print(f"数据文件夹ID长度分布: {pd.Series(data_id_lengths).value_counts().to_dict()}")
    print(f"CSV文件ID长度分布: {pd.Series(csv_id_lengths).value_counts().to_dict()}")

    # 4. 尝试多种匹配策略
    print("\n尝试多种匹配策略...")
    matching_results = []

    # 策略1: 直接匹配
    direct_matches = set(data_subjects) & set(csv_subjects)
    matching_results.append(("直接匹配", len(direct_matches)))
    print(f"直接匹配: {len(direct_matches)} 个匹配")

    # 策略2: 去除前导零匹配
    data_no_zero = [id.lstrip('0') for id in data_subjects if id.isdigit()]
    csv_no_zero = [id.lstrip('0') for id in csv_subjects if id.isdigit()]
    zero_matches = set(data_no_zero) & set(csv_no_zero)
    matching_results.append(("去除前导零", len(zero_matches)))
    print(f"去除前导零匹配: {len(zero_matches)} 个匹配")

    # 策略3: 填充到相同长度匹配
    max_len = max(max(data_id_lengths), max(csv_id_lengths))
    data_padded = [id.zfill(max_len) for id in data_subjects if id.isdigit()]
    csv_padded = [id.zfill(max_len) for id in csv_subjects if id.isdigit()]
    padded_matches = set(data_padded) & set(csv_padded)
    matching_results.append(("填充匹配", len(padded_matches)))
    print(f"填充匹配: {len(padded_matches)} 个匹配")

    # 策略4: 部分匹配（前N个字符）
    partial_matches = 0
    for n in [3, 4, 5, 6]:
        data_partial = [id[:n] for id in data_subjects if len(id) >= n]
        csv_partial = [id[:n] for id in csv_subjects if len(id) >= n]
        partial_match = len(set(data_partial) & set(csv_partial))
        matching_results.append((f"前{n}字符匹配", partial_match))
        print(f"前{n}字符匹配: {partial_match} 个匹配")
        if partial_match > 0:
            partial_matches = max(partial_matches, partial_match)

    # 策略5: 转换为整数匹配
    data_ints = []
    csv_ints = []
    for id in data_subjects:
        if id.isdigit():
            try:
                data_ints.append(int(id))
            except:
                pass
    for id in csv_subjects:
        if id.isdigit():
            try:
                csv_ints.append(int(id))
            except:
                pass
    int_matches = len(set(data_ints) & set(csv_ints))
    matching_results.append(("整数匹配", int_matches))
    print(f"整数匹配: {int_matches} 个匹配")

    # 找出最佳匹配策略
    best_strategy = max(matching_results, key=lambda x: x[1])
    print(f"\n最佳匹配策略: {best_strategy[0]} ({best_strategy[1]} 个匹配)")

    return data_subjects, csv_subjects, matching_results


def create_flexible_id_mapping(csv_path, best_strategy):
    """
    创建灵活的ID映射基于最佳匹配策略
    """
    print(f"\n创建基于'{best_strategy[0]}'的ID映射...")

    # 读取CSV文件
    encodings = ['utf-8', 'gbk', 'gb2312', 'latin1', 'utf-8-sig']
    site_df = None

    for encoding in encodings:
        try:
            site_df = pd.read_csv(csv_path, encoding=encoding)
            break
        except:
            continue

    if site_df is None:
        return {}

    # 标准化列名
    site_df.columns = site_df.columns.str.strip().str.upper()

    # 查找必要的列
    id_col, site_col, dx_col = None, None, None
    for col in site_df.columns:
        col_upper = col.upper()
        if 'SUB' in col_upper and 'ID' in col_upper:
            id_col = col
        elif 'SITE' in col_upper:
            site_col = col
        elif 'DX' in col_upper or 'GROUP' in col_upper:
            dx_col = col

    if not all([id_col, site_col, dx_col]):
        print("缺少必要列")
        return {}

    # 创建ID映射
    id_mapping = {}

    for _, row in site_df.iterrows():
        csv_id = str(row[id_col]).strip()
        site_id = str(row[site_col]).strip()
        dx_group = int(row[dx_col]) if pd.notna(row[dx_col]) else 1

        # 根据最佳策略生成映射键
        mapping_key = csv_id

        if best_strategy[0] == "去除前导零" and csv_id.isdigit():
            mapping_key = csv_id.lstrip('0')
        elif best_strategy[0] == "填充匹配" and csv_id.isdigit():
            mapping_key = csv_id.zfill(6)  # 假设填充到6位
        elif best_strategy[0].startswith("前") and csv_id.isdigit():
            n = int(best_strategy[0][1])  # 提取数字
            mapping_key = csv_id[:min(n, len(csv_id))]
        elif best_strategy[0] == "整数匹配" and csv_id.isdigit():
            mapping_key = str(int(csv_id))

        id_mapping[mapping_key] = {
            'site_id': site_id,
            'dx_group': dx_group,
            'original_id': csv_id
        }

    print(f"创建了 {len(id_mapping)} 个ID映射")
    return id_mapping


def load_and_preprocess_with_flexible_matching(data_root, csv_path, target_shape=(64, 64, 64)):
    """
    使用灵活匹配加载和预处理数据
    """
    print("\n加载和预处理数据（使用灵活匹配）...")

    # 1. 调试ID格式
    data_subjects, csv_subjects, matching_results = debug_id_formats(data_root, csv_path)

    if not matching_results:
        print("无法进行ID匹配调试")
        return None, None, None, None

    # 2. 使用最佳匹配策略创建ID映射
    best_strategy = max(matching_results, key=lambda x: x[1])
    id_mapping = create_flexible_id_mapping(csv_path, best_strategy)

    if not id_mapping:
        print("无法创建ID映射")
        return None, None, None, None

    # 3. 收集所有受试者
    subjects = []
    for split in ['train_r', 'val_r']:
        for label in ['0', '1']:
            subject_dirs = glob(os.path.join(data_root, split, label, '*'))
            for subject_dir in subject_dirs:
                subject_id = os.path.basename(subject_dir)
                nii_path = os.path.join(subject_dir, 'rest_stc.nii.gz')

                if os.path.exists(nii_path):
                    subjects.append({
                        'subject_id': subject_id,
                        'split': split,
                        'label': int(label),
                        'nii_path': nii_path,
                        'site_id': 'UNKNOWN'  # 初始值
                    })

    print(f"找到 {len(subjects)} 个受试者")

    # 4. 应用ID匹配
    matched_count = 0
    for subject in subjects:
        data_id = subject['subject_id']
        matched = False

        # 尝试多种格式匹配
        test_ids = [data_id]

        if data_id.isdigit():
            # 生成多种可能的格式
            test_ids.extend([
                data_id.lstrip('0'),  # 去除前导零
                data_id.zfill(5),  # 填充到5位
                data_id.zfill(6),  # 填充到6位
                data_id.zfill(7),  # 填充到7位
                str(int(data_id)),  # 转换为整数再转回字符串
                data_id[:5] if len(data_id) >= 5 else data_id,  # 前5字符
                data_id[:4] if len(data_id) >= 4 else data_id,  # 前4字符
            ])

        for test_id in test_ids:
            if test_id in id_mapping:
                info = id_mapping[test_id]
                subject['site_id'] = info['site_id']
                subject['original_dx_group'] = info['dx_group']
                matched_count += 1
                matched = True
                break

        if not matched:
            subject['site_id'] = 'UNKNOWN'
            subject['original_dx_group'] = subject['label']

    print(f"成功匹配 {matched_count}/{len(subjects)} 个受试者")

    # 5. 提取图像数据
    image_data = []
    labels = []
    site_ids = []

    for subject in tqdm(subjects, desc="处理图像数据"):
        try:
            # 加载NIfTI文件
            img = nib.load(subject['nii_path'])
            data = img.get_fdata()

            # 提取时间序列并平均
            n_timepoints = data.shape[3]
            if n_timepoints >= 50:
                mid_start = n_timepoints // 2 - 25
                mid_end = mid_start + 50
                mean_3d = np.mean(data[..., mid_start:mid_end], axis=-1)
            else:
                mean_3d = np.mean(data, axis=-1)

            # 重采样到目标尺寸
            if mean_3d.shape != target_shape:
                zoom_factors = [t / s for t, s in zip(target_shape, mean_3d.shape)]
                mean_3d = zoom(mean_3d, zoom_factors, order=1)

            # 稳健归一化
            p5, p95 = np.percentile(mean_3d, [5, 95])
            if p95 - p5 > 1e-8:
                mean_3d = (mean_3d - p5) / (p95 - p5)
                mean_3d = np.clip(mean_3d, 0, 1)
            else:
                mean_3d = np.zeros_like(mean_3d)

            image_data.append(mean_3d)
            labels.append(subject['label'])
            site_ids.append(subject['site_id'])

        except Exception as e:
            print(f"处理失败 {subject['subject_id']}: {e}")

    # 转换为NumPy数组
    image_data = np.array(image_data)
    labels = np.array(labels)
    site_ids = np.array(site_ids)

    # 添加通道维度
    image_data = image_data[..., np.newaxis]

    print(f"图像数据形状: {image_data.shape}")
    print(f"标签分布: {pd.Series(labels).value_counts().to_dict()}")
    print(f"站点分布: {pd.Series(site_ids).value_counts().to_dict()}")

    return image_data, labels, site_ids, subjects


def create_simple_3d_cnn(input_shape=(64, 64, 64, 1)):
    """
    创建简单的3D CNN模型
    """
    model = Sequential([
        Conv3D(8, 3, activation='relu', padding='same', input_shape=input_shape,
               kernel_regularizer=l1_l2(l1=0.01, l2=0.01)),
        BatchNormalization(),
        MaxPooling3D(2),
        Dropout(0.3),

        Conv3D(16, 3, activation='relu', padding='same',
               kernel_regularizer=l1_l2(l1=0.01, l2=0.01)),
        BatchNormalization(),
        MaxPooling3D(2),
        Dropout(0.4),

        Conv3D(32, 3, activation='relu', padding='same',
               kernel_regularizer=l1_l2(l1=0.005, l2=0.005)),
        BatchNormalization(),
        GlobalAveragePooling3D(),
        Dropout(0.5),

        Dense(16, activation='relu', kernel_regularizer=l1_l2(l1=0.005, l2=0.005)),
        Dropout(0.4),

        Dense(1, activation='sigmoid')
    ])

    return model


def train_and_evaluate_model(X_train, y_train, X_val, y_val, epochs=10):
    """
    训练和评估模型
    """
    # 创建模型
    model = create_simple_3d_cnn(input_shape=X_train.shape[1:])

    # 编译模型
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy', Precision(name='precision'), Recall(name='recall')]
    )

    # 训练模型
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=8,
        verbose=1,
        shuffle=True
    )

    # 评估模型
    y_pred = model.predict(X_val, verbose=0)
    y_pred_binary = (y_pred > 0.5).astype(int).flatten()

    accuracy = accuracy_score(y_val, y_pred_binary)
    precision = precision_score(y_val, y_pred_binary, zero_division=0)
    recall = recall_score(y_val, y_pred_binary, zero_division=0)
    f1 = f1_score(y_val, y_pred_binary, zero_division=0)

    try:
        auc = roc_auc_score(y_val, y_pred)
    except:
        auc = 0.5

    results = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'auc_roc': auc
    }

    return model, results, history


def apply_site_correction_methods(X, site_ids, method='standardization'):
    """
    应用站点效应校正方法
    """
    if len(np.unique(site_ids)) <= 1:
        print(f"站点信息不足，跳过{method}校正")
        return X

    print(f"应用{method}站点效应校正...")

    if method == 'standardization':
        # 站点内标准化
        unique_sites = np.unique(site_ids)
        corrected_X = np.zeros_like(X)

        for site in unique_sites:
            site_indices = np.where(site_ids == site)[0]
            if len(site_indices) > 1:
                site_data = X[site_indices]

                # 站点内Z-score标准化
                site_mean = np.mean(site_data, axis=0)
                site_std = np.std(site_data, axis=0)
                site_std = np.maximum(site_std, 1e-8)

                normalized = (site_data - site_mean) / site_std
                corrected_X[site_indices] = normalized
            else:
                corrected_X[site_indices] = X[site_indices]

        return corrected_X

    elif method == 'residualization':
        # 残差化校正
        le = LabelEncoder()
        site_encoded = le.fit_transform(site_ids)
        unique_sites = np.unique(site_encoded)

        # 重塑为2D进行残差化
        original_shape = X.shape
        flattened = X.reshape(len(X), -1)
        corrected_flattened = np.zeros_like(flattened)

        # 对每个特征进行残差化
        for feature_idx in range(flattened.shape[1]):
            feature_data = flattened[:, feature_idx]

            # 创建站点哑变量
            site_dummies = np.zeros((len(feature_data), len(unique_sites)))
            for i, site_code in enumerate(site_encoded):
                site_dummies[i, site_code] = 1

            # 线性回归去除站点效应
            try:
                from sklearn.linear_model import LinearRegression
                model = LinearRegression()
                model.fit(site_dummies, feature_data)
                predictions = model.predict(site_dummies)
                residuals = feature_data - predictions
                corrected_flattened[:, feature_idx] = residuals
            except:
                corrected_flattened[:, feature_idx] = feature_data

        # 重构为原始形状
        corrected_X = corrected_flattened.reshape(original_shape)
        return corrected_X

    elif method == 'combat':
        # 简化版ComBat校正
        le = LabelEncoder()
        site_encoded = le.fit_transform(site_ids)
        unique_sites = np.unique(site_encoded)

        if len(unique_sites) < 2:
            return X

        # 重塑为2D进行ComBat校正
        original_shape = X.shape
        flattened = X.reshape(len(X), -1)
        corrected_flattened = np.zeros_like(flattened)

        # 对每个特征应用ComBat
        for feature_idx in range(flattened.shape[1]):
            feature_data = flattened[:, feature_idx]

            try:
                # 步骤1: 标准化特征
                feature_mean = np.mean(feature_data)
                feature_std = np.std(feature_data)
                if feature_std > 1e-8:
                    standardized = (feature_data - feature_mean) / feature_std
                else:
                    standardized = feature_data - feature_mean

                # 步骤2: 估计站点参数
                site_means = []
                site_vars = []

                for site_code in unique_sites:
                    site_indices = np.where(site_encoded == site_code)[0]
                    if len(site_indices) > 1:
                        site_data = standardized[site_indices]
                        site_means.append(np.mean(site_data))
                        site_vars.append(np.var(site_data))
                    else:
                        site_means.append(0)
                        site_vars.append(1)

                # 步骤3: 经验贝叶斯调整
                grand_mean = np.mean(standardized)
                grand_var = np.var(standardized)

                # 调整站点效应
                adjusted_data = standardized.copy()
                for site_code in unique_sites:
                    site_indices = np.where(site_encoded == site_code)[0]
                    if len(site_indices) > 0:
                        # 计算调整因子
                        site_mean = site_means[site_code]
                        site_var = site_vars[site_code]

                        if site_var > 0:
                            # 经验贝叶斯调整
                            shrinkage = grand_var / (grand_var + site_var / len(unique_sites))
                            adjustment = shrinkage * (site_mean - grand_mean)

                            # 应用调整
                            adjusted_data[site_indices] = standardized[site_indices] - adjustment

                # 步骤4: 反标准化
                if feature_std > 1e-8:
                    corrected_feature = adjusted_data * feature_std + feature_mean
                else:
                    corrected_feature = adjusted_data + feature_mean

                corrected_flattened[:, feature_idx] = corrected_feature

            except:
                corrected_flattened[:, feature_idx] = flattened[:, feature_idx]

        # 重构为原始形状
        corrected_X = corrected_flattened.reshape(original_shape)
        return corrected_X

    else:
        return X


def main_fixed_matching():
    """
    主函数：修复ID匹配问题
    """
    # 配置路径
    data_root = "D:\\ABIDE_slice_timing_corrected1"
    csv_path = "D:\\ASD原.csv"
    output_dir = "D:\\ABIDE_fixed_matching"
    os.makedirs(output_dir, exist_ok=True)

    print("开始修复ID匹配问题...")
    print("=" * 60)

    # 1. 使用灵活匹配加载数据
    image_data, labels, site_ids, subjects = load_and_preprocess_with_flexible_matching(data_root, csv_path)

    if image_data is None:
        print("数据加载失败，退出程序")
        return None, None, None

    # 2. 划分训练集和验证集
    # 使用站点分层划分（如果站点信息可用）
    unique_sites = np.unique(site_ids)
    train_indices, val_indices = [], []

    for site in unique_sites:
        site_indices = np.where(site_ids == site)[0]
        site_labels = labels[site_indices]

        if len(site_indices) > 1:
            site_train_idx, site_val_idx = train_test_split(
                site_indices, test_size=0.2, stratify=site_labels, random_state=42
            )
            train_indices.extend(site_train_idx)
            val_indices.extend(site_val_idx)
        else:
            train_indices.extend(site_indices)

    X_original_train = image_data[train_indices]
    y_train = labels[train_indices]
    site_train = site_ids[train_indices]

    X_original_val = image_data[val_indices]
    y_val = labels[val_indices]
    site_val = site_ids[val_indices]

    print(f"训练集: {X_original_train.shape[0]} 样本")
    print(f"验证集: {X_original_val.shape[0]} 样本")

    # 3. 比较三种站点效应校正方法
    correction_methods = ['standardization', 'residualization', 'combat']
    all_results = {}

    for method in correction_methods:
        print(f"\n=== 测试 {method} 校正方法 ===")

        # 应用站点效应校正
        X_corrected_train = apply_site_correction_methods(X_original_train, site_train, method)
        X_corrected_val = apply_site_correction_methods(X_original_val, site_val, method)

        # 训练和评估模型
        model, results, history = train_and_evaluate_model(X_corrected_train, y_train, X_corrected_val, y_val,
                                                           epochs=10)

        all_results[method] = results

        print(f"{method} 校正结果:")
        print(f"  准确率: {results['accuracy']:.4f}")
        print(f"  F1分数: {results['f1_score']:.4f}")
        print(f"  AUC-ROC: {results['auc_roc']:.4f}")

    # 4. 无校正基准模型
    print(f"\n=== 无校正基准模型 ===")
    baseline_model, baseline_results, baseline_history = train_and_evaluate_model(X_original_train, y_train,
                                                                                  X_original_val, y_val, epochs=10)
    all_results['无校正'] = baseline_results

    print(f"无校正基准结果:")
    print(f"  准确率: {baseline_results['accuracy']:.4f}")
    print(f"  F1分数: {baseline_results['f1_score']:.4f}")
    print(f"  AUC-ROC: {baseline_results['auc_roc']:.4f}")

    # 5. 生成比较报告
    generate_comparison_report(all_results, output_dir)

    return all_results, site_ids


def generate_comparison_report(results, output_dir):
    """
    生成比较报告
    """
    print("\n生成比较报告...")

    # 找出最佳方法
    best_method = max(results.items(), key=lambda x: x[1]['accuracy'])

    report = {
        'comparison_date': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
        'results': results,
        'best_method': {
            'name': best_method[0],
            'accuracy': float(best_method[1]['accuracy']),
            'f1_score': float(best_method[1]['f1_score']),
            'auc_roc': float(best_method[1]['auc_roc'])
        },
        'recommendations': []
    }

    # 基于结果生成建议
    if best_method[1]['accuracy'] < 0.6:
        report['recommendations'].append("模型性能不佳，建议检查数据质量和预处理步骤")
    elif best_method[1]['accuracy'] < 0.7:
        report['recommendations'].append("模型性能中等，建议尝试更复杂的架构或数据增强")
    else:
        report['recommendations'].append("模型性能良好，可以考虑超参数微调")

    # 保存报告
    with open(os.path.join(output_dir, 'site_correction_comparison.json'), 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=4, ensure_ascii=False)

    # 绘制比较图
    methods = list(results.keys())
    metrics = ['accuracy', 'f1_score', 'auc_roc']
    metric_names = ['准确率', 'F1分数', 'AUC-ROC']

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle('站点效应校正方法比较', fontsize=16, y=0.95)

    for i, (metric, name) in enumerate(zip(metrics, metric_names)):
        values = [results[method][metric] for method in methods]
        bars = axes[i].bar(methods, values, alpha=0.7,
                           color=['skyblue', 'lightcoral', 'lightgreen', 'gold'])
        axes[i].set_title(name)
        axes[i].set_ylabel(name)
        axes[i].set_ylim(0, 1)
        axes[i].tick_params(axis='x', rotation=45)
        axes[i].grid(True, alpha=0.3)

        # 添加数值标签
        for bar, value in zip(bars, values):
            axes[i].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                         f'{value:.3f}', ha='center', va='bottom')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'site_correction_comparison.png'),
                dpi=150, bbox_inches='tight')
    plt.close()

    # 打印总结
    print(f"\n{'=' * 60}")
    print("站点效应校正方法比较完成！")
    print(f"{'=' * 60}")
    print(f"最佳方法: {best_method[0]}")
    print(f"最佳准确率: {best_method[1]['accuracy']:.4f}")
    print(f"最佳F1分数: {best_method[1]['f1_score']:.4f}")
    print(f"最佳AUC-ROC: {best_method[1]['auc_roc']:.4f}")
    print(f"详细报告已保存至: {output_dir}")


if __name__ == "__main__":
    # TensorFlow配置
    tf.config.optimizer.set_jit(True)

    # GPU配置
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:
            print(e)

    results, site_ids = main_fixed_matching()