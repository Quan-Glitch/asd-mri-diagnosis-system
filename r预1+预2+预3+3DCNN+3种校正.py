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

# 深度学习库
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (Conv3D, MaxPooling3D, Flatten, Dense,
                                     Dropout, BatchNormalization, Input,
                                     GlobalAveragePooling3D, concatenate)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.regularizers import l2
from tensorflow.keras.utils import to_categorical

# 传统机器学习库（仅用于比较和特征选择）
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'WenQuanYi Micro Hei']
plt.rcParams['axes.unicode_minus'] = False


def fixed_load_site_information(csv_path, subjects):
    """修复后的站点信息加载函数（基于诊断结果）"""
    print("加载站点信息...")

    # 读取CSV文件（尝试多种编码）
    encodings = ['utf-8', 'gbk', 'gb2312', 'latin1']
    site_df = None

    for encoding in encodings:
        try:
            site_df = pd.read_csv(csv_path, encoding=encoding)
            print(f"成功以 {encoding} 编码读取CSV文件")
            break
        except UnicodeDecodeError:
            continue

    if site_df is None:
        print("无法读取CSV文件")
        return subjects

    # 标准化列名
    site_df.columns = site_df.columns.str.strip().str.upper()
    print(f"CSV文件列名: {list(site_df.columns)}")

    # 确保必要的列存在
    required_columns = ['SUB_ID', 'SITE_ID', 'DX_GROUP']
    if not all(col in site_df.columns for col in required_columns):
        print("CSV文件缺少必要的列")
        return subjects

    # 创建灵活的ID映射
    site_mapping = {}

    for _, row in site_df.iterrows():
        raw_id = str(row['SUB_ID']).strip()

        # 生成多种可能的ID格式
        possible_formats = set()

        # 原始格式
        possible_formats.add(raw_id)

        # 数字处理
        if raw_id.isdigit():
            # 去除前导零
            possible_formats.add(str(int(raw_id)))
            # 各种填充格式
            for length in [5, 6, 7]:
                possible_formats.add(raw_id.zfill(length))

        # 为每种格式存储信息
        for fmt in possible_formats:
            site_mapping[fmt] = {
                'site_id': str(row['SITE_ID']).strip(),
                'dx_group': int(row['DX_GROUP'])
            }

    # 匹配受试者
    matched_count = 0
    for subject in subjects:
        subject_id = subject['subject_id']
        matched = False

        # 尝试多种匹配方式
        for match_method in [
            lambda x: x,  # 直接匹配
            lambda x: x.lstrip('0') if x.isdigit() else x,  # 去除前导零
            lambda x: x.zfill(5) if x.isdigit() else x,  # 填充到5位
            lambda x: x.zfill(6) if x.isdigit() else x,  # 填充到6位
            lambda x: x.zfill(7) if x.isdigit() else x,  # 填充到7位
        ]:
            try:
                test_id = match_method(subject_id)
                if test_id in site_mapping:
                    info = site_mapping[test_id]
                    subject['site_id'] = info['site_id']
                    subject['original_dx_group'] = info['dx_group']
                    matched_count += 1
                    matched = True
                    break
            except:
                continue

        if not matched:
            subject['site_id'] = 'UNKNOWN'
            subject['original_dx_group'] = subject['label']

    print(f"成功匹配 {matched_count}/{len(subjects)} 个受试者")
    return subjects


def load_and_preprocess_3d_data(data_root, csv_path, target_shape=(32, 32, 32)):
    """
    加载3D fMRI数据并进行预处理，返回3D图像数据
    """
    print("加载和预处理3D数据...")

    # 收集所有受试者
    subjects = []
    for split in ['train_r', 'val_r']:
        for label in ['0', '1']:
            subject_dirs = glob(os.path.join(data_root, split, label, '*'))
            for subject_dir in subject_dirs:
                subject_id = os.path.basename(subject_dir)
                nii_path = os.path.join(subject_dir, 'rest_mc.nii.gz')

                if os.path.exists(nii_path):
                    subjects.append({
                        'subject_id': subject_id,
                        'split': split,
                        'label': int(label),
                        'nii_path': nii_path
                    })

    print(f"找到 {len(subjects)} 个受试者")

    # 加载站点信息
    subjects_with_site = fixed_load_site_information(csv_path, subjects)

    # 提取3D图像数据
    X_3d, y, site_ids = [], [], []

    for subject in tqdm(subjects_with_site, desc="加载3D图像"):
        try:
            img = nib.load(subject['nii_path'])
            data = img.get_fdata()

            # 提取50个中间时间点并平均
            n_timepoints = data.shape[3]
            if n_timepoints >= 50:
                mid_start = n_timepoints // 2 - 25
                mid_end = mid_start + 50
                mean_3d = np.mean(data[..., mid_start:mid_end], axis=-1)
            else:
                mean_3d = np.mean(data, axis=-1)

            # 重采样到标准尺寸
            if mean_3d.shape != target_shape:
                zoom_factors = [t / s for t, s in zip(target_shape, mean_3d.shape)]
                mean_3d = zoom(mean_3d, zoom_factors, order=1)

            # 标准化图像
            mean_3d = (mean_3d - np.mean(mean_3d)) / np.std(mean_3d)

            # 添加通道维度
            mean_3d = np.expand_dims(mean_3d, axis=-1)

            X_3d.append(mean_3d)
            y.append(subject['label'])
            site_ids.append(subject['site_id'])

        except Exception as e:
            print(f"处理失败 {subject['subject_id']}: {e}")

    X_3d = np.array(X_3d)
    y = np.array(y)

    print(f"3D图像数据形状: {X_3d.shape}")
    print(f"标签分布: {pd.Series(y).value_counts().to_dict()}")

    return X_3d, y, site_ids, subjects_with_site


def perform_site_effect_correction_3d(X_3d, site_ids, method='standardization'):
    """
    对3D图像数据执行站点效应校正
    """
    print(f"\n执行3D数据站点效应校正 - 方法: {method}")

    if method == 'standardization':
        return site_wise_standardization_3d(X_3d, site_ids)
    elif method == 'residualization':
        return residualize_site_effects_3d(X_3d, site_ids)
    elif method == 'combat':
        return simplified_combat_correction_3d(X_3d, site_ids)
    else:
        return site_wise_standardization_3d(X_3d, site_ids)


def site_wise_standardization_3d(X_3d, site_ids):
    """站点内标准化（3D图像）"""
    corrected_X = np.zeros_like(X_3d)
    unique_sites = list(set(site_ids))

    for site in unique_sites:
        site_indices = [i for i, s in enumerate(site_ids) if s == site]

        if len(site_indices) > 1:
            site_images = X_3d[site_indices]
            # 对每个体素进行标准化
            mean_per_voxel = np.mean(site_images, axis=0)
            std_per_voxel = np.std(site_images, axis=0)
            std_per_voxel[std_per_voxel == 0] = 1  # 避免除零

            corrected_site_images = (site_images - mean_per_voxel) / std_per_voxel
            corrected_X[site_indices] = corrected_site_images
        else:
            corrected_X[site_indices] = X_3d[site_indices]

    return corrected_X


def residualize_site_effects_3d(X_3d, site_ids):
    """残差法去除站点效应（3D图像）"""
    corrected_X = np.zeros_like(X_3d)
    unique_sites = list(set(site_ids))

    # 计算每个站点的均值图像
    site_means = {}
    for site in unique_sites:
        site_indices = [i for i, s in enumerate(site_ids) if s == site]
        if len(site_indices) > 0:
            site_means[site] = np.mean(X_3d[site_indices], axis=0)
        else:
            site_means[site] = np.zeros_like(X_3d[0])

    # 计算全局均值图像
    global_mean = np.mean(X_3d, axis=0)

    # 去除站点效应
    for i, site in enumerate(site_ids):
        if len([j for j, s in enumerate(site_ids) if s == site]) > 1:
            corrected_X[i] = X_3d[i] - site_means[site] + global_mean
        else:
            corrected_X[i] = X_3d[i]

    return corrected_X


def simplified_combat_correction_3d(X_3d, site_ids):
    """简化的ComBat校正（3D图像）"""
    from scipy import stats
    import warnings
    warnings.filterwarnings('ignore')

    n_samples = X_3d.shape[0]
    unique_sites = list(set(site_ids))
    n_sites = len(unique_sites)

    if n_sites < 2:
        print("警告: 站点数量不足，无法进行ComBat校正")
        return X_3d

    corrected_X = np.zeros_like(X_3d)

    # 将3D图像展平为特征向量进行处理
    original_shape = X_3d.shape
    X_flat = X_3d.reshape(n_samples, -1)

    for feature_idx in range(X_flat.shape[1]):
        feature_data = X_flat[:, feature_idx]

        try:
            # 估计站点效应参数
            site_effects = []
            site_variances = []

            for site in unique_sites:
                site_indices = [i for i, s in enumerate(site_ids) if s == site]
                if len(site_indices) > 1:
                    site_data = feature_data[site_indices]
                    site_effects.append(np.mean(site_data))
                    site_variances.append(np.var(site_data))
                else:
                    site_effects.append(0)
                    site_variances.append(1)

            # 经验贝叶斯调整
            grand_mean = np.mean(feature_data)
            grand_var = np.var(feature_data)

            # 调整参数
            adjusted_effects = []
            for effect, variance in zip(site_effects, site_variances):
                if variance > 0:
                    shrinkage_factor = grand_var / (grand_var + variance / n_sites)
                    adjusted_effect = shrinkage_factor * (effect - grand_mean)
                    adjusted_effects.append(adjusted_effect)
                else:
                    adjusted_effects.append(0)

            # 应用校正
            for i, site in enumerate(site_ids):
                site_idx = unique_sites.index(site)
                X_flat[i, feature_idx] = feature_data[i] - adjusted_effects[site_idx]

        except:
            pass  # 保持原值

    # 恢复原始形状
    corrected_X = X_flat.reshape(original_shape)
    return corrected_X


def create_3d_cnn_models(input_shape):
    """创建适合小样本量的3D CNN模型"""
    models = {}

    # 模型1: 简单3D CNN
    model1 = Sequential([
        Input(shape=input_shape),
        Conv3D(8, (3, 3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling3D((2, 2, 2)),

        Conv3D(16, (3, 3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling3D((2, 2, 2)),

        Conv3D(32, (3, 3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        GlobalAveragePooling3D(),

        Dropout(0.5),
        Dense(32, activation='relu', kernel_regularizer=l2(0.001)),
        Dropout(0.3),
        Dense(1, activation='sigmoid')
    ])
    model1.compile(optimizer=Adam(learning_rate=0.001),
                   loss='binary_crossentropy',
                   metrics=['accuracy'])
    models['简单3DCNN'] = model1

    # 模型2: 更深一些的3D CNN
    model2 = Sequential([
        Input(shape=input_shape),
        Conv3D(16, (3, 3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling3D((2, 2, 2)),

        Conv3D(32, (3, 3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling3D((2, 2, 2)),

        Conv3D(64, (3, 3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling3D((2, 2, 2)),

        GlobalAveragePooling3D(),

        Dropout(0.6),
        Dense(64, activation='relu', kernel_regularizer=l2(0.002)),
        Dropout(0.4),
        Dense(32, activation='relu', kernel_regularizer=l2(0.001)),
        Dropout(0.3),
        Dense(1, activation='sigmoid')
    ])
    model2.compile(optimizer=Adam(learning_rate=0.0005),
                   loss='binary_crossentropy',
                   metrics=['accuracy'])
    models['深层3DCNN'] = model2

    # 模型3: 宽而浅的3D CNN
    model3 = Sequential([
        Input(shape=input_shape),
        Conv3D(32, (5, 5, 5), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling3D((2, 2, 2)),

        Conv3D(64, (5, 5, 5), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling3D((2, 2, 2)),

        GlobalAveragePooling3D(),

        Dropout(0.7),
        Dense(128, activation='relu', kernel_regularizer=l2(0.003)),
        Dropout(0.5),
        Dense(1, activation='sigmoid')
    ])
    model3.compile(optimizer=Adam(learning_rate=0.0003),
                   loss='binary_crossentropy',
                   metrics=['accuracy'])
    models['宽3DCNN'] = model3

    # 模型4: 残差连接3D CNN
    def create_residual_3d_cnn(input_shape):
        inputs = Input(shape=input_shape)

        # 第一个卷积块
        x = Conv3D(16, (3, 3, 3), activation='relu', padding='same')(inputs)
        x = BatchNormalization()(x)
        x = MaxPooling3D((2, 2, 2))(x)

        # 第二个卷积块（带残差连接）
        residual = Conv3D(32, (1, 1, 1), padding='same')(x)  # 调整通道数

        x = Conv3D(32, (3, 3, 3), activation='relu', padding='same')(x)
        x = BatchNormalization()(x)
        x = Conv3D(32, (3, 3, 3), activation='relu', padding='same')(x)
        x = BatchNormalization()(x)

        # 添加残差连接
        x = concatenate([x, residual])
        x = MaxPooling3D((2, 2, 2))(x)

        # 全局平均池化
        x = GlobalAveragePooling3D()(x)
        x = Dropout(0.6)(x)
        x = Dense(64, activation='relu', kernel_regularizer=l2(0.002))(x)
        x = Dropout(0.4)(x)
        x = Dense(32, activation='relu', kernel_regularizer=l2(0.001))(x)
        x = Dropout(0.3)(x)
        outputs = Dense(1, activation='sigmoid')(x)

        model = Model(inputs, outputs)
        return model

    model4 = create_residual_3d_cnn(input_shape)
    model4.compile(optimizer=Adam(learning_rate=0.0005),
                   loss='binary_crossentropy',
                   metrics=['accuracy'])
    models['残差3DCNN'] = model4

    return models


def train_and_evaluate_3d_cnn_models(X_train, y_train, X_test, y_test, site_train, site_test):
    """训练和评估3D CNN模型"""
    print("\n训练和评估3D CNN模型...")

    # 创建模型
    input_shape = X_train.shape[1:]  # (32, 32, 32, 1)
    models = create_3d_cnn_models(input_shape)
    results = {}

    # 早停回调
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=15,
        restore_best_weights=True,
        verbose=1
    )

    # 学习率调整
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=8,
        min_lr=1e-6,
        verbose=1
    )

    for name, model in models.items():
        print(f"\n训练 {name}...")
        print(f"模型架构:")
        model.summary()

        try:
            # 训练模型
            history = model.fit(
                X_train, y_train,
                validation_split=0.2,
                epochs=100,
                batch_size=8,  # 小批量适合小样本
                verbose=0,
                callbacks=[early_stopping, reduce_lr],
                class_weight={0: 1.0, 1: len(y_train) / sum(y_train)}  # 处理类别不平衡
            )

            # 预测
            y_pred_proba = model.predict(X_test, verbose=0).flatten()
            y_pred = (y_pred_proba > 0.5).astype(int)

            # 计算指标
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, zero_division=0)
            recall = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            auc = roc_auc_score(y_test, y_pred_proba)

            results[name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'auc_roc': auc,
                'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
                'training_history': {
                    'loss': history.history['loss'],
                    'val_loss': history.history['val_loss'],
                    'accuracy': history.history['accuracy'],
                    'val_accuracy': history.history['val_accuracy']
                }
            }

            print(f"{name} 结果:")
            print(f"  准确率: {accuracy:.4f}")
            print(f"  精确率: {precision:.4f}")
            print(f"  召回率: {recall:.4f}")
            print(f"  F1分数: {f1:.4f}")
            print(f"  AUC-ROC: {auc:.4f}")
            print(f"  训练轮次: {len(history.history['loss'])}")

        except Exception as e:
            print(f"{name} 训练失败: {e}")
            results[name] = {
                'accuracy': 0.5, 'precision': 0, 'recall': 0, 'f1_score': 0, 'auc_roc': 0.5
            }

    return results


def evaluate_site_correction_effectiveness_3d(X_original, X_corrected, site_ids, y, method_name):
    """评估3D数据站点效应校正效果"""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
    from sklearn.preprocessing import LabelEncoder

    print(f"\n评估 {method_name} 校正效果...")

    # 将3D图像展平为特征向量进行评估
    X_original_flat = X_original.reshape(X_original.shape[0], -1)
    X_corrected_flat = X_corrected.reshape(X_corrected.shape[0], -1)

    # 站点可分离性（使用LDA）
    le = LabelEncoder()
    site_encoded = le.fit_transform(site_ids)

    site_separation_original, site_separation_corrected = 0.5, 0.5
    disease_separation_original, disease_separation_corrected = 0.5, 0.5

    if len(set(site_encoded)) > 1:
        try:
            lda_site_original = LDA()
            lda_site_original.fit(X_original_flat, site_encoded)
            site_separation_original = lda_site_original.score(X_original_flat, site_encoded)

            lda_site_corrected = LDA()
            lda_site_corrected.fit(X_corrected_flat, site_encoded)
            site_separation_corrected = lda_site_corrected.score(X_corrected_flat, site_encoded)
        except:
            pass

    # 疾病可分离性
    if len(set(y)) > 1:
        try:
            lda_disease_original = LDA()
            lda_disease_original.fit(X_original_flat, y)
            disease_separation_original = lda_disease_original.score(X_original_flat, y)

            lda_disease_corrected = LDA()
            lda_disease_corrected.fit(X_corrected_flat, y)
            disease_separation_corrected = lda_disease_corrected.score(X_corrected_flat, y)
        except:
            pass

    print(f"站点可分离性 - 原始: {site_separation_original:.4f}, 校正后: {site_separation_corrected:.4f}")
    print(f"疾病可分离性 - 原始: {disease_separation_original:.4f}, 校正后: {disease_separation_corrected:.4f}")

    return {
        'site_separation_original': site_separation_original,
        'site_separation_corrected': site_separation_corrected,
        'disease_separation_original': disease_separation_original,
        'disease_separation_corrected': disease_separation_corrected
    }


def plot_3d_cnn_results(all_results, site_stats, output_dir):
    """绘制3D CNN结果图"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('站点效应校正3D CNN模型评估结果', fontsize=16, y=0.98)

    # 1. 不同校正方法的模型性能比较
    methods = list(all_results.keys())
    model_names = list(all_results[methods[0]]['model_results'].keys())

    # 简单3DCNN性能比较
    cnn_accuracies = [all_results[method]['model_results']['简单3DCNN']['accuracy'] for method in methods]

    bars = axes[0, 0].bar(methods, cnn_accuracies, alpha=0.7,
                          color=['skyblue', 'lightcoral', 'lightgreen'])
    axes[0, 0].set_title('不同校正方法的简单3DCNN性能')
    axes[0, 0].set_ylabel('准确率')
    axes[0, 0].set_ylim(0, 1)
    axes[0, 0].tick_params(axis='x', rotation=45)
    axes[0, 0].grid(True, alpha=0.3)

    # 添加数值标签
    for bar, acc in zip(bars, cnn_accuracies):
        axes[0, 0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                        f'{acc:.3f}', ha='center', va='bottom')

    # 2. 站点效应去除效果
    site_separation_reduction = []
    for method in methods:
        orig = all_results[method]['correction_evaluation']['site_separation_original']
        corr = all_results[method]['correction_evaluation']['site_separation_corrected']
        site_separation_reduction.append(orig - corr)

    axes[0, 1].bar(methods, site_separation_reduction, alpha=0.7,
                   color=['lightblue', 'pink', 'lightyellow'])
    axes[0, 1].set_title('站点效应去除效果（站点可分离性降低）')
    axes[0, 1].set_ylabel('可分离性降低量')
    axes[0, 1].tick_params(axis='x', rotation=45)
    axes[0, 1].grid(True, alpha=0.3)

    # 3. 最佳模型性能雷达图
    best_method = max(all_results.items(),
                      key=lambda x: x[1]['model_results']['简单3DCNN']['accuracy'])[0]
    best_results = all_results[best_method]['model_results']

    metrics = ['准确率', '精确率', '召回率', 'F1分数', 'AUC-ROC']
    values = [best_results['简单3DCNN'][metric] for metric in
              ['accuracy', 'precision', 'recall', 'f1_score', 'auc_roc']]

    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]
    values += values[:1]

    ax_radar = fig.add_subplot(2, 2, 3, polar=True)
    ax_radar.plot(angles, values, 'o-', linewidth=2, label='简单3DCNN')
    ax_radar.fill(angles, values, alpha=0.25)
    ax_radar.set_xticks(angles[:-1])
    ax_radar.set_xticklabels(metrics)
    ax_radar.set_title(f'最佳方法 ({best_method}) - 简单3DCNN性能')
    ax_radar.set_ylim(0, 1)
    ax_radar.grid(True)
    ax_radar.legend()

    # 4. 3D CNN模型比较（最佳校正方法下）
    best_method_results = all_results[best_method]['model_results']
    model_names = list(best_method_results.keys())
    model_accuracies = [best_method_results[name]['accuracy'] for name in model_names]

    axes[1, 0].bar(model_names, model_accuracies, alpha=0.7, color=plt.cm.Set3(np.linspace(0, 1, len(model_names))))
    axes[1, 0].set_title(f'最佳校正方法 ({best_method}) - 模型比较')
    axes[1, 0].set_ylabel('准确率')
    axes[1, 0].set_ylim(0, 1)
    axes[1, 0].tick_params(axis='x', rotation=45)
    axes[1, 0].grid(True, alpha=0.3)

    # 添加数值标签
    for i, (name, acc) in enumerate(zip(model_names, model_accuracies)):
        axes[1, 0].text(i, acc + 0.01, f'{acc:.3f}', ha='center', va='bottom')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '3d_cnn_site_correction_results.png'),
                dpi=150, bbox_inches='tight')
    plt.close()


def convert_to_serializable(obj):
    """将numpy数据类型转换为Python原生类型，以便JSON序列化"""
    if isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_to_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_serializable(item) for item in obj]
    elif isinstance(obj, tuple):
        return tuple(convert_to_serializable(item) for item in obj)
    else:
        return obj


def generate_3d_cnn_final_report(all_results, site_stats, subjects, output_dir):
    """生成3D CNN最终报告"""
    # 确定最佳方法
    best_method = max(all_results.items(),
                      key=lambda x: x[1]['model_results']['简单3DCNN']['accuracy'])[0]
    best_results = all_results[best_method]

    report = {
        '数据集信息': {
            '总受试者数': len(subjects),
            '站点数量': len(site_stats),
            '正常受试者': len([s for s in subjects if s['label'] == 0]),
            'ASD受试者': len([s for s in subjects if s['label'] == 1]),
            '图像尺寸': '32x32x32'
        },
        '最佳校正方法': best_method,
        '最佳方法性能': best_results['model_results']['简单3DCNN'],
        '所有方法比较': {
            method: {
                '校正效果': {
                    '站点可分离性降低': results['correction_evaluation']['site_separation_original'] -
                                results['correction_evaluation']['site_separation_corrected'],
                    '疾病可分离性提升': results['correction_evaluation']['disease_separation_corrected'] -
                                results['correction_evaluation']['disease_separation_original']
                },
                '最佳模型性能': max(results['model_results'].items(),
                              key=lambda x: x[1]['f1_score'])
            } for method, results in all_results.items()
        },
        '站点分布': site_stats
    }

    # 转换为可序列化格式
    report_serializable = convert_to_serializable(report)

    # 保存报告
    with open(os.path.join(output_dir, '3d_cnn_site_correction_final_report.json'), 'w', encoding='utf-8') as f:
        json.dump(report_serializable, f, indent=4, ensure_ascii=False)

    # 打印总结
    print(f"\n{'=' * 60}")
    print("3D CNN站点效应校正分析完成！")
    print(f"{'=' * 60}")
    print(f"最佳校正方法: {best_method}")
    print(f"简单3DCNN测试集准确率: {best_results['model_results']['简单3DCNN']['accuracy']:.4f}")
    print(f"简单3DCNN F1分数: {best_results['model_results']['简单3DCNN']['f1_score']:.4f}")
    print(f"简单3DCNN AUC-ROC: {best_results['model_results']['简单3DCNN']['auc_roc']:.4f}")

    print(f"\n所有方法性能排名 (按简单3DCNN准确率):")
    ranked_methods = sorted(all_results.items(),
                            key=lambda x: x[1]['model_results']['简单3DCNN']['accuracy'], reverse=True)
    for i, (method, results) in enumerate(ranked_methods, 1):
        acc = results['model_results']['简单3DCNN']['accuracy']
        f1 = results['model_results']['简单3DCNN']['f1_score']
        print(f"{i}. {method}: 准确率={acc:.4f}, F1分数={f1:.4f}")

    print(f"\n详细报告已保存至: {output_dir}")


def main():
    """主函数"""
    # 配置路径
    data_root = "D:\\ABIDE_motion_corrected"
    csv_path = "D:\\ASD原.csv"
    output_dir = "D:\\ABIDE_3d_cnn_site_corrected"
    os.makedirs(output_dir, exist_ok=True)

    print("开始3D CNN站点效应校正分析")
    print("=" * 60)

    # 设置随机种子
    np.random.seed(42)
    tf.random.set_seed(42)

    # 1. 加载和预处理3D数据
    X_3d, y, site_ids, subjects = load_and_preprocess_3d_data(data_root, csv_path)

    # 2. 分析站点分布
    unique_sites = list(set(site_ids))
    site_stats = {}
    for site in unique_sites:
        site_indices = [i for i, s in enumerate(site_ids) if s == site]
        site_labels = y[site_indices]
        site_stats[site] = {
            'count': len(site_indices),
            'normal_count': int(np.sum(site_labels == 0)),
            'asd_count': int(np.sum(site_labels == 1)),
            'asd_ratio': float(np.sum(site_labels == 1) / len(site_indices)) if len(site_indices) > 0 else 0.0
        }

    print(f"\n站点分布统计:")
    for site, stats in site_stats.items():
        print(f"{site}: {stats['count']}个受试者 (正常: {stats['normal_count']}, ASD: {stats['asd_count']})")

    # 3. 划分训练集和测试集（按站点分层）
    train_indices, test_indices = [], []
    for site in unique_sites:
        site_indices = [i for i, s in enumerate(site_ids) if s == site]
        if len(site_indices) > 1:
            site_labels = y[site_indices]
            try:
                site_train_idx, site_test_idx = train_test_split(
                    site_indices, test_size=0.2, stratify=site_labels, random_state=42
                )
                train_indices.extend(site_train_idx)
                test_indices.extend(site_test_idx)
            except:
                # 如果分层划分失败，使用简单划分
                split_point = int(len(site_indices) * 0.8)
                train_indices.extend(site_indices[:split_point])
                test_indices.extend(site_indices[split_point:])
        else:
            train_indices.extend(site_indices)

    X_train, X_test = X_3d[train_indices], X_3d[test_indices]
    y_train, y_test = y[train_indices], y[test_indices]
    site_train, site_test = [site_ids[i] for i in train_indices], [site_ids[i] for i in test_indices]

    print(f"\n数据划分:")
    print(f"训练集: {X_train.shape[0]} 个样本, {len(set(site_train))} 个站点")
    print(f"测试集: {X_test.shape[0]} 个样本, {len(set(site_test))} 个站点")
    print(f"3D图像尺寸: {X_train.shape[1:]}")

    # 4. 比较不同站点效应校正方法
    correction_methods = ['standardization', 'residualization', 'combat']
    all_results = {}

    for method in correction_methods:
        print(f"\n{'=' * 50}")
        print(f"测试 {method} 校正方法")
        print(f"{'=' * 50}")

        # 应用站点效应校正
        X_corrected = perform_site_effect_correction_3d(X_3d, site_ids, method)
        X_train_corr = X_corrected[train_indices]
        X_test_corr = X_corrected[test_indices]

        # 评估校正效果
        correction_eval = evaluate_site_correction_effectiveness_3d(
            X_train, X_train_corr, site_train, y_train, method
        )

        # 训练和评估3D CNN模型
        model_results = train_and_evaluate_3d_cnn_models(
            X_train_corr, y_train, X_test_corr, y_test, site_train, site_test
        )

        all_results[method] = {
            'correction_evaluation': correction_eval,
            'model_results': model_results
        }

    # 5. 绘制综合结果
    plot_3d_cnn_results(all_results, site_stats, output_dir)

    # 6. 生成总结报告
    generate_3d_cnn_final_report(all_results, site_stats, subjects, output_dir)

    return all_results


if __name__ == "__main__":
    results = main()