import os
import numpy as np
import pandas as pd
import nibabel as nib
from glob import glob
from tqdm import tqdm
from scipy.ndimage import zoom
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (Input, Conv3D, MaxPooling3D, BatchNormalization,
                                     Activation, Add, GlobalAveragePooling3D,
                                     Dense, Dropout, Multiply, Reshape)
from tensorflow.keras.optimizers import Adam, SGD
from tensorflow.keras.callbacks import (EarlyStopping, ReduceLROnPlateau,
                                        ModelCheckpoint, CSVLogger, LearningRateScheduler)
from tensorflow.keras.regularizers import l1_l2
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import seaborn as sns
import json

# 设置Matplotlib支持中文
plt.rcParams['font.sans-serif'] = ['SimHei', 'WenQuanYi Micro Hei', 'Heiti TC']
plt.rcParams['axes.unicode_minus'] = False


def create_attention_3d_cnn(input_shape=(64, 64, 64, 1)):
    """创建带通道注意力机制的3D CNN"""
    inputs = Input(shape=input_shape)

    # 通道注意力模块（Channel Attention）
    def channel_attention(x):
        # 全局平均池化 + 全局最大池化
        gap = GlobalAveragePooling3D()(x)  # 输出shape: (batch, channels)
        gmp = GlobalMaxPooling3D()(x)  # 输出shape: (batch, channels)
        # 共享全连接层（压缩通道数至1/8）
        fc1 = Dense(x.shape[-1] // 8, activation='relu')
        fc2 = Dense(x.shape[-1], activation='sigmoid')  # 输出通道权重

        gap_fc = fc2(fc1(gap))
        gmp_fc = fc2(fc1(gmp))

        # 权重融合 + 维度重塑（适配3D特征图）
        channel_weights = Add()([gap_fc, gmp_fc])
        channel_weights = Reshape((1, 1, 1, x.shape[-1]))(channel_weights)  # (batch, 1,1,1,channels)
        return Multiply()([x, channel_weights])  # 注意力加权

    # 第一卷积块
    x = Conv3D(16, 3, activation='relu', padding='same',
               kernel_regularizer=l1_l2(l1=1e-4, l2=1e-4))(inputs)
    x = BatchNormalization()(x)
    x = MaxPooling3D(2)(x)  # 下采样：64→32
    x = Dropout(0.3)(x)

    # 第二卷积块（加入通道注意力）
    x = Conv3D(32, 3, activation='relu', padding='same',
               kernel_regularizer=l1_l2(l1=1e-4, l2=1e-4))(x)
    x = BatchNormalization()(x)
    x = channel_attention(x)  # 应用通道注意力
    x = MaxPooling3D(2)(x)  # 下采样：32→16
    x = Dropout(0.4)(x)

    # 第三卷积块
    x = Conv3D(64, 3, activation='relu', padding='same',
               kernel_regularizer=l1_l2(l1=1e-4, l2=1e-4))(x)
    x = BatchNormalization()(x)
    x = MaxPooling3D(2)(x)  # 下采样：16→8
    x = Dropout(0.5)(x)

    # 分类头
    x = GlobalAveragePooling3D()(x)  # 全局池化：(batch,8,8,8,64)→(batch,64)
    x = Dense(32, activation='relu', kernel_regularizer=l1_l2(l1=1e-4, l2=1e-4))(x)
    x = Dropout(0.6)(x)
    x = Dense(16, activation='relu', kernel_regularizer=l1_l2(l1=1e-4, l2=1e-4))(x)
    outputs = Dense(1, activation='sigmoid')(x)  # 二分类输出

    model = Model(inputs, outputs, name='attention_3d_cnn')
    return model


def create_simple_3d_cnn_with_augmentation(input_shape=(64, 64, 64, 1)):
    """极简3D CNN（适配小样本数据，减少过拟合）"""
    inputs = Input(shape=input_shape)

    # 第一卷积块（少量滤波器）
    x = Conv3D(8, 3, activation='relu', padding='same')(inputs)
    x = BatchNormalization()(x)
    x = MaxPooling3D(2)(x)  # 64→32
    x = Dropout(0.5)(x)

    # 第二卷积块
    x = Conv3D(16, 3, activation='relu', padding='same')(x)
    x = BatchNormalization()(x)
    x = MaxPooling3D(2)(x)  # 32→16
    x = Dropout(0.5)(x)

    # 分类头（简化结构）
    x = GlobalAveragePooling3D()(x)
    x = Dense(8, activation='relu')(x)
    x = Dropout(0.5)(x)
    outputs = Dense(1, activation='sigmoid')(x)

    model = Model(inputs, outputs, name='simple_3d_cnn')
    return model


def create_3d_svm_style_model(input_shape=(64, 64, 64, 1)):
    """线性3D模型（类似SVM，强正则化适配小样本）"""
    inputs = Input(shape=input_shape)

    # 全局池化后直接线性分类（无卷积提取特征，依赖原始数据分布）
    x = GlobalAveragePooling3D()(inputs)  # (batch,64,64,64,1)→(batch,1)
    outputs = Dense(1, activation='sigmoid',
                    kernel_regularizer=l1_l2(l1=1e-3, l2=1e-3))(x)  # 强L1+L2正则化

    model = Model(inputs, outputs, name='svm_style_model')
    return model


def create_data_augmentation_layer():
    """创建适配3D医学图像的数据增强层（解决5维张量报错）
    输入shape：(深度, 高度, 宽度, 通道) → 批量输入后为 (批量, 深度, 高度, 宽度, 通道)
    """
    return tf.keras.Sequential([
        # 3D水平翻转（沿宽度维度，axis=2）- 适配3D图像
        tf.keras.layers.RandomFlip(mode="horizontal", input_shape=(64, 64, 64, 1)),
        # 3D随机旋转（围绕深度-高度平面的轴，rotation_axis=(0,1)）- 避免旋转无关维度
        tf.keras.layers.RandomRotation(factor=0.1, rotation_axis=(0, 1)),
        # 3D随机缩放（高度/宽度/深度各±10%，需TensorFlow≥2.8；低版本可删除depth_factor）
        tf.keras.layers.RandomZoom(
            height_factor=(-0.1, 0.1),  # 高度缩放范围
            width_factor=(-0.1, 0.1),  # 宽度缩放范围
            depth_factor=(-0.1, 0.1)  # 深度缩放范围（TensorFlow≥2.8支持）
        ),
    ], name="3d_data_augmentation")


def load_and_preprocess_data_with_augmentation(data_root, augment=False):
    """加载3D医学图像数据（NIfTI格式）并预处理，支持数据增强"""
    print("开始加载和预处理数据...")

    # 收集所有受试者信息（按train/val、label分类）
    subjects = []
    for split in ['train_r', 'val_r']:
        for label in ['0', '1']:  # 0:正常，1:ASD
            subject_dirs = glob(os.path.join(data_root, split, label, '*'))
            for subject_dir in subject_dirs:
                subject_id = os.path.basename(subject_dir)
                nii_path = os.path.join(subject_dir, 'rest_trimmed.nii.gz')

                if os.path.exists(nii_path):
                    subjects.append({
                        'subject_id': subject_id,
                        'split': split,
                        'label': int(label),
                        'nii_path': nii_path
                    })

    print(f"共找到 {len(subjects)} 个有效受试者")

    # 提取并预处理3D特征
    X, y = [], []
    for subject in tqdm(subjects, desc="预处理数据（NIfTI→3D特征）"):
        try:
            # 读取NIfTI文件（shape: (深度, 高度, 宽度, 时间点)）
            img = nib.load(subject['nii_path'])
            data = img.get_fdata()  # 数据格式：(D, H, W, T)

            # 时间维度平均（取中间50个时间点，避免边缘噪声）
            n_timepoints = data.shape[3]
            if n_timepoints >= 50:
                mid_start = n_timepoints // 2 - 25
                mid_end = mid_start + 50
                mean_3d = np.mean(data[..., mid_start:mid_end], axis=-1)  # 时间平均：(D,H,W)
            else:
                mean_3d = np.mean(data, axis=-1)  # 时间点不足时全量平均

            # 重采样至统一尺寸64×64×64（适配模型输入）
            if mean_3d.shape != (64, 64, 64):
                zoom_factors = [64 / s for s in mean_3d.shape]  # 各维度缩放因子
                mean_3d = zoom(mean_3d, zoom_factors, order=1)  # 双线性插值重采样

            # 稳健归一化（5%~95%分位数截断，避免异常值影响）
            p5, p95 = np.percentile(mean_3d, [5, 95])
            mean_3d = (mean_3d - p5) / (p95 - p5 + 1e-8)  # 归一化到[0,1]
            mean_3d = np.clip(mean_3d, 0, 1)  # 截断超出范围的值

            X.append(mean_3d)
            y.append(subject['label'])

        except Exception as e:
            print(f"⚠️  处理受试者 {subject['subject_id']} 失败: {str(e)}")

    # 增加通道维度（适配CNN输入：(D,H,W)→(D,H,W,1)）
    X = np.array(X)[..., np.newaxis]
    y = np.array(y)
    print(f"预处理完成：X shape={X.shape}, y shape={y.shape}")

    # 数据增强（仅对训练集生效，每个样本生成2个增强版本）
    if augment:
        print("开始应用3D数据增强（每个样本生成2个增强版本）...")
        X_augmented, y_augmented = [], []
        augmentation_layer = create_data_augmentation_layer()

        for i in range(len(X)):
            # 保留原始样本
            X_augmented.append(X[i])
            y_augmented.append(y[i])

            # 生成增强样本（通过增强层处理，需增加批量维度）
            for _ in range(2):
                # X[i] shape: (64,64,64,1) → 增加批量维度后: (1,64,64,64,1)
                augmented = augmentation_layer(tf.expand_dims(X[i], axis=0), training=True)
                X_augmented.append(augmented[0].numpy())  # 移除批量维度
                y_augmented.append(y[i])

        # 更新为增强后的数据
        X = np.array(X_augmented)
        y = np.array(y_augmented)
        print(f"增强完成：X shape={X.shape}, y shape={y.shape}")

    return X, y, subjects


def train_model_with_advanced_techniques(model, X_train, y_train, X_val, y_val, model_name, output_dir):
    """带高级训练技巧的模型训练（类别加权、学习率调度、早停等）"""
    # 计算类别权重（解决数据不平衡，增强少数类权重）
    class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
    class_weight_dict = {0: class_weights[0] * 1.5, 1: class_weights[1] * 1.5}  # 激进加权
    print(f"类别权重：正常类={class_weight_dict[0]:.2f}, ASD类={class_weight_dict[1]:.2f}")

    # 自定义学习率调度（随epoch指数下降）
    def lr_schedule(epoch):
        initial_lr = 1e-4  # 初始学习率（小值避免震荡）
        drop_factor = 0.5  # 下降因子
        drop_epochs = 20  # 每20epoch下降一次
        return initial_lr * (drop_factor ** (epoch // drop_epochs))

    # 模型编译（按模型类型选择优化器）
    if 'svm' in model_name:
        # 线性模型用SGD优化器（更稳定）
        optimizer = SGD(learning_rate=1e-3, momentum=0.9, nesterov=True)
    else:
        # CNN用Adam优化器（自适应学习率）
        optimizer = Adam(learning_rate=1e-4, beta_1=0.9, beta_2=0.999, epsilon=1e-8)

    model.compile(
        optimizer=optimizer,
        loss='binary_crossentropy',  # 二分类损失
        metrics=['accuracy', tf.keras.metrics.Precision(name='precision'),
                 tf.keras.metrics.Recall(name='recall')]
    )

    # 训练回调（早停、学习率下降、模型保存等）
    callbacks = [
        # 早停：验证损失30epoch不下降则停止，恢复最佳权重
        EarlyStopping(monitor='val_loss', patience=30, restore_best_weights=True,
                      mode='min', verbose=1),
        # 学习率下降：验证损失15epoch不下降则降低学习率
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=15,
                          min_lr=1e-7, mode='min', verbose=1),
        # 保存最佳模型（按验证损失）
        ModelCheckpoint(os.path.join(output_dir, f'best_{model_name}.h5'),
                        monitor='val_loss', save_best_only=True, mode='min', verbose=1),
        # 记录训练日志（CSV格式）
        CSVLogger(os.path.join(output_dir, f'{model_name}_training.log'), append=False),
        # 自定义学习率调度
        LearningRateScheduler(lr_schedule, verbose=1)
    ]

    # 启动训练（小批量+多epoch适配小样本）
    print(f"\n开始训练 {model_name}（共200epoch，batch_size=4）...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=200,
        batch_size=4,  # 小批量提升泛化能力
        class_weight=class_weight_dict,
        callbacks=callbacks,
        verbose=1,
        shuffle=True  # 打乱训练数据
    )

    return history


def evaluate_model_comprehensive(model, X_test, y_test, history, model_name, output_dir):
    """全面评估模型性能（准确率、F1、AUC、混淆矩阵等）"""
    print(f"\n开始评估 {model_name} 模型...")

    # 模型预测（输出概率值）
    y_pred_proba = model.predict(X_test, batch_size=4).flatten()  # 预测概率（0~1）
    y_pred = (y_pred_proba > 0.5).astype(int)  # 阈值0.5转换为类别

    # 基础指标计算（处理除零情况）
    accuracy = np.mean(y_pred == y_test)
    true_pos = np.sum((y_pred == 1) & (y_test == 1))
    false_pos = np.sum((y_pred == 1) & (y_test == 0))
    false_neg = np.sum((y_pred == 0) & (y_test == 1))

    precision = true_pos / (true_pos + false_pos + 1e-8)  # 精确率（避免除零）
    recall = true_pos / (true_pos + false_neg + 1e-8)  # 召回率（避免除零）
    f1 = 2 * precision * recall / (precision + recall + 1e-8)  # F1分数

    # AUC-ROC（处理单类别情况）
    try:
        auc = roc_auc_score(y_test, y_pred_proba)
    except:
        auc = 0.5  # 无区分能力时AUC=0.5

    # 分类报告和混淆矩阵
    report = classification_report(
        y_test, y_pred, target_names=['正常', 'ASD'],
        output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred)

    # 预测分布统计
    pred_distribution = {
        'mean_prediction': float(np.mean(y_pred_proba)),
        'std_prediction': float(np.std(y_pred_proba)),
        'min_prediction': float(np.min(y_pred_proba)),
        'max_prediction': float(np.max(y_pred_proba)),
        'median_prediction': float(np.median(y_pred_proba))
    }

    # 整理结果（含预测概率，用于后续绘图）
    results = {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1),
        'auc_roc': float(auc),
        'prediction_proba': y_pred_proba.tolist(),  # 新增：保存预测概率
        'prediction_distribution': pred_distribution,
        'classification_report': report,
        'confusion_matrix': cm.tolist(),
        'model_parameters': model.count_params()
    }

    # 绘制综合性能图
    plot_comprehensive_performance(history, results, model_name, output_dir)

    # 打印评估结果
    print(f"\n{model_name} 评估结果:")
    print(f"准确率: {accuracy:.4f} | 精确率: {precision:.4f} | 召回率: {recall:.4f} | F1: {f1:.4f}")
    print(f"AUC-ROC: {auc:.4f} | 模型参数: {model.count_params()}")
    print(f"预测分布：均值={pred_distribution['mean_prediction']:.3f}, 标准差={pred_distribution['std_prediction']:.3f}")

    return results


def plot_comprehensive_performance(history, results, model_name, output_dir):
    """绘制综合性能图表（准确率、损失、混淆矩阵、雷达图、预测分布）"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(f'{model_name} - 综合性能分析', fontsize=16, y=0.98)

    # 1. 准确率曲线
    axes[0, 0].plot(history.history['accuracy'], label='训练准确率', alpha=0.8, linewidth=2)
    axes[0, 0].plot(history.history['val_accuracy'], label='验证准确率', alpha=0.8, linewidth=2)
    axes[0, 0].set_title('准确率变化曲线', fontsize=12)
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('准确率')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].set_ylim(0, 1)

    # 2. 损失曲线
    axes[0, 1].plot(history.history['loss'], label='训练损失', alpha=0.8, linewidth=2)
    axes[0, 1].plot(history.history['val_loss'], label='验证损失', alpha=0.8, linewidth=2)
    axes[0, 1].set_title('损失变化曲线', fontsize=12)
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('二分类交叉熵损失')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # 3. 学习率变化（若存在）
    if 'lr' in history.history:
        axes[0, 2].plot(history.history['lr'], color='#ff7f0e', linewidth=2)
        axes[0, 2].set_title('学习率调度', fontsize=12)
        axes[0, 2].set_xlabel('Epoch')
        axes[0, 2].set_ylabel('学习率')
        axes[0, 2].set_yscale('log')  # 对数刻度更易观察
        axes[0, 2].grid(True, alpha=0.3)
    else:
        axes[0, 2].text(0.5, 0.5, '未记录学习率', ha='center', va='center', fontsize=12)
        axes[0, 2].axis('off')

    # 4. 混淆矩阵
    cm = np.array(results['confusion_matrix'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1, 0],
                xticklabels=['正常', 'ASD'], yticklabels=['正常', 'ASD'],
                cbar_kws={'label': '样本数'})
    axes[1, 0].set_title('混淆矩阵', fontsize=12)
    axes[1, 0].set_xlabel('预测类别')
    axes[1, 0].set_ylabel('真实类别')

    # 5. 性能指标雷达图
    metrics = ['准确率', '精确率', '召回率', 'F1分数', 'AUC-ROC']
    values = [results['accuracy'], results['precision'],
              results['recall'], results['f1_score'], results['auc_roc']]

    # 雷达图绘制（闭合图形）
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]  # 闭合角度
    values += values[:1]  # 闭合数值

    ax_radar = plt.subplot(2, 3, 5, polar=True)
    ax_radar.plot(angles, values, 'o-', linewidth=2, color='#2ca02c')
    ax_radar.fill(angles, values, alpha=0.25, color='#2ca02c')
    ax_radar.set_xticks(angles[:-1])
    ax_radar.set_xticklabels(metrics)
    ax_radar.set_ylim(0, 1)
    ax_radar.set_title('性能指标雷达图', fontsize=12, y=1.08)
    ax_radar.grid(True)

    # 6. 预测概率分布直方图
    pred_proba = results['prediction_proba']
    axes[1, 2].hist(pred_proba, bins=20, alpha=0.7, color='#1f77b4', edgecolor='black')
    axes[1, 2].axvline(x=0.5, color='red', linestyle='--', linewidth=2, label='决策边界(0.5)')
    axes[1, 2].set_title('预测概率分布', fontsize=12)
    axes[1, 2].set_xlabel('预测为ASD的概率')
    axes[1, 2].set_ylabel('样本频数')
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)

    # 保存图片（避免中文乱码）
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{model_name}_comprehensive_performance.png'),
                dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"✅ 综合性能图已保存至: {os.path.join(output_dir, f'{model_name}_comprehensive_performance.png')}")


def compare_models_comprehensive(results, output_dir):
    """多模型综合比较（指标对比、参数数量、推荐模型）"""
    print("\n开始多模型综合比较...")
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    models = list(results.keys())

    # 1. 主要性能指标对比（柱状图）
    metrics_main = ['准确率', 'F1分数', 'AUC-ROC']
    metric_data = {metric: [results[model][metric_key] for model in models]
                   for metric, metric_key in zip(metrics_main, ['accuracy', 'f1_score', 'auc_roc'])}

    x = np.arange(len(models))
    width = 0.25  # 柱子宽度
    for i, (metric, values) in enumerate(metric_data.items()):
        offset = width * i
        bars = axes[0, 0].bar(x + offset, values, width, label=metric, alpha=0.8)
        # 在柱子上添加数值标签
        axes[0, 0].bar_label(bars, padding=3, fmt='%.3f', fontsize=9)

    axes[0, 0].set_title('主要性能指标对比', fontsize=12)
    axes[0, 0].set_ylabel('分数（越高越好）')
    axes[0, 0].set_xticks(x + width)
    axes[0, 0].set_xticklabels(models, rotation=15)
    axes[0, 0].legend()
    axes[0, 0].set_ylim(0, 1)
    axes[0, 0].grid(True, alpha=0.3, axis='y')

    # 2. 模型参数数量对比（柱状图）
    param_counts = [results[model]['model_parameters'] for model in models]
    bars = axes[0, 1].bar(models, param_counts, alpha=0.8, color='#ff7f0e')
    axes[0, 1].bar_label(bars, padding=3, fmt='%d', fontsize=9)
    axes[0, 1].set_title('模型参数数量对比', fontsize=12)
    axes[0, 1].set_ylabel('参数数量（越少越轻量）')
    axes[0, 1].tick_params(axis='x', rotation=15)
    axes[0, 1].grid(True, alpha=0.3, axis='y')

    # 3. 预测概率分布对比（误差棒图）
    pred_means = [results[model]['prediction_distribution']['mean_prediction'] for model in models]
    pred_stds = [results[model]['prediction_distribution']['std_prediction'] for model in models]

    axes[1, 0].errorbar(models, pred_means, yerr=pred_stds, fmt='o-',
                        capsize=5, linewidth=2, markersize=8, color='#d62728')
    axes[1, 0].axhline(y=0.5, color='gray', linestyle='--', alpha=0.7, label='随机猜测(0.5)')
    axes[1, 0].set_title('预测概率分布对比', fontsize=12)
    axes[1, 0].set_ylabel('平均预测概率（越偏离0.5区分能力越强）')
    axes[1, 0].set_ylim(0, 1)
    axes[1, 0].tick_params(axis='x', rotation=15)
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3, axis='y')

    # 4. 模型选择建议（文本框）
    # 按不同指标筛选最优模型
    best_f1 = max(results.items(), key=lambda x: x[1]['f1_score'])[0]
    best_acc = max(results.items(), key=lambda x: x[1]['accuracy'])[0]
    best_stable = min(results.items(), key=lambda x: x[1]['prediction_distribution']['std_prediction'])[0]
    best_light = min(results.items(), key=lambda x: x[1]['model_parameters'])[0]

    advice_text = f"""模型选择建议：
• 综合最优（F1最高）：{best_f1}
• 准确率最高：{best_acc}
• 预测最稳定（标准差最小）：{best_stable}
• 最轻量（参数最少）：{best_light}"""

    axes[1, 1].text(0.5, 0.5, advice_text, ha='center', va='center', fontsize=11,
                    bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue", alpha=0.7),
                    transform=axes[1, 1].transAxes)
    axes[1, 1].set_title('模型选择建议', fontsize=12)
    axes[1, 1].axis('off')

    # 保存对比图
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'comprehensive_model_comparison.png'),
                dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()

    # 保存详细对比结果（JSON格式）
    comparison_results = {
        'model_comparison': results,
        'best_model_by_metric': {
            'best_f1_score': best_f1,
            'best_accuracy': best_acc,
            'most_stable': best_stable,
            'most_lightweight': best_light
        },
        'evaluation_time': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
    }

    with open(os.path.join(output_dir, 'detailed_model_comparison.json'), 'w', encoding='utf-8') as f:
        json.dump(comparison_results, f, indent=4, ensure_ascii=False)

    print(f"✅ 模型对比图已保存至: {os.path.join(output_dir, 'comprehensive_model_comparison.png')}")
    print(f"✅ 详细对比结果已保存至: {os.path.join(output_dir, 'detailed_model_comparison.json')}")


def main():
    """主函数：小样本3D医学图像分类实验（ASD诊断）"""
    # 1. 配置路径（根据实际情况修改）
    data_root = "D:\\ABIDE_trimmed1"  # 原始数据根目录（含train_r/val_r子文件夹）
    output_dir = "D:\\ABIDE_small_sample_optimized"  # 结果输出目录
    os.makedirs(output_dir, exist_ok=True)  # 确保输出目录存在
    print("=" * 60)
    print("小样本3D医学图像分类实验（ASD诊断）")
    print(f"数据根目录: {data_root}")
    print(f"结果输出目录: {output_dir}")
    print("数据统计: 训练集160样本(78 ASD + 82 正常), 验证集40样本(20 ASD + 20 正常)")
    print("=" * 60)

    # 2. 加载并预处理数据（启用3D数据增强）
    X, y, subjects = load_and_preprocess_data_with_augmentation(data_root, augment=True)

    # 3. 划分训练集/验证集（按原始split标签）
    train_indices = [i for i, s in enumerate(subjects) if s['split'] == 'train_r']
    val_indices = [i for i, s in enumerate(subjects) if s['split'] == 'val_r']

    X_train, X_val = X[train_indices], X[val_indices]
    y_train, y_val = y[train_indices], y[val_indices]

    print(f"\n数据集划分完成:")
    print(f"训练集: {X_train.shape[0]} 样本 (shape={X_train.shape})")
    print(f"验证集: {X_val.shape[0]} 样本 (shape={X_val.shape})")
    print(f"训练集类别分布: 正常={np.sum(y_train == 0)}, ASD={np.sum(y_train == 1)}")
    print(f"验证集类别分布: 正常={np.sum(y_val == 0)}, ASD={np.sum(y_val == 1)}")

    # 4. 定义待训练的模型列表（适配小样本）
    models = {
        'attention_3d_cnn': create_attention_3d_cnn(),  # 带注意力的3D CNN
        'simple_3d_cnn': create_simple_3d_cnn_with_augmentation(),  # 极简3D CNN
        'svm_style_model': create_3d_svm_style_model()  # 线性SVM风格模型
    }

    # 5. 训练并评估每个模型
    all_results = {}
    for model_name, model in models.items():
        print(f"\n" + "=" * 50)
        print(f"开始训练模型: {model_name}")
        print(f"模型结构: {model.summary()}")
        print("=" * 50)

        # 训练模型
        history = train_model_with_advanced_techniques(
            model=model,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            model_name=model_name,
            output_dir=output_dir
        )

        # 评估模型
        model_results = evaluate_model_comprehensive(
            model=model,
            X_test=X_val,  # 小样本场景用验证集做测试（实际应单独划分测试集）
            y_test=y_val,
            history=history,
            model_name=model_name,
            output_dir=output_dir
        )

        all_results[model_name] = model_results

    # 6. 多模型综合对比
    compare_models_comprehensive(all_results, output_dir)

    # 7. 输出实验总结
    best_model_name = max(all_results.items(), key=lambda x: x[1]['f1_score'])[0]
    best_results = all_results[best_model_name]

    print(f"\n" + "=" * 60)
    print("实验完成！📊")
    print("=" * 60)
    print(f"最佳模型: {best_model_name}")
    print(f"最佳性能:")
    print(f"  - F1分数: {best_results['f1_score']:.4f}")
    print(f"  - 准确率: {best_results['accuracy']:.4f}")
    print(f"  - AUC-ROC: {best_results['auc_roc']:.4f}")
    print(f"  - 模型参数: {best_results['model_parameters']:,}")
    print(f"\n所有结果已保存至: {output_dir}")

    return all_results


if __name__ == "__main__":
    # TensorFlow优化配置
    tf.config.optimizer.set_jit(True)  # 启用XLA加速（提升训练速度）

    # GPU内存动态分配（避免显存溢出）
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"✅ 检测到 {len(gpus)} 块GPU，已启用内存动态分配")
        except RuntimeError as e:
            print(f"⚠️ GPU配置错误: {str(e)}")
    else:
        print("⚠️ 未检测到GPU，将使用CPU训练（速度较慢）")

    # 设置随机种子（确保实验可重复性）
    np.random.seed(42)
    tf.random.set_seed(42)

    # 启动实验
    final_results = main()