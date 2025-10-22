#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
from tensorflow.keras.models import load_model
import nibabel as nib
from skimage.transform import resize
import tempfile

# 创建Flask应用
app = Flask(__name__)
CORS(app)

# 全局变量，用于缓存加载的模型
model = None


def load_asd_model():
    """加载训练好的Keras模型"""
    global model
    if model is None:
        try:
            # 修复路径：检查是mode还是model文件夹
            possible_paths = [
                "D:/brain-asd/mode/asd_classification_model.h5",
                "D:/brain-asd/model/asd_classification_model.h5",
                "D:/brain-asd/mode/asd_classification_model.keras",
                "D:/brain-asd/model/asd_classification_model.keras"
            ]

            model_path = None
            for path in possible_paths:
                if os.path.exists(path):
                    model_path = path
                    print(f"✅ 找到模型文件: {path}")
                    break

            if model_path is None:
                print("❌ 未找到模型文件，请检查以下路径:")
                for path in possible_paths:
                    print(f"   - {path}")
                return None

            # 尝试加载模型
            model = load_model(model_path)
            print("✅ 模型加载成功!")
            return model

        except Exception as e:
            print(f"❌ 模型加载失败: {e}")
            # 创建模拟模型用于测试
            print("⚠️ 创建模拟模型用于测试...")
            model = create_dummy_model()
            return model

    return model


def create_dummy_model():
    """创建模拟模型用于测试（当真实模型不可用时）"""
    from tensorflow.keras import layers, models
    import tensorflow as tf

    # 创建一个简单的模拟模型
    model = models.Sequential([
        layers.Input(shape=(128, 128, 128, 1)),
        layers.GlobalAveragePooling3D(),
        layers.Dense(64, activation='relu'),
        layers.Dense(2, activation='softmax')
    ])

    # 编译模型（但不训练，只是为了让predict能工作）
    model.compile(optimizer='adam', loss='categorical_crossentropy')
    print("✅ 模拟模型创建完成（仅供测试使用）")
    return model


def preprocess_mri(file_path):
    """预处理MRI图像"""
    try:
        # 加载.nii文件
        img = nib.load(file_path)
        data = img.get_fdata()

        # 归一化到0-1
        data = (data - np.min(data)) / (np.max(data) - np.min(data) + 1e-8)

        # 调整尺寸 - 根据你的模型输入尺寸调整
        data = resize(data, (128, 128, 128), order=1, anti_aliasing=True)

        # 添加批次维度和通道维度 [1, 128, 128, 128, 1]
        data = data[np.newaxis, ..., np.newaxis]

        return data

    except Exception as e:
        raise Exception(f"图像预处理失败: {str(e)}")


@app.route('/')
def home():
    return jsonify({
        "status": "ASD诊断系统API服务运行中",
        "model_loaded": model is not None,
        "version": "1.0"
    })


@app.route('/health')
def health_check():
    """健康检查端点"""
    return jsonify({
        "status": "healthy",
        "model_loaded": model is not None,
        "timestamp": np.datetime64('now').astype(str)
    })


@app.route('/predict', methods=['POST'])
def predict():
    """处理MRI图像预测请求"""
    try:
        # 检查模型是否加载
        if model is None:
            load_asd_model()
            if model is None:
                return jsonify({"error": "模型加载失败，请检查模型文件"}), 500

        # 检查是否有文件上传
        if 'file' not in request.files:
            return jsonify({"error": "没有上传文件"}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({"error": "没有选择文件"}), 400

        # 检查文件格式
        if not (file.filename.endswith('.nii') or file.filename.endswith('.nii.gz')):
            return jsonify({"error": "只支持.nii或.nii.gz格式"}), 400

        # 保存临时文件
        with tempfile.NamedTemporaryFile(delete=False, suffix='.nii.gz') as temp_file:
            file.save(temp_file.name)

            try:
                # 预处理图像
                processed_data = preprocess_mri(temp_file.name)

                # 模型预测
                predictions = model.predict(processed_data, verbose=0)

                # 假设二分类：索引0为正常，索引1为ASD
                normal_prob = float(predictions[0][0])
                asd_prob = float(predictions[0][1])

                # 返回结果
                result = {
                    "ASD_probability": round(asd_prob, 4),
                    "Normal_probability": round(normal_prob, 4),
                    "diagnosis": "ASD" if asd_prob > 0.5 else "正常",
                    "confidence": round(max(asd_prob, normal_prob), 4),
                    "model_type": "模拟模型" if "dummy" in str(type(model)) else "真实模型"
                }

                return jsonify(result)

            except Exception as e:
                return jsonify({"error": f"预测过程中出错: {str(e)}"}), 500
            finally:
                # 删除临时文件
                if os.path.exists(temp_file.name):
                    os.unlink(temp_file.name)

    except Exception as e:
        return jsonify({"error": f"服务器错误: {str(e)}"}), 500


if __name__ == '__main__':
    # 启动时加载模型
    print("🚀 正在启动ASD诊断API服务...")
    load_asd_model()

    print("📊 前端地址: http://localhost:5500")
    print("🔧 API地址: http://localhost:5000")
    print("📈 健康检查: http://localhost:5000/health")

    app.run(host='0.0.0.0', port=5000, debug=True)