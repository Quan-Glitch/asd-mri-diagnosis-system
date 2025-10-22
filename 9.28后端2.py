import os
import numpy as np
import torch
import torch.nn as nn
from flask import Flask, request, jsonify
from flask_cors import CORS
import nibabel as nib
from PIL import Image
import tempfile
import threading
from datetime import datetime
import torchvision.transforms as transforms
import scipy.ndimage
import time
import logging
import traceback
import cv2

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("asd_api.log", encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger('ASD_API')

# 设置设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info(f"使用设备: {device}")


# 定义模型结构（与训练代码保持一致）
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=2):
        super(SimpleCNN, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(256 * 8 * 8, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


# 初始化Flask应用
app = Flask(__name__)
CORS(app)

# 全局变量
model = None
model_loaded = False


def load_model():
    """加载训练好的模型"""
    global model, model_loaded
    try:
        # 使用绝对路径指向模型文件
        model_path = r"D:\brain-asd\model\brain_asd_classifier_2d_final.pth"

        # 检查模型文件是否存在
        if not os.path.exists(model_path):
            logger.error(f"模型文件不存在: {model_path}")
            # 尝试在常见位置查找模型文件
            possible_paths = [
                r"D:\brain-asd\model\brain_asd_classifier_2d_final.pth",
                r"D:\processed_slices\model\brain_asd_classifier_2d_final.pth",
                r"D:\brain-asd\back\model\brain_asd_classifier_2d_final.pth",
                os.path.join(os.path.dirname(__file__), "brain_asd_classifier_2d_final.pth")
            ]

            for path in possible_paths:
                if os.path.exists(path):
                    model_path = path
                    logger.info(f"在备用位置找到模型: {path}")
                    break
            else:
                logger.error("在所有可能位置都找不到模型文件")
                return False

        # 初始化模型
        model = SimpleCNN(num_classes=2)

        # 加载模型权重
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.to(device)
        model.eval()  # 设置为评估模式

        model_loaded = True
        logger.info("模型加载成功")
        return True
    except Exception as e:
        logger.error(f"模型加载失败: {str(e)}")
        logger.error(traceback.format_exc())
        model_loaded = False
        return False


def preprocess_nifti(file_path):
    """预处理NIfTI文件，与训练预处理一致"""
    try:
        img = nib.load(file_path)
        data = img.get_fdata()

        # 处理4D图像（取第一个体积）
        if len(data.shape) == 4:
            data = data[:, :, :, 0]

        # 归一化整个体积到[0,255]（与训练预处理一致）
        min_val = np.min(data)
        max_val = np.max(data)
        if max_val > min_val:
            normalized = (data - min_val) / (max_val - min_val) * 255
        else:
            normalized = np.zeros_like(data)
        normalized = normalized.astype(np.uint8)

        return normalized
    except Exception as e:
        raise Exception(f"图像预处理失败: {str(e)}")


def nifti_to_slices(nifti_data, num_slices=5):
    """将3D NIfTI数据转换为2D切片，与训练预处理一致"""
    try:
        slices = []
        z_dim = nifti_data.shape[2]

        # 选择中间切片（避免边缘区域）
        slice_indices = np.linspace(z_dim // 4, 3 * z_dim // 4, num_slices, dtype=int)

        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])

        for slice_idx in slice_indices:
            # 提取横断面切片（与训练预处理一致）
            slice_data = nifti_data[:, :, slice_idx]

            # 旋转90度（与训练预处理一致）
            slice_data = np.rot90(slice_data)

            # 转换为PIL图像
            img_pil = Image.fromarray(slice_data)
            # 调整大小（与训练时一致）
            img_pil = img_pil.resize((128, 128))

            # 转换为Tensor并标准化
            img_tensor = transform(img_pil).unsqueeze(0)  # 添加批次维度
            slices.append(img_tensor)

        return torch.cat(slices, dim=0) if slices else None
    except Exception as e:
        raise Exception(f"切片转换失败: {str(e)}")


def safe_delete_file(file_path, max_attempts=5, delay=0.1):
    """安全删除文件，避免文件锁定问题"""
    for attempt in range(max_attempts):
        try:
            if os.path.exists(file_path):
                os.unlink(file_path)
                logger.debug(f"成功删除临时文件: {file_path}")
                return True
        except Exception as e:
            if attempt < max_attempts - 1:
                time.sleep(delay)
            else:
                logger.warning(f"无法删除临时文件 {file_path}: {str(e)}")
                return False
    return False


# API路由定义
@app.route('/')
def home():
    """根路径 - API主页"""
    return jsonify({
        "status": "ASD脑部MRI诊断API服务运行中",
        "message": "欢迎使用ASD诊断系统",
        "available_endpoints": {
            "健康检查": "/health",
            "单文件预测": "/predict",
            "批量预测": "/batch_predict",
            "模型列表": "/models"
        },
        "model_status": "已加载" if model_loaded else "未加载",
        "timestamp": datetime.now().isoformat()
    })


@app.route('/health', methods=['GET'])
def health_check():
    """健康检查端点"""
    return jsonify({
        "status": "healthy",
        "model_loaded": model_loaded,
        "timestamp": datetime.now().isoformat()
    })


@app.route('/models', methods=['GET'])
def list_models():
    """列出可用模型"""
    return jsonify({
        "available_models": ["brain_asd_classifier_2d_final"],
        "current_model": "brain_asd_classifier_2d_final",
        "model_loaded": model_loaded
    })


@app.route('/predict', methods=['POST'])
def predict():
    """处理MRI图像预测"""
    if not model_loaded:
        # 尝试重新加载模型
        if not load_model():
            return jsonify({
                "error": "模型未加载，无法进行预测",
                "suggestion": "请检查模型文件是否存在，或联系系统管理员"
            }), 503  # 服务不可用

    if 'file' not in request.files:
        return jsonify({"error": "没有上传文件"}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "没有选择文件"}), 400

    # 检查文件格式
    if not (file.filename.lower().endswith('.nii') or file.filename.lower().endswith('.nii.gz')):
        return jsonify({"error": "只支持.nii或.nii.gz格式"}), 400

    # 初始化变量
    temp_file_path = None

    try:
        # 保存临时文件
        with tempfile.NamedTemporaryFile(delete=False, suffix='.nii.gz') as temp_file:
            file.save(temp_file.name)
            temp_file_path = temp_file.name
            logger.info(f"临时文件保存成功: {temp_file_path}")

        # 预处理NIfTI文件（与训练预处理一致）
        nifti_data = preprocess_nifti(temp_file_path)

        # 转换为2D切片（与训练预处理一致）
        slices_tensor = nifti_to_slices(nifti_data, num_slices=10)

        if slices_tensor is None:
            return jsonify({"error": "无法从NIfTI文件中提取有效切片"}), 400

        # 模型预测
        slices_tensor = slices_tensor.to(device)

        with torch.no_grad():
            outputs = model(slices_tensor)
            probabilities = torch.softmax(outputs, dim=1)

            # 计算平均概率
            avg_probabilities = torch.mean(probabilities, dim=0)
            asd_prob = avg_probabilities[1].item()
            normal_prob = avg_probabilities[0].item()

        # 生成诊断结果
        diagnosis = "ASD" if asd_prob > 0.5 else "正常"
        confidence = max(asd_prob, normal_prob)
        risk_level = "高风险" if asd_prob > 0.7 else "中等风险" if asd_prob > 0.5 else "低风险"

        result = {
            "diagnosis": diagnosis,
            "risk_level": risk_level,
            "ASD_probability": round(asd_prob, 4),
            "normal_probability": round(normal_prob, 4),
            "confidence": round(confidence, 4),
            "slices_analyzed": slices_tensor.shape[0],
            "timestamp": datetime.now().isoformat()
        }

        logger.info(f"预测成功: {diagnosis}, ASD概率: {asd_prob:.4f}")
        return jsonify(result)

    except Exception as e:
        logger.error(f"预测过程中出错: {str(e)}")
        logger.error(traceback.format_exc())
        return jsonify({"error": f"预测过程中出错: {str(e)}"}), 500

    finally:
        # 清理临时文件
        if temp_file_path:
            safe_delete_file(temp_file_path)


@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    """批量预测多个MRI图像"""
    if not model_loaded:
        # 尝试重新加载模型
        if not load_model():
            return jsonify({
                "error": "模型未加载，无法进行预测",
                "suggestion": "请检查模型文件是否存在，或联系系统管理员"
            }), 503  # 服务不可用

    if 'files' not in request.files:
        return jsonify({"error": "没有上传文件"}), 400

    files = request.files.getlist('files')
    if not files:
        return jsonify({"error": "没有选择文件"}), 400

    results = []

    for file in files:
        file_result = {"filename": file.filename}
        temp_file_path = None

        try:
            # 检查文件格式
            if not (file.filename.lower().endswith('.nii') or file.filename.lower().endswith('.nii.gz')):
                file_result["error"] = "不支持的文件格式"
                results.append(file_result)
                continue

            # 保存临时文件
            with tempfile.NamedTemporaryFile(delete=False, suffix='.nii.gz') as temp_file:
                file.save(temp_file.name)
                temp_file_path = temp_file.name

            # 预处理和预测
            nifti_data = preprocess_nifti(temp_file_path)
            slices_tensor = nifti_to_slices(nifti_data, num_slices=5)

            if slices_tensor is not None:
                slices_tensor = slices_tensor.to(device)

                with torch.no_grad():
                    outputs = model(slices_tensor)
                    probabilities = torch.softmax(outputs, dim=1)
                    avg_probabilities = torch.mean(probabilities, dim=0)
                    asd_prob = avg_probabilities[1].item()

                diagnosis = "ASD" if asd_prob > 0.5 else "正常"

                file_result.update({
                    "diagnosis": diagnosis,
                    "ASD_probability": round(asd_prob, 4),
                    "normal_probability": round(1 - asd_prob, 4),
                    "confidence": round(max(asd_prob, 1 - asd_prob), 4),
                    "status": "成功"
                })
            else:
                file_result["error"] = "无法处理文件"

        except Exception as e:
            file_result["error"] = f"处理失败: {str(e)}"
            logger.error(f"处理文件 {file.filename} 失败: {str(e)}")

        finally:
            # 清理临时文件
            if temp_file_path:
                safe_delete_file(temp_file_path)

        results.append(file_result)

    return jsonify({
        "total_files": len(files),
        "processed_files": len([r for r in results if "error" not in r]),
        "results": results,
        "timestamp": datetime.now().isoformat()
    })


@app.route('/favicon.ico')
def favicon():
    """处理favicon请求，避免404错误"""
    return '', 204


# 初始化应用
def initialize_app():
    """初始化应用"""
    logger.info("正在加载模型...")
    if load_model():
        logger.info("应用初始化完成")
    else:
        logger.error("应用初始化失败")


if __name__ == '__main__':
    # 初始化应用
    initialize_app()

    # 启动Flask服务
    logger.info("启动ASD诊断API服务...")
    logger.info("前端地址: http://localhost:5500")
    logger.info("API地址: http://localhost:5000")
    logger.info("健康检查: http://localhost:5000/health")

    app.run(host='0.0.0.0', port=5000, debug=True)