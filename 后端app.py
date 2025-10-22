# app.py
import os
import tempfile
import shutil
from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename
import traceback

# 导入您的模块 - 根据实际函数名调整
try:
    from quality_check import generate_quality_reports as qc_run
    from preprocessing_trim import trim_first_10_timepoints as trim_run
    from slice_timing_correction import slice_timing_correction as stc_run
    from fixed_matching import main as harmonize_run
    from ml_pipeline import main as ml_run
    from dl_pipeline import main as dl_run
except ImportError as e:
    print(f"导入错误: {e}")
    print("请确保所有模块文件在同一目录下")

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB限制

# 支持的模型和校正器
SUPPORTED_MODELS = {
    'SVM', 'KNN', 'GB',
    'MLP', 'DeepMLP', 'WideMLP',
    'Simple3DCNN', 'Deep3DCNN', 'Res3DCNN'
}

SUPPORTED_HARMONIZERS = {
    'Standardization', 'Residualization', 'ComBat'
}


class PipelineProcessor:
    def __init__(self):
        self.work_dir = None
        self.current_file_path = None

    def init_work_directory(self):
        """初始化工作目录"""
        self.work_dir = tempfile.mkdtemp(prefix="asd_pipeline_")
        return self.work_dir

    def cleanup(self):
        """清理临时文件"""
        if self.work_dir and os.path.exists(self.work_dir):
            shutil.rmtree(self.work_dir)

    def save_uploaded_file(self, file):
        """保存上传的文件"""
        if file.filename == '':
            return None, "No file selected"

        filename = secure_filename(file.filename)
        file_path = os.path.join(self.work_dir, filename)
        file.save(file_path)
        return file_path, None


# 全局处理器实例
processor = PipelineProcessor()


@app.route('/')
def home():
    """简单的首页路由，用于测试服务是否运行"""
    return """
    <h1>ASD MRI诊断系统后端服务</h1>
    <p>服务已启动，请使用 /predict 接口进行预测</p>
    <p>测试命令示例:</p>
    <pre>
    curl -X POST http://localhost:5000/predict \
      -F "file=@test.nii.gz" \
      -F "qc=true"
    </pre>
    """


@app.route('/predict', methods=['POST'])
def predict():
    """统一预测接口"""
    try:
        # 初始化工作目录
        work_dir = processor.init_work_directory()

        # 获取参数
        nii_file = request.files.get('file')
        qc_param = request.form.get('qc', 'false').lower() == 'true'
        model = request.form.get('model', '')
        harmonize = request.form.get('harmonize', '')

        # 验证文件
        if not nii_file:
            return jsonify({
                "qc_pass": False,
                "preprocess_ok": False,
                "diagnosis": None,
                "ASD_prob": None,
                "Normal_prob": None,
                "msg": "未上传文件"
            })

        # 保存上传的文件
        nii_path, error = processor.save_uploaded_file(nii_file)
        if error:
            return jsonify({
                "qc_pass": False,
                "preprocess_ok": False,
                "diagnosis": None,
                "ASD_prob": None,
                "Normal_prob": None,
                "msg": error
            })

        # 仅进行质量检查
        if qc_param:
            try:
                # 假设qc_run返回布尔值
                qc_result = qc_run(nii_path)
                return jsonify({
                    "qc_pass": qc_result,
                    "preprocess_ok": None,
                    "diagnosis": None,
                    "ASD_prob": None,
                    "Normal_prob": None,
                    "msg": "质量检查完成"
                })
            except Exception as e:
                return jsonify({
                    "qc_pass": False,
                    "preprocess_ok": None,
                    "diagnosis": None,
                    "ASD_prob": None,
                    "Normal_prob": None,
                    "msg": f"质量检查失败: {str(e)}"
                })

        # 仅进行预处理
        if not model and not harmonize:
            try:
                # 运行预处理流程
                # 假设trim_run返回 (成功状态, 处理后的文件路径)
                trim_ok, trim_path = trim_run(nii_path)
                if not trim_ok:
                    return jsonify({
                        "qc_pass": None,
                        "preprocess_ok": False,
                        "diagnosis": None,
                        "ASD_prob": None,
                        "Normal_prob": None,
                        "msg": "时间点剔除失败"
                    })

                # 假设stc_run返回 (成功状态, 处理后的文件路径)
                stc_ok, stc_path = stc_run(trim_path)
                if not stc_ok:
                    return jsonify({
                        "qc_pass": None,
                        "preprocess_ok": False,
                        "diagnosis": None,
                        "ASD_prob": None,
                        "Normal_prob": None,
                        "msg": "切片时间校正失败"
                    })

                return jsonify({
                    "qc_pass": None,
                    "preprocess_ok": True,
                    "diagnosis": None,
                    "ASD_prob": None,
                    "Normal_prob": None,
                    "msg": "预处理完成"
                })

            except Exception as e:
                return jsonify({
                    "qc_pass": None,
                    "preprocess_ok": False,
                    "diagnosis": None,
                    "ASD_prob": None,
                    "Normal_prob": None,
                    "msg": f"预处理失败: {str(e)}"
                })

        # 完整流程：预处理 + 校正 + 预测
        if model and harmonize:
            # 验证模型和校正器
            if model not in SUPPORTED_MODELS:
                return jsonify({
                    "qc_pass": None,
                    "preprocess_ok": False,
                    "diagnosis": None,
                    "ASD_prob": None,
                    "Normal_prob": None,
                    "msg": f"不支持的模型: {model}"
                })

            if harmonize not in SUPPORTED_HARMONIZERS:
                return jsonify({
                    "qc_pass": None,
                    "preprocess_ok": False,
                    "diagnosis": None,
                    "ASD_prob": None,
                    "Normal_prob": None,
                    "msg": f"不支持的校正器: {harmonize}"
                })

            try:
                # 1. 预处理
                trim_ok, trim_path = trim_run(nii_path)
                if not trim_ok:
                    return jsonify({
                        "qc_pass": None,
                        "preprocess_ok": False,
                        "diagnosis": None,
                        "ASD_prob": None,
                        "Normal_prob": None,
                        "msg": "时间点剔除失败"
                    })

                stc_ok, stc_path = stc_run(trim_path)
                if not stc_ok:
                    return jsonify({
                        "qc_pass": None,
                        "preprocess_ok": False,
                        "diagnosis": None,
                        "ASD_prob": None,
                        "Normal_prob": None,
                        "msg": "切片时间校正失败"
                    })

                # 2. 站点效应校正
                # 假设harmonize_run返回 (成功状态, 处理后的数据)
                harmonize_ok, harmonized_data = harmonize_run(stc_path, method=harmonize)
                if not harmonize_ok:
                    return jsonify({
                        "qc_pass": None,
                        "preprocess_ok": False,
                        "diagnosis": None,
                        "ASD_prob": None,
                        "Normal_prob": None,
                        "msg": "站点效应校正失败"
                    })

                # 3. 预测
                if model in ['SVM', 'KNN', 'GB']:
                    # 假设ml_run返回 (成功状态, ASD概率)
                    predict_ok, asd_prob = ml_run(harmonized_data, model=model)
                else:
                    # 假设dl_run返回 (成功状态, ASD概率)
                    predict_ok, asd_prob = dl_run(harmonized_data, model=model)

                if not predict_ok:
                    return jsonify({
                        "qc_pass": None,
                        "preprocess_ok": False,
                        "diagnosis": None,
                        "ASD_prob": None,
                        "Normal_prob": None,
                        "msg": "预测失败"
                    })

                # 4. 生成结果
                diagnosis = "ASD" if asd_prob > 0.5 else "Normal"
                normal_prob = 1 - asd_prob

                return jsonify({
                    "qc_pass": None,
                    "preprocess_ok": True,
                    "diagnosis": diagnosis,
                    "ASD_prob": round(float(asd_prob), 4),
                    "Normal_prob": round(float(normal_prob), 4),
                    "msg": "预测完成"
                })

            except Exception as e:
                return jsonify({
                    "qc_pass": None,
                    "preprocess_ok": False,
                    "diagnosis": None,
                    "ASD_prob": None,
                    "Normal_prob": None,
                    "msg": f"完整流程失败: {str(e)}"
                })

        # 参数不完整
        return jsonify({
            "qc_pass": None,
            "preprocess_ok": False,
            "diagnosis": None,
            "ASD_prob": None,
            "Normal_prob": None,
            "msg": "参数不完整: 需要提供model和harmonize参数"
        })

    except Exception as e:
        # 确保发生错误时清理资源
        processor.cleanup()

        return jsonify({
            "qc_pass": False,
            "preprocess_ok": False,
            "diagnosis": None,
            "ASD_prob": None,
            "Normal_prob": None,
            "msg": f"系统错误: {str(e)}"
        })

    finally:
        # 清理临时文件
        processor.cleanup()


if __name__ == '__main__':
    # 开发环境
    app.run(host='0.0.0.0', port=5000, debug=True)