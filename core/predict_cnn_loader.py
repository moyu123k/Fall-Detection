import tensorflow as tf
import joblib
import numpy as np


def load_cnn_model():
    """加载CNN模型"""
    try:
        print("正在加载CNN模型...")

        # 加载模型信息
        model_info = joblib.load('../cnn_model_info.pkl')

        # 加载Keras模型
        model = tf.keras.models.load_model('../cnn_model.h5')
        scaler = model_info['scaler']
        label_encoder = model_info['label_encoder']
        input_shape = model_info['input_shape']

        print("CNN模型加载成功！")
        print(f"输入形状: {input_shape}")
        print(f"标签类别: {label_encoder.classes_}")

        return model, scaler, label_encoder, input_shape

    except Exception as e:
        print(f"CNN模型加载失败: {e}")
        return None, None, None, None


def predict_with_cnn(model, scaler, label_encoder, input_shape, features):
    """使用CNN模型进行预测"""
    if model is None:
        print("错误: CNN模型未加载")
        return None, None

    try:
        # 将特征重塑为CNN输入格式 (50, 3)
        features_reshaped = features.reshape(1, 50, 3)

        # 标准化特征
        original_shape = features_reshaped.shape
        features_flattened = features_reshaped.reshape(-1, 3)
        features_scaled = scaler.transform(features_flattened)
        features_scaled = features_scaled.reshape(original_shape)

        # 预测
        predictions = model.predict(features_scaled, verbose=0)
        predicted_class_idx = np.argmax(predictions[0])
        probabilities = predictions[0]

        # 转换回原始标签
        predicted_class = label_encoder.inverse_transform([predicted_class_idx])[0]

        return [predicted_class], probabilities

    except Exception as e:
        print(f"CNN预测过程中出错: {e}")
        return None, None