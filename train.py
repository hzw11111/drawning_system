#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
泳姿识别LSTM神经网络训练程序 - Keras实现
适用于电脑端高性能实时预测系统
"""

import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks, optimizers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import warnings
import joblib
import json
from collections import Counter

warnings.filterwarnings("ignore")

# 创建bin目录
BIN_DIR = "bin"
if not os.path.exists(BIN_DIR):
    os.makedirs(BIN_DIR)

# GPU配置
print("=== GPU配置 ===")
gpus = tf.config.experimental.list_physical_devices("GPU")
if gpus:
    try:
        # 启用内存增长
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"检测到 {len(gpus)} 个GPU")
        print(f"GPU设备: {[gpu.name for gpu in gpus]}")
    except RuntimeError as e:
        print(f"GPU配置错误: {e}")
else:
    print("未检测到GPU，将使用CPU训练")


class SwimmingDataLoader:
    """泳姿数据加载器"""

    def __init__(self, data_dir="archive"):
        self.data_dir = data_dir
        self.pose_mapping = {
            "00 Bras": 0,  # 蛙泳
            "01 Batterfly": 1,  # 蝶泳
            "02 Kroli na spine L": 2,  # 仰泳左侧
            "03 Kroli na spine R": 3,  # 仰泳右侧
            "04 Kroli na grudi L": 4,  # 自由泳左侧
            "05 Kroli na grudi R": 5,  # 自由泳右侧
            "06 Kuvirok": 6,  # 滚翻
            "07 Povorot": 7,  # 转身
            "08 Ottalkivanie": 8,  # 蹬壁
            "09 Prijki( .tumba)": 9,  # 边上技术动作
        }
        self.class_names = [
            "蛙泳",
            "蝶泳",
            "仰泳左侧",
            "仰泳右侧",
            "自由泳左侧",
            "自由泳右侧",
            "滚翻",
            "转身",
            "蹬壁",
            "边上技术动作",
        ]

    def load_csv_file(self, file_path):
        """加载单个CSV文件"""
        try:
            df = pd.read_csv(file_path)
            # 移除时间戳列，只保留传感器数据
            data = df.drop(["hh:mm:ss.ms"], axis=1).values

            # 处理缺失值（磁力计数据可能为0）
            # 将0值替换为该列的中位数
            for i in range(data.shape[1]):
                zero_mask = data[:, i] == 0
                if np.any(zero_mask):
                    non_zero_values = data[~zero_mask, i]
                    if len(non_zero_values) > 0:
                        median_val = np.median(non_zero_values)
                        data[zero_mask, i] = median_val

            return data
        except Exception as e:
            print(f"加载文件 {file_path} 时出错: {e}")
            return None

    def create_sequences(self, data, sequence_length=606, step_size=303):
        """将数据分割成序列（保持原始长度，减少步长以增加样本）"""
        sequences = []
        if len(data) < sequence_length:
            return sequences

        for i in range(0, len(data) - sequence_length + 1, step_size):
            sequence = data[i : i + sequence_length]
            sequences.append(sequence)

        return sequences

    def load_all_data(self, sequence_length=606, step_size=303):
        """加载所有数据"""
        all_sequences = []
        all_labels = []
        file_count = 0

        print("开始加载数据...")

        for pose_name, label in tqdm(self.pose_mapping.items(), desc="加载泳姿类别"):
            pose_dir = os.path.join(self.data_dir, pose_name)

            if not os.path.exists(pose_dir):
                print(f"目录不存在: {pose_dir}")
                continue

            csv_files = [f for f in os.listdir(pose_dir) if f.endswith(".csv")]

            for csv_file in csv_files:
                file_path = os.path.join(pose_dir, csv_file)
                data = self.load_csv_file(file_path)

                if data is not None:
                    # 创建序列
                    sequences = self.create_sequences(data, sequence_length, step_size)

                    for sequence in sequences:
                        all_sequences.append(sequence)
                        all_labels.append(label)

                    file_count += 1

        print(f"总共加载了 {file_count} 个文件，生成 {len(all_sequences)} 个序列")
        return np.array(all_sequences), np.array(all_labels)

    def get_data_statistics(self, sequences, labels):
        """获取数据统计信息"""
        print("\n=== 数据统计信息 ===")
        print(f"总序列数: {len(sequences)}")
        print(f"序列形状: {sequences[0].shape}")
        print(f"序列长度: {sequences[0].shape[0]}")
        print(f"特征维度: {sequences[0].shape[1]}")

        # 类别分布
        label_counts = Counter(labels)
        print("\n类别分布:")
        for label, count in sorted(label_counts.items()):
            print(f"  {self.class_names[label]}: {count} 个序列")

        # 数据范围
        all_data = sequences.reshape(-1, sequences.shape[-1])
        print(f"\n数据范围:")
        print(f"  最小值: {np.min(all_data, axis=0)}")
        print(f"  最大值: {np.max(all_data, axis=0)}")
        print(f"  均值: {np.mean(all_data, axis=0)}")
        print(f"  标准差: {np.std(all_data, axis=0)}")


class ModelBuilder:
    """模型构建器"""

    def __init__(self, input_shape=(606, 9), num_classes=10):
        self.input_shape = input_shape
        self.num_classes = num_classes

    def build_bidirectional_lstm(self, hidden_size=256, num_layers=3, dropout=0.4):
        """构建双向LSTM模型"""
        model = models.Sequential()

        # 第一层双向LSTM
        model.add(
            layers.Bidirectional(
                layers.LSTM(hidden_size, return_sequences=True, dropout=dropout),
                input_shape=self.input_shape,
            )
        )

        # 中间层LSTM
        for i in range(num_layers - 2):
            model.add(
                layers.Bidirectional(
                    layers.LSTM(hidden_size, return_sequences=True, dropout=dropout)
                )
            )

        # 最后一层LSTM
        model.add(
            layers.Bidirectional(
                layers.LSTM(hidden_size, return_sequences=False, dropout=dropout)
            )
        )

        # 注意力机制
        model.add(layers.Dense(hidden_size * 2, activation="relu"))
        model.add(layers.Dropout(dropout))

        # 分类器
        model.add(layers.Dense(hidden_size, activation="relu"))
        model.add(layers.Dropout(dropout))
        model.add(layers.Dense(self.num_classes, activation="softmax"))

        return model

    def build_cnn_lstm_hybrid(self, sequence_length=606, num_classes=10):
        """构建CNN-LSTM混合模型"""
        model = models.Sequential()

        # CNN特征提取
        model.add(
            layers.Conv1D(
                64,
                7,
                padding="same",
                activation="relu",
                input_shape=(sequence_length, 9),
            )
        )
        model.add(layers.BatchNormalization())
        model.add(layers.MaxPooling1D(2))
        model.add(layers.Dropout(0.2))

        model.add(layers.Conv1D(128, 5, padding="same", activation="relu"))
        model.add(layers.BatchNormalization())
        model.add(layers.MaxPooling1D(2))
        model.add(layers.Dropout(0.2))

        model.add(layers.Conv1D(256, 3, padding="same", activation="relu"))
        model.add(layers.BatchNormalization())
        model.add(layers.MaxPooling1D(2))
        model.add(layers.Dropout(0.3))

        # LSTM层
        model.add(layers.LSTM(128, return_sequences=True, dropout=0.3))
        model.add(layers.LSTM(64, return_sequences=False, dropout=0.3))

        # 分类器
        model.add(layers.Dense(64, activation="relu"))
        model.add(layers.Dropout(0.4))
        model.add(layers.Dense(num_classes, activation="softmax"))

        return model

    def build_transformer_model(
        self,
        input_shape=(606, 9),
        num_classes=10,
        d_model=256,
        num_heads=8,
        num_layers=4,
    ):
        """构建Transformer模型"""
        inputs = layers.Input(shape=input_shape)

        # 输入投影
        x = layers.Dense(d_model)(inputs)

        # 位置编码
        positions = tf.range(start=0, limit=input_shape[0], delta=1)
        position_embedding = layers.Embedding(
            input_dim=input_shape[0], output_dim=d_model
        )(positions)
        x = x + position_embedding

        # Transformer编码器层
        for _ in range(num_layers):
            # 多头注意力
            attention_output = layers.MultiHeadAttention(
                num_heads=num_heads, key_dim=d_model // num_heads
            )(x, x)
            x = layers.Add()([x, attention_output])
            x = layers.LayerNormalization()(x)

            # 前馈网络
            ffn_output = layers.Dense(d_model * 4, activation="relu")(x)
            ffn_output = layers.Dense(d_model)(ffn_output)
            x = layers.Add()([x, ffn_output])
            x = layers.LayerNormalization()(x)

        # 全局平均池化
        x = layers.GlobalAveragePooling1D()(x)

        # 分类器
        x = layers.Dense(d_model // 2, activation="relu")(x)
        x = layers.Dropout(0.3)(x)
        outputs = layers.Dense(num_classes, activation="softmax")(x)

        model = models.Model(inputs=inputs, outputs=outputs)
        return model


class TrainingManager:
    """训练管理器"""

    def __init__(self, model, class_names):
        self.model = model
        self.class_names = class_names
        self.history = None

    def train(
        self,
        X_train,
        y_train,
        X_val,
        y_val,
        learning_rate=0.001,
        epochs=100,
        batch_size=32,
        patience=15,
    ):
        """训练模型"""
        # 编译模型
        self.model.compile(
            optimizer=optimizers.Adam(learning_rate=learning_rate),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

        # 回调函数
        callback_list = [
            callbacks.EarlyStopping(
                monitor="val_accuracy",
                patience=patience,
                restore_best_weights=True,
                verbose=1,
            ),
            callbacks.ReduceLROnPlateau(
                monitor="val_accuracy", factor=0.5, patience=8, min_lr=1e-6, verbose=1
            ),
            callbacks.ModelCheckpoint(
                os.path.join(BIN_DIR, "best_model.keras"),
                monitor="val_accuracy",
                save_best_only=True,
                verbose=1,
            ),
        ]

        # 训练
        print("开始训练...")
        self.history = self.model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callback_list,
            verbose=1,
        )

        # 保存训练历史
        with open(os.path.join(BIN_DIR, "training_history.json"), "w") as f:
            json.dump(self.history.history, f, indent=2)

        return max(self.history.history["val_accuracy"])

    def evaluate(self, X_test, y_test):
        """评估模型"""
        print("\n=== 评估模型 ===")

        # 预测
        y_pred_proba = self.model.predict(X_test, verbose=0)
        y_pred = np.argmax(y_pred_proba, axis=1)

        # 计算指标
        accuracy = accuracy_score(y_test, y_pred)

        print(f"测试准确率: {accuracy:.4f}")

        # 获取实际出现的类别
        unique_labels = np.unique(np.concatenate([y_test, y_pred]))
        actual_class_names = [self.class_names[i] for i in unique_labels]

        print("\n分类报告:")
        print(
            classification_report(
                y_test,
                y_pred,
                labels=unique_labels,
                target_names=actual_class_names,
                digits=4,
            )
        )

        # 绘制混淆矩阵
        self.plot_confusion_matrix(y_test, y_pred, unique_labels, actual_class_names)

        return accuracy, y_pred, y_test, y_pred_proba

    def plot_confusion_matrix(
        self, true_labels, predicted_labels, unique_labels=None, actual_class_names=None
    ):
        """绘制混淆矩阵"""
        if unique_labels is None:
            unique_labels = np.unique(np.concatenate([true_labels, predicted_labels]))
        if actual_class_names is None:
            actual_class_names = [self.class_names[i] for i in unique_labels]

        cm = confusion_matrix(true_labels, predicted_labels, labels=unique_labels)

        plt.figure(figsize=(12, 10))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=actual_class_names,
            yticklabels=actual_class_names,
        )
        plt.title("Confusion Matrix", fontsize=16)
        plt.ylabel("True Label", fontsize=12)
        plt.xlabel("Predicted Label", fontsize=12)
        plt.xticks(rotation=45, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(
            os.path.join(BIN_DIR, "confusion_matrix.png"), dpi=300, bbox_inches="tight"
        )
        plt.show()

    def plot_training_history(self):
        """绘制训练历史"""
        if self.history is None:
            print("没有训练历史数据")
            return

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))

        # 损失曲线
        ax1.plot(self.history.history["loss"], label="Training Loss", linewidth=2)
        ax1.plot(self.history.history["val_loss"], label="Validation Loss", linewidth=2)
        ax1.set_title("Model Loss", fontsize=14)
        ax1.set_xlabel("Epoch", fontsize=12)
        ax1.set_ylabel("Loss", fontsize=12)
        ax1.legend(fontsize=12)
        ax1.grid(True, alpha=0.3)

        # 准确率曲线
        ax2.plot(
            self.history.history["accuracy"], label="Training Accuracy", linewidth=2
        )
        ax2.plot(
            self.history.history["val_accuracy"],
            label="Validation Accuracy",
            linewidth=2,
        )
        ax2.set_title("Model Accuracy", fontsize=14)
        ax2.set_xlabel("Epoch", fontsize=12)
        ax2.set_ylabel("Accuracy", fontsize=12)
        ax2.legend(fontsize=12)
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(
            os.path.join(BIN_DIR, "training_history.png"), dpi=300, bbox_inches="tight"
        )
        plt.show()


class RealTimePredictor:
    """实时预测器"""

    def __init__(
        self,
        model_path="bin/best_model.keras",
        scaler_path="bin/scaler.pkl",
        sequence_length=606,
        class_names=None,
    ):
        self.sequence_length = sequence_length
        self.class_names = class_names or [
            "蛙泳",
            "蝶泳",
            "仰泳左侧",
            "仰泳右侧",
            "自由泳左侧",
            "自由泳右侧",
            "滚翻",
            "转身",
            "蹬壁",
            "边上技术动作",
        ]

        # 加载模型
        self.model = keras.models.load_model(model_path)
        print(f"模型已加载: {model_path}")

        # 加载标准化器
        self.scaler = joblib.load(scaler_path)
        print(f"标准化器已加载: {scaler_path}")

        # 数据缓冲区
        from collections import deque

        self.sensor_buffer = deque(maxlen=sequence_length)
        self.is_ready = False

    def add_sensor_data(self, sensor_values):
        """添加传感器数据"""
        if len(sensor_values) != 9:
            raise ValueError("传感器数据必须包含9个值")

        # 标准化
        scaled_values = self.scaler.transform([sensor_values])[0]
        self.sensor_buffer.append(scaled_values)

        if len(self.sensor_buffer) == self.sequence_length:
            self.is_ready = True

    def predict(self):
        """进行预测"""
        if not self.is_ready:
            return None, 0.0, [0.0] * len(self.class_names)

        # 准备输入数据
        sequence = np.array(self.sensor_buffer)
        input_data = sequence.reshape(1, self.sequence_length, 9)

        # 预测
        predictions = self.model.predict(input_data, verbose=0)[0]
        predicted_class = np.argmax(predictions)
        confidence = predictions[predicted_class]

        return predicted_class, confidence, predictions.tolist()

    def get_buffer_status(self):
        """获取缓冲区状态"""
        return len(self.sensor_buffer), self.sequence_length


def main():
    """主函数"""
    # 超参数
    SEQUENCE_LENGTH = 606  # 序列长度
    STEP_SIZE = 303  # 滑动窗口步长
    BATCH_SIZE = 32  # 批大小
    LEARNING_RATE = 0.001  # 学习率
    EPOCHS = 100  # 训练轮次
    HIDDEN_SIZE = 256  # LSTM隐藏层大小
    NUM_LAYERS = 3  # LSTM层数
    DROPOUT = 0.4  # Dropout率

    print("=== 泳姿识别LSTM训练程序 (Keras版本) ===")
    print(f"配置信息:")
    print(f"  序列长度: {SEQUENCE_LENGTH}")
    print(f"  滑动步长: {STEP_SIZE}")
    print(f"  批大小: {BATCH_SIZE}")
    print(f"  学习率: {LEARNING_RATE}")
    print(f"  隐藏层大小: {HIDDEN_SIZE}")
    print(f"  LSTM层数: {NUM_LAYERS}")

    # 1. 加载数据
    print("\n=== 步骤1: 加载数据 ===")
    data_loader = SwimmingDataLoader()
    sequences, labels = data_loader.load_all_data(SEQUENCE_LENGTH, STEP_SIZE)

    if len(sequences) == 0:
        print("没有加载到数据，请检查数据路径！")
        return

    # 显示数据统计信息
    data_loader.get_data_statistics(sequences, labels)

    # 2. 数据标准化
    print("\n=== 步骤2: 数据标准化 ===")
    original_shape = sequences.shape
    sequences_reshaped = sequences.reshape(-1, sequences.shape[-1])

    scaler = StandardScaler()
    sequences_scaled = scaler.fit_transform(sequences_reshaped)
    sequences = sequences_scaled.reshape(original_shape)

    # 保存标准化器
    joblib.dump(scaler, os.path.join(BIN_DIR, "scaler.pkl"))
    print(f"标准化器已保存为 '{os.path.join(BIN_DIR, 'scaler.pkl')}'")

    # 3. 数据分割
    print("\n=== 步骤3: 数据分割 ===")

    # 按类别分组分割以避免数据泄露
    unique_labels = np.unique(labels)
    train_indices = []
    test_indices = []

    for label in unique_labels:
        label_indices = np.where(labels == label)[0]
        n_train = int(len(label_indices) * 0.8)
        train_indices.extend(label_indices[:n_train])
        test_indices.extend(label_indices[n_train:])

    X_train = sequences[train_indices]
    y_train = labels[train_indices]
    X_test = sequences[test_indices]
    y_test = labels[test_indices]

    # 从训练集中分出验证集
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.15, random_state=42, stratify=y_train
    )

    print(f"训练集大小: {len(X_train)}")
    print(f"验证集大小: {len(X_val)}")
    print(f"测试集大小: {len(X_test)}")

    # 4. 构建模型
    print("\n=== 步骤4: 构建模型 ===")
    model_builder = ModelBuilder(input_shape=(SEQUENCE_LENGTH, 9), num_classes=10)

    # 选择模型架构
    print("选择模型架构:")
    print("1. 双向LSTM (推荐)")
    print("2. CNN-LSTM混合")
    print("3. Transformer")

    model_choice = input("请选择模型架构 (1-3，默认为1): ").strip() or "1"

    if model_choice == "1":
        model = model_builder.build_bidirectional_lstm(HIDDEN_SIZE, NUM_LAYERS, DROPOUT)
        print("使用双向LSTM模型")
    elif model_choice == "2":
        model = model_builder.build_cnn_lstm_hybrid(SEQUENCE_LENGTH)
        print("使用CNN-LSTM混合模型")
    elif model_choice == "3":
        model = model_builder.build_transformer_model((SEQUENCE_LENGTH, 9))
        print("使用Transformer模型")
    else:
        model = model_builder.build_bidirectional_lstm(HIDDEN_SIZE, NUM_LAYERS, DROPOUT)
        print("使用双向LSTM模型（默认）")

    # 显示模型结构
    print("\n模型结构:")
    model.summary()

    # 计算模型参数量
    total_params = model.count_params()
    print(f"模型参数总量: {total_params:,}")

    # 5. 训练模型
    print("\n=== 步骤5: 训练模型 ===")
    training_manager = TrainingManager(model, data_loader.class_names)
    best_val_acc = training_manager.train(
        X_train,
        y_train,
        X_val,
        y_val,
        learning_rate=LEARNING_RATE,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
    )

    # 6. 评估模型
    print("\n=== 步骤6: 评估模型 ===")
    test_acc, predictions, true_labels, probabilities = training_manager.evaluate(
        X_test, y_test
    )

    # 7. 绘制训练历史
    print("\n=== 步骤7: 绘制训练历史 ===")
    training_manager.plot_training_history()

    # 8. 保存配置
    print("\n=== 步骤8: 保存配置 ===")
    config = {
        "model_type": model_choice,
        "input_shape": (SEQUENCE_LENGTH, 9),
        "hidden_size": HIDDEN_SIZE,
        "num_layers": NUM_LAYERS,
        "num_classes": 10,
        "dropout": DROPOUT,
        "sequence_length": SEQUENCE_LENGTH,
        "class_names": data_loader.class_names,
        "best_val_accuracy": best_val_acc,
        "test_accuracy": test_acc,
    }

    with open(os.path.join(BIN_DIR, "model_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    print(f"模型配置已保存为 '{os.path.join(BIN_DIR, 'model_config.json')}'")

    # 9. 演示实时预测
    print("\n=== 步骤9: 实时预测演示 ===")
    predictor = RealTimePredictor(
        model_path=os.path.join(BIN_DIR, "best_model.keras"),
        scaler_path=os.path.join(BIN_DIR, "scaler.pkl"),
        sequence_length=SEQUENCE_LENGTH,
        class_names=data_loader.class_names,
    )

    # 使用测试数据演示
    demo_data = X_test[0]  # 取第一个测试样本
    for i, sensor_values in enumerate(demo_data):
        predictor.add_sensor_data(sensor_values.tolist())

        current, total = predictor.get_buffer_status()
        if current % 100 == 0:
            print(f"缓冲进度: {current}/{total}")

    # 最终预测
    predicted_class, confidence, all_probs = predictor.predict()
    print(f"\n演示预测结果:")
    print(f"预测泳姿: {data_loader.class_names[predicted_class]}")
    print(f"置信度: {confidence:.4f}")

    print("\n=== 训练完成 ===")
    print(f"最佳验证准确率: {best_val_acc:.4f}")
    print(f"测试准确率: {test_acc:.4f}")
    print("模型已保存，可以用于实时预测系统！")


if __name__ == "__main__":
    main()
