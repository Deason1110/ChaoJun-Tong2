import sys
import torch
import cv2
from PyQt5.QtWidgets import QApplication, QWidget, QLabel, QVBoxLayout, QHBoxLayout, QPushButton, QFileDialog
from PyQt5.QtGui import QPixmap, QFont, QImage
from PyQt5.QtCore import Qt, QTimer
from PIL import Image, ImageDraw, ImageFont
import numpy as np


class HelmetDetectionApp(QWidget):
    def __init__(self):
        super().__init__()
        # ================= 界面初始化 =================
        self.setWindowTitle("基于YOLOv5的电动摩托车头盔识别系统")
        self.setGeometry(100, 100, 1200, 800)

        # 设置全局字体
        font = QFont("Microsoft YaHei", 12)

        # ================= 主布局 =================
        main_layout = QVBoxLayout()
        self.setLayout(main_layout)

        # ================= 图像显示区域 =================
        image_layout = QHBoxLayout()
        main_layout.addLayout(image_layout)

        # 原始图像显示
        self.original_label = QLabel("原始画面", self)
        self.original_label.setAlignment(Qt.AlignCenter)
        self.original_label.setStyleSheet("border: 3px solid #4CAF50; border-radius: 15px; padding: 10px;")
        image_layout.addWidget(self.original_label)

        # 检测结果显示
        self.result_label = QLabel("检测结果", self)
        self.result_label.setAlignment(Qt.AlignCenter)
        self.result_label.setStyleSheet("border: 3px solid #008CBA; border-radius: 15px; padding: 10px;")
        image_layout.addWidget(self.result_label)

        # ================= 控制按钮区域 =================
        button_layout = QHBoxLayout()
        main_layout.addLayout(button_layout)

        self.upload_image_btn = QPushButton("选择图片", self)
        self.upload_image_btn.setStyleSheet("""
            QPushButton {
                background-color: #4CAF50;
                color: white;
                border-radius: 15px;
                padding: 15px;
                min-width: 120px;
            }
            QPushButton:hover { background-color: #45a049; }
        """)
        self.upload_image_btn.clicked.connect(self.load_image)
        button_layout.addWidget(self.upload_image_btn)

        self.upload_video_btn = QPushButton("选择视频", self)
        self.upload_video_btn.setStyleSheet("""
            QPushButton {
                background-color: #FF5722;
                color: white;
                border-radius: 15px;
                padding: 15px;
                min-width: 120px;
            }
            QPushButton:hover { background-color: #e64a19; }
        """)
        self.upload_video_btn.clicked.connect(self.load_video)
        button_layout.addWidget(self.upload_video_btn)

        # ================= 状态显示区域 =================
        self.status_label = QLabel("就绪状态：等待输入", self)
        self.status_label.setFont(QFont("Microsoft YaHei", 14, QFont.Bold))
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setStyleSheet("""
            background-color: #607D8B;
            color: white;
            border-radius: 15px;
            padding: 20px;
        """)
        main_layout.addWidget(self.status_label)

        # ================= 模型初始化 =================
        self.class_names = ['With Helmet', 'Without Helmet']
        self.model = torch.hub.load('ultralytics/yolov5', 'custom', path='best.pt')  # 替换为你的权重路径
        self.model.conf = 0.5  # 置信度阈值
        self.model.iou = 0.45  # NMS IoU阈值

        # ================= 视频处理相关 =================
        self.video_cap = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.process_video_frame)
        self.current_frame = None

    def load_image(self):
        """加载图片文件"""
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择图片", "",
            "图像文件 (*.jpg *.jpeg *.png *.bmp);;所有文件 (*)",
            options=options
        )

        if file_path:
            # 显示原始图片
            self.show_image(file_path, self.original_label)
            # 进行推理
            self.detect_image(file_path)

    def load_video(self):
        """加载视频文件"""
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择视频", "",
            "视频文件 (*.mp4 *.avi *.mov);;所有文件 (*)",
            options=options
        )

        if file_path:
            self.video_cap = cv2.VideoCapture(file_path)
            if not self.video_cap.isOpened():
                self.update_status("错误：无法打开视频文件", "#D32F2F")
                return

            self.timer.start(200)  # 33 FPS
            self.update_status("视频检测运行中...", "#388E3C")

    def detect_image(self, img_path):
        """执行图像检测"""
        try:
            # 使用YOLOv5进行推理
            results = self.model(img_path)

            # 获取检测结果并渲染
            rendered_img = self.render_detections(results)

            # 显示处理后的图像
            self.show_image(rendered_img, self.result_label)

            # 统计检测结果
            detections = results.pandas().xyxy[0]
            num_detections = len(detections)
            self.update_status(f"检测完成：发现{num_detections}个目标", "#1976D2")

        except Exception as e:
            self.update_status(f"检测错误：{str(e)}", "#D32F2F")

    def process_video_frame(self):
        """处理视频帧"""
        ret, frame = self.video_cap.read()
        if not ret:
            self.timer.stop()
            self.video_cap.release()
            self.update_status("视频处理完成", "#388E3C")
            return

        # 转换颜色空间 BGR -> RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # 执行推理
        results = self.model(rgb_frame)

        # 渲染检测结果
        rendered_frame = self.render_detections(results)

        # 显示结果
        self.show_image(rgb_frame, self.original_label)
        self.show_image(rendered_frame, self.result_label)


    # def render_detections(self, results):
    #     """渲染检测结果"""
    #     # 获取原始图像
    #     img_array = results.ims[0]  # 获取原始图像数组
    #     pil_img = Image.fromarray(img_array)
    #     draw = ImageDraw.Draw(pil_img)
    #
    #     try:
    #         font = ImageFont.truetype("arial.ttf", 20)
    #     except:
    #         font = ImageFont.load_default()
    #
    #     # 获取检测结果数据
    #     detections = results.pandas().xyxy[0]
    #
    #     # 绘制每个检测结果
    #     for _, detection in detections.iterrows():
    #         xmin, ymin, xmax, ymax = detection[['xmin', 'ymin', 'xmax', 'ymax']]
    #         conf = detection['confidence']
    #         cls = detection['class']
    #
    #         # 根据类别选择不同颜色
    #         color = "#00FF00" if cls == 0 else "#FF0000"  # 戴头盔绿色，不戴红色
    #
    #         # 绘制边界框
    #         draw.rectangle([xmin, ymin, xmax, ymax], outline=color, width=3)
    #
    #         # 准备标签文本
    #         label = f"{self.class_names[int(cls)]} {conf:.2f}"
    #
    #         # 获取文本尺寸
    #         text_bbox = draw.textbbox((0, 0), label, font=font)
    #         text_width = text_bbox[2] - text_bbox[0]
    #         text_height = text_bbox[3] - text_bbox[1]
    #
    #         # 绘制文本背景
    #         draw.rectangle(
    #             [xmin, ymin, xmin + text_width, ymin + text_height],
    #             fill=color
    #         )
    #
    #         # 绘制文本
    #         draw.text((xmin, ymin), label, fill="white", font=font)
    #
    #     return pil_img


    def render_detections(self, results):
        """渲染检测结果"""
        # 直接使用YOLOv5的渲染结果，不再额外绘制
        rendered_img = np.squeeze(results.render())
        return Image.fromarray(rendered_img)

    def show_image(self, img_src, label_widget):
        """显示图像到指定标签"""
        if isinstance(img_src, str):  # 文件路径
            pixmap = QPixmap(img_src)
        elif isinstance(img_src, Image.Image):  # PIL图像
            pixmap = QPixmap.fromImage(
                QImage(img_src.tobytes(), img_src.width, img_src.height,
                       img_src.width * 3, QImage.Format_RGB888))
        else:  # numpy数组
            height, width, channel = img_src.shape
            bytes_per_line = 3 * width
            q_img = QImage(img_src.data, width, height, bytes_per_line, QImage.Format_RGB888)
            pixmap = QPixmap.fromImage(q_img)

        # 保持宽高比缩放
        scaled_pixmap = pixmap.scaled(
            640, 640, Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        label_widget.setPixmap(scaled_pixmap)

    def update_status(self, message, color="#607D8B"):
        """更新状态栏"""
        self.status_label.setText(message)
        self.status_label.setStyleSheet(f"""
            background-color: {color};
            color: white;
            border-radius: 15px;
            padding: 20px;
        """)

    def closeEvent(self, event):
        """关闭事件处理"""
        if self.video_cap and self.video_cap.isOpened():
            self.video_cap.release()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = HelmetDetectionApp()
    window.show()
    sys.exit(app.exec_())