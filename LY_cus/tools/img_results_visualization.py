import cv2
import numpy as np
import os

def resize_image(img, width, height):
  """
  调整图片大小

  Args:
    img: 图片
    width: 调整后的宽度
    height: 调整后的高度

  Returns:
    调整大小后的图片
  """

  # 获取图片的宽度和高度
  # print(f"origin img.shape: {img.shape}")
  w, h = img.shape[1], img.shape[0]

  # 计算缩放比例
  scale = max(width / w, height / h)

  # 创建缩放后的图像
  resized_img = cv2.resize(img, dsize=(int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
  
  # print(f"resized_img.shape: {resized_img.shape}")

  return resized_img


def draw_attributes(img_path, attributes, output_path):
  """
  绘制行人属性

  Args:
    img: 图片
    attributes: 行人属性列表，例如 ["male", "wearing_hat", "carrying_bag"]

  Returns:
    绘制了行人属性的图片
  """

  img = cv2.imread(img_path)
  
  # 调整图片大小
  img = resize_image(img, 200 * 4, 400 * 4)

  # 初始化画笔
  font = cv2.FONT_HERSHEY_SIMPLEX
  font_size = 1.6
  color = (252, 252, 252)
  thickness = 2

  # 计算文字位置
  # x, y = (img.shape[1] - 200, img.shape[0] - 100)
  init_x, init_y = (20, 80)
  
  # 遍历行人属性
  for idx, attribute in enumerate(attributes):
    y = 60 * idx + init_y
    # 计算文字背景颜色
    # background_color = int(img[y:y + 60, init_x:init_x + int(font_size), :].mean(axis=2))
    print(f"img_path: {img_path}, img.shape: {img.shape}, y: {y}, init_x: {init_x}")
    background_color = int(img[min(y, img.shape[0]-2):min(y + 60, img.shape[0]-1), init_x:init_x + 20, :].mean())

    # 如果文字背景颜色与文字颜色一致，则使用随机颜色
    if background_color > 180:
      # color = (np.random.randint(0, 255), np.random.randint(0, 255), np.random.randint(0, 255))
      color = (0, 0, 0)
      # color = (255, 255, 255)

    # 绘制文字
    cv2.putText(img, attribute, (init_x, y), font, font_size, color, thickness)
    
    # 显示图片
    # cv2.imshow("Image", img)
  
  if not os.path.exists(os.path.dirname(output_path)):
    os.makedirs(os.path.dirname(output_path))
  cv2.imwrite(output_path, img)
  print(f"save img to {output_path}")

  cv2.waitKey(0)

  return img


if __name__ == "__main__":
  # 测试
  img_path = "/home/musk/project/code/Paddle_attribute/PaddleClas/deploy/images/PULC/person_attribute/0088_c5s3_077212_03.jpg"

  attributes = [
    "male", "wearing_hat", "carrying_bag", 
    "male", "wearing_hat", "carrying_bag", 
    "male", "wearing_hat", "carrying_bag", 
    "male", "wearing_hat", "carrying_bag", 
    "male", "wearing_hat", "carrying_bag", 
    "male", "wearing_hat", "carrying_bag",  
    "male", "wearing_hat", "carrying_bag",  
    "male", "wearing_hat", "carrying_bag",
    ]

  # 绘制行人属性
  img = draw_attributes(img_path, attributes, output_path="LY_cus/output.png")