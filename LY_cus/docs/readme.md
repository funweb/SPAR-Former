# 安装必要的依赖
# 构建环境
## 导出环境
conda env export > paddledetection_attr.yaml
# pip freeze > paddledetection_attr.txt
pip list --format=freeze > paddledetection_attr.txt

## 安装环境
conda env create -f paddledetection_attr.yaml
conda activate paddledetection_attr
pip install -r paddledetection_attr.txt -f https://www.paddlepaddle.org.cn/whl/linux/mkl/avx/stable.html

