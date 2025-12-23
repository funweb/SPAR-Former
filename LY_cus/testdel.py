def sort_dict(dict, sort_order):
  """
  对字典进行自定义排序

  Args:
    dict: 要排序的字典
    sort_order: 排序顺序

  Returns:
    排序后的字典
  """

  # 将排序顺序转换为列表
  if isinstance(sort_order, str):
    sort_order = sort_order.split(",")

  # 使用 operator.itemgetter() 获取字典的键
  def sort_function(item):
    return sort_order.index(item[0])

  return sorted(dict.items(), key=sort_function)


# 测试
dict = {'CropImage': {'size': 256}, 'DecodeImage': {'channel_first': False, 'to_rgb': True}, 'NormalizeImage': {'mean': [...], 'order': None, 'scale': '1.0/255.0', 'std': [...]}, 'ResizeImage': {'resize_short': 292}, 'ToCHWImage': None}

# 排序顺序
sort_order = ["DecodeImage", "ResizeImage", "CropImage", "NormalizeImage", "ToCHWImage"]

# 排序
sorted_dict = sort_dict(dict, sort_order)

# 打印排序后的字典
print(sorted_dict)
