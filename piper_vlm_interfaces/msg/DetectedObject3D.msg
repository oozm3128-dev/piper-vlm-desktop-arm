# 3D 检测物体消息
string category          # 物体类别
float32 confidence       # 置信度
float32 x                # 3D 坐标 X (m)
float32 y                # 3D 坐标 Y (m)
float32 z                # 3D 坐标 Z (m)
float32 size_x           # 物体尺寸 X (m)
float32 size_y           # 物体尺寸 Y (m)
float32 size_z           # 物体尺寸 Z (m)
int32[] mask_x           # 分割掩码像素 X 坐标
int32[] mask_y           # 分割掩码像素 Y 坐标
