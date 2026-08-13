from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        Node(
            package='piper_vlm_perception',
            executable='perception',
            name='perception_node',
            output='screen',
            parameters=[{
                'model_path': 'yolov8n-seg.pt',
                'confidence': 0.5,
                'detection_rate': 2.0,
            }],
        ),
    ])
