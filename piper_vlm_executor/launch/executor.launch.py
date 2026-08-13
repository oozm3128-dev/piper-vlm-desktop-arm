from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        Node(
            package='piper_vlm_executor',
            executable='skill_executor',
            name='skill_executor',
            output='screen',
            parameters=[{
                'grasp_offset_z': 0.15,
                'grasp_height': 0.02,
                'execution_speed': 50,
            }],
        ),
    ])
