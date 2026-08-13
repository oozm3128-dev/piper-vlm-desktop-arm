from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('api_key', default_value=''),
        Node(
            package='piper_vlm_planner',
            executable='vlm_planner',
            name='vlm_planner',
            output='screen',
            parameters=[{
                'api_key': LaunchConfiguration('api_key'),
                'model': 'qwen-vl-max',
            }],
        ),
    ])
