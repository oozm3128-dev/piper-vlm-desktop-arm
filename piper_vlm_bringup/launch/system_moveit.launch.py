#!/usr/bin/env python3
"""Piper VLM System with MoveIt2 Integration Launch File

NOTE: URDF already defines world->base_link as identity (z=0).
Do NOT add a static_transform_publisher for world->base_link.
"""
import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder


def launch_with_moveit(context, *args, **kwargs):
    api_key = LaunchConfiguration('api_key').perform(context)
    if not api_key:
        api_key = os.environ.get('DASHSCOPE_API_KEY', '')

    use_viewer = LaunchConfiguration('use_viewer').perform(context)
    use_rviz = LaunchConfiguration('use_rviz').perform(context)
    use_perception = LaunchConfiguration('use_perception').perform(context)
    use_vla = LaunchConfiguration('use_vla').perform(context)
    model_path = LaunchConfiguration('model_path').perform(context)
    vla_model_path = LaunchConfiguration('vla_model_path').perform(context)

    wslg_env = {
        'DISPLAY': os.environ.get('DISPLAY', ':0'),
        'XDG_RUNTIME_DIR': os.environ.get('XDG_RUNTIME_DIR', '/mnt/wslg/runtime-dir'),
        'WAYLAND_DISPLAY': os.environ.get('WAYLAND_DISPLAY', 'wayland-0'),
    }

    moveit_config = MoveItConfigsBuilder(
        "piper", package_name="piper_with_gripper_moveit"
    ).to_moveit_configs()

    nodes = []

    # 1. Robot State Publisher (publishes TF from URDF, including world->base_link)
    nodes.append(Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='screen',
        parameters=[moveit_config.robot_description, {'use_sim_time': True}],
    ))

    # 2. MoveIt2 Move Group
    nodes.append(Node(
        package='moveit_ros_move_group',
        executable='move_group',
        name='move_group',
        output='screen',
        parameters=[
            moveit_config.to_dict(),
            {
                'publish_robot_description_semantic': True,
                'allow_trajectory_execution': False,  # Bridge executes, not MoveIt2
                'publish_monitored_planning_scene': True,
                'publish_planning_scene': True,
                'publish_geometry_updates': True,
                'publish_state_updates': True,
                'publish_transforms_updates': True,
                'monitor_dynamics': False,
                'use_sim_time': True,
            },
        ],
    ))

    # NOTE: Do NOT add static_transform_publisher for world->base_link!
    # The URDF already defines: <link name="world"/> + <joint fixed_base_joint type="fixed">
    #   <parent link="world"/> <child link="base_link"/>
    # robot_state_publisher handles this automatically.

    # 3. MuJoCo Simulation
    nodes.append(Node(
        package='piper_vlm_sim',
        executable='mujoco_sim',
        name='piper_mujoco_sim',
        output='screen',
        parameters=[{
            'use_viewer': use_viewer == 'true',
            'render_width': 640,
            'render_height': 480,
            'control_rate': 100.0,
            'use_moveit': True,
        }],
        additional_env=wslg_env,
    ))

    # 4. MoveIt Bridge
    nodes.append(Node(
        package='piper_vlm_sim',
        executable='moveit_bridge',
        name='moveit_bridge',
        output='screen',
        parameters=[{
            'planning_group': 'arm',
            'planner_id': 'RRTConnectkConfigDefault',
            'planning_time': 5.0,
            'execution_rate': 50.0,
            'max_velocity_scale': 0.3,
        }],
    ))

    # 5. Perception Node (vision pipeline - disabled by default, enable with use_perception:=true)
    if use_perception == 'true':
        nodes.append(Node(
            package='piper_vlm_perception',
            executable='perception',
            name='perception_node',
            output='screen',
            parameters=[{
                'model_path': model_path,
                'confidence': 0.3,
                'detection_rate': 1.0,
                'vlm_api_key': api_key,
                'vlm_api_url': 'https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions',
                'vlm_model': 'qwen-vl-max',
            }],
        ))

    # 6. VLM Planner
    nodes.append(Node(
        package='piper_vlm_planner',
        executable='vlm_planner',
        name='vlm_planner',
        output='screen',
        parameters=[{
            'api_key': api_key,
            'api_url': 'https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions',
            'model': 'qwen-vl-max',
        }],
    ))

    # 7. Skill Executor
    nodes.append(Node(
        package='piper_vlm_executor',
        executable='skill_executor',
        name='skill_executor',
        output='screen',
        parameters=[{
            'grasp_offset_z': 0.06,
            'grasp_height': 0.00,
            'execution_speed': 50,
            'use_moveit': True,
            'moveit_timeout': 15.0,
        }],
    ))

    # 8. VLA Node (OpenVLA - vision-language-action, disabled by default, enable with use_vla:=true)
    if use_vla == 'true':
        nodes.append(Node(
            package='piper_vlm_vla',
            executable='vla_node',
            name='vla_node',
            output='screen',
            parameters=[{
                'model_path': vla_model_path,
                'unnorm_key': 'bridge_orig',
                'enable_vla_control': True,
                'max_steps': 5,
                'respond_to_user_command': False,  # VLA standby: 不与 skill_executor 抢指令，vla_trigger 显式触发
            }],
        ))

    # 9. Optional RViz
    if use_rviz == 'true':
        rviz_config = str(moveit_config.package_path / 'config' / 'moveit.rviz')
        nodes.append(Node(
            package='rviz2', executable='rviz2', name='rviz2',
            output='screen', arguments=['-d', rviz_config],
            parameters=[
                moveit_config.planning_pipelines,
                moveit_config.robot_description_kinematics,
                moveit_config.robot_description,
                {'use_sim_time': True},
            ],
        ))

    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('api_key', default_value='',
            description='DashScope API Key'),
        DeclareLaunchArgument('use_viewer', default_value='false',
            description='Start MuJoCo viewer window'),
        DeclareLaunchArgument('use_rviz', default_value='false',
            description='Start RViz2'),
        DeclareLaunchArgument('use_perception', default_value='true',
            description='Start perception node (vision pipeline, disabled by default)'),
        DeclareLaunchArgument('use_vla', default_value='true',
            description='Start VLA node (OpenVLA vision-language-action, default enabled)'),
        DeclareLaunchArgument('model_path', default_value='yolov8n-seg.pt',
            description='YOLO model path'),
        DeclareLaunchArgument('vla_model_path', default_value='',
            description='OpenVLA model path'),
        OpaqueFunction(function=launch_with_moveit),
    ])
