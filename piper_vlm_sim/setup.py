from setuptools import setup
import os
from glob import glob

package_name = 'piper_vlm_sim'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', ['config/sim_params.yaml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Piper VLM Team',
    maintainer='Piper VLM Team',
    description='MuJoCo simulation for Piper VLM system (MoveIt2 mode)',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'mujoco_sim = piper_vlm_sim.mujoco_sim_node:main',
            'moveit_bridge = piper_vlm_sim.moveit_bridge_node:main',
        ],
    },
)
