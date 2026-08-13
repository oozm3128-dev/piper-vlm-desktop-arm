from setuptools import setup
import os
from glob import glob

package_name = 'piper_vlm_bringup'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    entry_points={'console_scripts': [
        'send_command = piper_vlm_bringup.send_command:main',
            'control_panel = piper_vlm_bringup.control_panel:main',
    ]},
)
