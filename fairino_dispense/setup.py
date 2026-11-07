from glob import glob
import os

from setuptools import setup

package_name = 'fairino_dispense'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='jet',
    maintainer_email='hwkorea2011@gmail.com',
    description='FR5 제어박스 DO로 ML-6000X 디스펜서를 ON/OFF 하는 노드',
    license='TODO: License declaration',
    entry_points={
        'console_scripts': [
            'dispense_node = fairino_dispense.dispense_node:main',
        ],
    },
)
