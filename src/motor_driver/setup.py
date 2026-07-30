from setuptools import find_packages, setup

package_name = 'motor_driver'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='ubuntu',
    maintainer_email='ubuntu@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'M2006 = motor_driver.M2006:main',
            'xmotor_controller = motor_driver.Xmotor_Controller:main',
            'ymotor_controller = motor_driver.Ymotor_Controller:main',
            'zmotor_controller = motor_driver.Zmotor_Controller:main',
            'fake_hardware = motor_driver.fake_hardware:main',
            'traj_controller = motor_driver.traj_controller:main',
            'servo_controller = motor_driver.servo_controller:main',
        ],
    },
)
