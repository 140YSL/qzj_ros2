from setuptools import find_packages, setup

package_name = 'traj'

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
    maintainer='ysl',
    maintainer_email='16812171+yan-shilin140@user.noreply.gitee.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'fixed_traj = traj.fixed_traj:main',
            'auto_traj = traj.auto_traj:main',
            'smooth_traj = traj.smooth_traj:main',
            'fixed_traj_smooth_no_servo = traj.fixed_traj_smooth_no_servo:main',
        ],
    },
)
