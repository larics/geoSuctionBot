from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():

    dry_run_arg = DeclareLaunchArgument(
        'dry_run', default_value='false',
        description='Plan only, do not move robot')

    arm_node = Node(
        package='ur_suctionbot',
        executable='arm_node.py',
        name='arm_node',
        parameters=[{
            'dry_run':                LaunchConfiguration('dry_run'),
            'hover_height':           0.05,
            'descent_speed':          0.3,
            'between_grasps_wait':    0.5,
            'descent_timeout':        12.0,
            'stop_tolerance':         0.005,
            'trajectory_speed_scale': 0.35,
            'ft_contact_force_n':     4.0,
        }],
        output='screen',
    )

    return LaunchDescription([
        dry_run_arg,
        TimerAction(period=2.0, actions=[arm_node]),
    ])