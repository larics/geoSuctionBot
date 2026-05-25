import os
from launch import LaunchDescription
from launch.actions import TimerAction, IncludeLaunchDescription, DeclareLaunchArgument, ExecuteProcess
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    ur_robot_driver  = get_package_share_directory('ur_robot_driver')
    ur_moveit_config = get_package_share_directory('ur_moveit_config')
    ur_suctionbot    = get_package_share_directory('ur_suctionbot')

    description_file = os.path.join(ur_suctionbot, 'urdf', 'ur_with_suction.urdf.xacro')

    # ── Launch arguments ──────────────────────────────────────────────────────
    mock_arg = DeclareLaunchArgument(
        'use_mock_hardware',
        default_value='false',
        description='Use mock hardware (true) or real robot (false)',
        choices=['true', 'false'],
    )

    robot_ip_arg = DeclareLaunchArgument(
        'robot_ip',
        default_value='192.168.0.155',
        description='IP address of the real robot (ignored for mock hardware)',
    )

    

    use_mock_hardware = LaunchConfiguration('use_mock_hardware')
    robot_ip          = LaunchConfiguration('robot_ip')
    
    # ── UR driver ─────────────────────────────────────────────────────────────
    # ros2 launch ur_robot_driver ur_control.launch.py   \
    #   ur_type:=ur10e   \
    #   robot_ip:=yyy.yyy.yyy.yyy   \
    #   use_mock_hardware:=true   \
    #   description_file:=$(ros2 pkg prefix ur_suctionbot)/share/ur_suctionbot/urdf/ur_with_suction.urdf.xacro
    ur_control = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(ur_robot_driver, 'launch', 'ur_control.launch.py')
        ),
        launch_arguments={
            'ur_type':           'ur10e',
            'robot_ip':           robot_ip,
            'use_mock_hardware':  use_mock_hardware,
            'launch_rviz':       'true',
            'description_file':   description_file,
        }.items(),
    )

    # ── MoveIt2 + RViz + Servo ────────────────────────────────────────────────
    # ros2 launch ur_moveit_config ur_moveit.launch.py \
    #   ur_type:=ur10e   \
    #   launch_rviz:=true   \
    #   launch_servo:=true   \
    #   use_mock_hardware:=true
    ur_moveit = ExecuteProcess(
        cmd=[
            'ros2', 'launch', 'ur_moveit_config', 'ur_moveit.launch.py',
            'ur_type:=ur10e',
            ['use_mock_hardware:=', use_mock_hardware],
            'launch_rviz:=false',
            'launch_servo:=true',
        ],
        output='screen',
    )


    return LaunchDescription([
        mock_arg,
        robot_ip_arg,
        ur_control,
        TimerAction(period=5.0, actions=[ur_moveit]),
    ])