cmake_minimum_required(VERSION 3.0.2)
project(pgo CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE Debug)

# 只保留必需的 catkin 组件
find_package(catkin REQUIRED COMPONENTS
  roscpp
  sensor_msgs
  nav_msgs
  geometry_msgs
  visualization_msgs
  tf
  pcl_ros
  pcl_conversions
  cv_bridge
  image_transport
)

find_package(Eigen3 REQUIRED)
find_package(OpenCV REQUIRED)
find_package(PCL REQUIRED)
find_package(GTSAM REQUIRED)
# Sophus 有些环境是系统库、有些是catkin包，这里先静默找系统库
find_package(Sophus QUIET)

# ---- 这三行是“可选”的 vikit 家族，找到就用，找不到就算了 ----
find_package(vikit_common QUIET)
find_package(vikit_ros QUIET)
find_package(vikit_cameras QUIET)

catkin_package(
  CATKIN_DEPENDS roscpp sensor_msgs nav_msgs geometry_msgs visualization_msgs tf
                 pcl_ros pcl_conversions cv_bridge image_transport
)

include_directories(
  include
  ${catkin_INCLUDE_DIRS}
  ${OpenCV_INCLUDE_DIRS}
  ${PCL_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIRS}
  ${GTSAM_INCLUDE_DIRS}
  ${GTSAM_INCLUDE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/../SC_FAST_LIVO2/include
  # 可选 vikit 头文件（存在才会生效）
  ${vikit_common_INCLUDE_DIRS}
  ${vikit_ros_INCLUDE_DIRS}
  ${vikit_cameras_INCLUDE_DIRS}
)

add_executable(alaserPGO
  src/laserPosegraphOptimization.cpp
  include/scancontext/Scancontext.cpp
)

add_dependencies(alaserPGO ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})

# 调试：ASan（发布时可去掉这两行，并换成 -O3）
target_compile_options(alaserPGO PRIVATE -fsanitize=address -fno-omit-frame-pointer -O1 -g)
target_link_options(alaserPGO PRIVATE -fsanitize=address)

# 兼容不同的 GTSAM 目标名
if (TARGET GTSAM::gtsam)
  set(GTSAM_TARGET GTSAM::gtsam)
elseif (TARGET gtsam)
  set(GTSAM_TARGET gtsam)
elseif (GTSAM_LIBRARIES)
  set(GTSAM_TARGET ${GTSAM_LIBRARIES})
else()
  message(FATAL_ERROR "Found GTSAM but no usable target/lib variable")
endif()

target_link_libraries(alaserPGO
  ${GTSAM_TARGET}
  ${catkin_LIBRARIES}
  ${OpenCV_LIBS}
  ${PCL_LIBRARIES}
)

# Sophus（找到就链上）
if (TARGET Sophus::Sophus)
  target_link_libraries(alaserPGO Sophus::Sophus)
elseif (TARGET sophus)
  target_link_libraries(alaserPGO sophus)
endif()

# vikit 三个包：优先用它们导出的库变量，其次尝试直接链目标（不同仓库导出方式不同）
foreach(pkg vikit_common vikit_ros vikit_cameras)
  if (DEFINED ${pkg}_LIBRARIES)
    target_link_libraries(alaserPGO ${${pkg}_LIBRARIES})
  endif()
  if (TARGET ${pkg})
    target_link_libraries(alaserPGO ${pkg})
  endif()
endforeach()

# 这些是你的工作区里可能存在的本地库（存在才链接），避免未定义引用：
foreach(dep lio laser_mapping vio pre imu_proc imu_processing)
  if (TARGET ${dep})
    target_link_libraries(alaserPGO ${dep})
    add_dependencies(alaserPGO ${dep})
  endif()
endforeach()
