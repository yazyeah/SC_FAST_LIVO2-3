// ====================== laserPosegraphOptimization.cpp (full) ======================
/**
 * @file laserPosegraphOptimization.cpp
 * @brief
 * 1. Detect the keyframes
 * 2. Maintain the Gtsam-based pose graph
 * 3. Detect the radius-search-based loop closure, and add them to the pose graph
 */

#include <fstream>
#include <math.h>
#include <vector>
#include <mutex>
#include <queue>
#include <thread>
#include <iostream>
#include <string>
#include <optional>
#include <cmath>
#include <sstream>
#include <iomanip>
#include <limits>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/search/impl/search.hpp>
#include <pcl/range_image/range_image.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/common/common.h>
#include <pcl/common/transforms.h>
#include <pcl/filters/extract_indices.h>
#include <pcl/registration/icp.h>
#include <pcl/io/pcd_io.h>
#include <pcl/filters/filter.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/octree/octree_pointcloud_voxelcentroid.h>
#include <pcl/filters/crop_box.h>
#include <pcl_conversions/pcl_conversions.h>

#include <ros/ros.h>
#include <sensor_msgs/Imu.h>
#include <sensor_msgs/PointCloud2.h>
#include <sensor_msgs/NavSatFix.h>
#include <tf/transform_datatypes.h>
#include <tf/transform_broadcaster.h>
#include <nav_msgs/Odometry.h>
#include <nav_msgs/Path.h>
#include <geometry_msgs/PoseStamped.h>

#include "voxel_map.h"
#include "common_lib.h"
#include <memory>
#include "utils/types.h"

#include <Eigen/Dense>
#include <ceres/ceres.h>

#include <gtsam/inference/Symbol.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/nonlinear/Marginals.h>
#include <gtsam/geometry/Rot3.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/geometry/Rot2.h>
#include <gtsam/geometry/Pose2.h>
#include <gtsam/slam/PriorFactor.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/navigation/GPSFactor.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <gtsam/nonlinear/ISAM2.h>

#include "aloam_velodyne/common.h"
#include "aloam_velodyne/tic_toc.h"

#include "scancontext/Scancontext.h"

#include <visualization_msgs/Marker.h>
#include <visualization_msgs/MarkerArray.h>

std::atomic_bool gtSAMgraphMade{false};
std::mutex mtxMap;
std::mutex mtxKeyframes;
extern std::vector<pcl::PointCloud<pcl::PointXYZI>::Ptr> keyframeClouds; // not used here

pcl::PointCloud<pcl::PointXYZI>::Ptr globalMap(new pcl::PointCloud<pcl::PointXYZI>);
float mapviz_filter_size = 0.1f;

// ===== voxel map 相关 =====
class VoxelMapManager;
class VoxelPlane;                 // 需要前置声明以便 stub 返回类型可见
using VoxelMapManagerPtr = std::shared_ptr<VoxelMapManager>;
class VoxelOctoTree;

VoxelMapManagerPtr g_voxel_map = nullptr;
VoxelMapManager*   voxelmap_manager = nullptr;

// 本地互斥量（替代外部 mKF）
static std::mutex kfMutex;

// GTSAM 全局
gtsam::NonlinearFactorGraph gtSAMgraph;
gtsam::Values              initialEstimate;
gtsam::ISAM2*              isam = nullptr;
gtsam::Values              isamCurrentEstimate;

using namespace gtsam;
using std::cout;
using std::endl;

double keyframeMeterGap;
double keyframeDegGap, keyframeRadGap;
double translationAccumulated = 1000000.0;
double rotaionAccumulated     = 1000000.0;

bool isNowKeyFrame = false;

#define PC_MAX_RADIUS 3.0

Pose6D odom_pose_prev {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
Pose6D odom_pose_curr {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

std::queue<nav_msgs::Odometry::ConstPtr>        odometryBuf;
std::queue<sensor_msgs::PointCloud2ConstPtr>    fullResBuf;
std::queue<sensor_msgs::NavSatFix::ConstPtr>    gpsBuf;
std::queue<std::pair<int, int>>                 scLoopICPBuf;

std::mutex mBuf;
std::mutex mICPFilter;
std::mutex mtxICP;
std::mutex mtxPosegraph;
std::mutex mtxRecentPose;

double timeLaserOdometry = 0.0;
double timeLaser         = 0.0;

pcl::PointCloud<PointType>::Ptr laserCloudFullRes(new pcl::PointCloud<PointType>());
pcl::PointCloud<PointType>::Ptr laserCloudMapAfterPGO(new pcl::PointCloud<PointType>());

std::vector<pcl::PointCloud<PointType>::Ptr> keyframeLaserClouds;
std::vector<Pose6D> keyframePoses;
std::vector<Pose6D> keyframePosesUpdated;
std::vector<double> keyframeTimes;
int recentIdxUpdated = 0;

std::map<int, int>                               loopIndexContainer;
pcl::KdTreeFLANN<pcl::PointXYZ>::Ptr             kdtreeHistoryKeyPoses(new pcl::KdTreeFLANN<pcl::PointXYZ>());
ros::Publisher                                   pubLoopConstraintEdge;

noiseModel::Diagonal::shared_ptr priorNoise;
noiseModel::Diagonal::shared_ptr odomNoise;
noiseModel::Base::shared_ptr     robustLoopNoise;
noiseModel::Base::shared_ptr     robustGPSNoise;

pcl::VoxelGrid<PointType> downSizeFilterScancontext;
SCManager                  scManager;
double                     scDistThres, scMaximumRadius;

pcl::VoxelGrid<PointType> downSizeFilterICP;

pcl::PointCloud<PointType>::Ptr laserCloudMapPGO(new pcl::PointCloud<PointType>());
pcl::VoxelGrid<PointType>       downSizeFilterMapPGO;
bool                            laserCloudMapPGORedraw = true;

bool                       useGPS = true;
sensor_msgs::NavSatFix::ConstPtr currGPS;
bool                       hasGPSforThisKF      = false;
bool                       gpsOffsetInitialized = false;
double                     gpsAltitudeInitOffset = 0.0;
double                     recentOptimizedX = 0.0;
double                     recentOptimizedY = 0.0;

ros::Publisher pubMapAftPGO, pubOdomAftPGO, pubPathAftPGO;
ros::Publisher pubLoopScanLocal, pubLoopSubmapLocal;
ros::Publisher pubOdomRepubVerifier;

std::string save_directory;
std::string pgKITTIformat, pgScansDirectory;
std::string odomKITTIformat;
std::fstream pgTimeSaveStream;

ros::Publisher pubKeyFramesId;

double historyKeyframeSearchRadius;
double historyKeyframeSearchTimeDiff;
int    historyKeyframeSearchNum;
double loopClosureFrequency;
int    graphUpdateTimes;
double graphUpdateFrequency;
double loopNoiseScore;
double vizmapFrequency;
double vizPathFrequency;
double speedFactor;
ros::Publisher pubLoopScanLocalRegisted;
double loopFitnessScoreThreshold;

std::string padZeros(int val, int num_digits = 6) {
  std::ostringstream out;
  out << std::internal << std::setfill('0') << std::setw(num_digits) << val;
  return out.str();
}

gtsam::Pose3 Pose6DtoGTSAMPose3(const Pose6D& p) {
  return gtsam::Pose3(gtsam::Rot3::RzRyRx(p.roll, p.pitch, p.yaw),
                      gtsam::Point3(p.x, p.y, p.z));
}

void saveOdometryVerticesKITTIformat(std::string _filename) {
  std::fstream stream(_filename.c_str(), std::fstream::out);
  for (const auto& _pose6d : keyframePoses) {
    gtsam::Pose3 pose = Pose6DtoGTSAMPose3(_pose6d);
    Point3 t = pose.translation();
    Rot3   R = pose.rotation();
    auto col1 = R.column(1);
    auto col2 = R.column(2);
    auto col3 = R.column(3);

    stream << col1.x() << " " << col2.x() << " " << col3.x() << " " << t.x() << " "
           << col1.y() << " " << col2.y() << " " << col3.y() << " " << t.y() << " "
           << col1.z() << " " << col2.z() << " " << col3.z() << " " << t.z() << std::endl;
  }
}

void saveOptimizedVerticesKITTIformat(gtsam::Values _estimates, std::string _filename) {
  using namespace gtsam;
  std::fstream stream(_filename.c_str(), std::fstream::out);
  for (const auto& key_value : _estimates) {
    auto p = dynamic_cast<const GenericValue<Pose3>*>(&key_value.value);
    if (!p) continue;
    const Pose3& pose = p->value();

    Point3 t = pose.translation();
    Rot3   R = pose.rotation();
    auto col1 = R.column(1);
    auto col2 = R.column(2);
    auto col3 = R.column(3);

    stream << col1.x() << " " << col2.x() << " " << col3.x() << " " << t.x() << " "
           << col1.y() << " " << col2.y() << " " << col3.y() << " " << t.y() << " "
           << col1.z() << " " << col2.z() << " " << col3.z() << " " << t.z() << std::endl;
  }
}

void laserOdometryHandler(const nav_msgs::Odometry::ConstPtr& _laserOdometry) {
  std::lock_guard<std::mutex> lk(mBuf);
  odometryBuf.push(_laserOdometry);
}

void laserCloudFullResHandler(const sensor_msgs::PointCloud2ConstPtr& _laserCloudFullRes) {
  std::lock_guard<std::mutex> lk(mBuf);
  fullResBuf.push(_laserCloudFullRes);
}

void gpsHandler(const sensor_msgs::NavSatFix::ConstPtr& _gps) {
  if (!useGPS) return;
  std::lock_guard<std::mutex> lk(mBuf);
  gpsBuf.push(_gps);
}

void initNoises(void) {
  gtsam::Vector priorNoiseVector6(6);
  priorNoiseVector6 << 1e-12, 1e-12, 1e-12, 1e-12, 1e-12, 1e-12;
  priorNoise = noiseModel::Diagonal::Variances(priorNoiseVector6);

  gtsam::Vector odomNoiseVector6(6);
  odomNoiseVector6 << 1e-6, 1e-6, 1e-6, 1e-4, 1e-4, 1e-4;
  odomNoise = noiseModel::Diagonal::Variances(odomNoiseVector6);

  gtsam::Vector robustNoiseVector6(6);
  robustNoiseVector6 << loopNoiseScore, loopNoiseScore, loopNoiseScore,
                         loopNoiseScore, loopNoiseScore, loopNoiseScore;
  robustLoopNoise = gtsam::noiseModel::Robust::Create(
      gtsam::noiseModel::mEstimator::Cauchy::Create(1),
      gtsam::noiseModel::Diagonal::Variances(robustNoiseVector6));

  double bigNoiseTolerentToXY = 1e9;
  double gpsAltitudeNoiseScore = 250.0;
  gtsam::Vector robustNoiseVector3(3);
  robustNoiseVector3 << bigNoiseTolerentToXY, bigNoiseTolerentToXY, gpsAltitudeNoiseScore;
  robustGPSNoise = gtsam::noiseModel::Robust::Create(
      gtsam::noiseModel::mEstimator::Cauchy::Create(1),
      gtsam::noiseModel::Diagonal::Variances(robustNoiseVector3));

  if (isam == nullptr) {
    gtsam::ISAM2Params params;
    params.relinearizeThreshold = 0.1;
    params.relinearizeSkip      = 1;
    isam = new gtsam::ISAM2(params);
  }
}

Pose6D getOdom(nav_msgs::Odometry::ConstPtr _odom) {
  auto tx = _odom->pose.pose.position.x;
  auto ty = _odom->pose.pose.position.y;
  auto tz = _odom->pose.pose.position.z;

  double roll, pitch, yaw;
  geometry_msgs::Quaternion quat = _odom->pose.pose.orientation;
  tf::Matrix3x3(tf::Quaternion(quat.x, quat.y, quat.z, quat.w)).getRPY(roll, pitch, yaw);

  return Pose6D{tx, ty, tz, roll, pitch, yaw,
                static_cast<double>(_odom->header.seq)};  // fix narrowing
}

Pose6D diffTransformation(const Pose6D& _p1, const Pose6D& _p2) {
  Eigen::Affine3f SE3_p1 = pcl::getTransformation(_p1.x, _p1.y, _p1.z, _p1.roll, _p1.pitch, _p1.yaw);
  Eigen::Affine3f SE3_p2 = pcl::getTransformation(_p2.x, _p2.y, _p2.z, _p2.roll, _p2.pitch, _p2.yaw);
  Eigen::Matrix4f SE3_delta0 = SE3_p1.matrix().inverse() * SE3_p2.matrix();
  Eigen::Affine3f SE3_delta; SE3_delta.matrix() = SE3_delta0;
  float dx, dy, dz, droll, dpitch, dyaw;
  pcl::getTranslationAndEulerAngles(SE3_delta, dx, dy, dz, droll, dpitch, dyaw);
  return Pose6D{double(std::abs(dx)), double(std::abs(dy)), double(std::abs(dz)),
                double(std::abs(droll)), double(std::abs(dpitch)), double(std::abs(dyaw))};
}

pcl::PointCloud<PointType>::Ptr local2global(const pcl::PointCloud<PointType>::Ptr& cloudIn,
                                             const Pose6D& tf) {
  pcl::PointCloud<PointType>::Ptr cloudOut(new pcl::PointCloud<PointType>());
  int cloudSize = cloudIn->size();
  cloudOut->resize(cloudSize);

  Eigen::Affine3f transCur = pcl::getTransformation(tf.x, tf.y, tf.z, tf.roll, tf.pitch, tf.yaw);

  int numberOfCores = 16;
  #pragma omp parallel for num_threads(numberOfCores)
  for (int i = 0; i < cloudSize; ++i) {
    const auto& pointFrom = cloudIn->points[i];
    cloudOut->points[i].x = transCur(0,0) * pointFrom.x + transCur(0,1) * pointFrom.y + transCur(0,2) * pointFrom.z + transCur(0,3);
    cloudOut->points[i].y = transCur(1,0) * pointFrom.x + transCur(1,1) * pointFrom.y + transCur(1,2) * pointFrom.z + transCur(1,3); // FIX
    cloudOut->points[i].z = transCur(2,0) * pointFrom.x + transCur(2,1) * pointFrom.y + transCur(2,2) * pointFrom.z + transCur(2,3);
    cloudOut->points[i].intensity = pointFrom.intensity;
  }
  return cloudOut;
}

void pubPath(void) {
  nav_msgs::Odometry odomAftPGO;
  nav_msgs::Path     pathAftPGO;
  pathAftPGO.header.frame_id = "camera_init";

  kfMutex.lock();
  for (int node_idx = 0; node_idx < recentIdxUpdated; node_idx++) {
    const Pose6D& pose_est = keyframePosesUpdated.at(node_idx);

    nav_msgs::Odometry odomAftPGOthis;
    odomAftPGOthis.header.frame_id = "camera_init";
    odomAftPGOthis.child_frame_id  = "/aft_pgo";
    odomAftPGOthis.header.stamp    = ros::Time().fromSec(keyframeTimes.at(node_idx));
    odomAftPGOthis.pose.pose.position.x = pose_est.x;
    odomAftPGOthis.pose.pose.position.y = pose_est.y;
    odomAftPGOthis.pose.pose.position.z = pose_est.z;
    odomAftPGOthis.pose.pose.orientation = tf::createQuaternionMsgFromRollPitchYaw(pose_est.roll, pose_est.pitch, pose_est.yaw);
    odomAftPGO = odomAftPGOthis;

    geometry_msgs::PoseStamped poseStampAftPGO;
    poseStampAftPGO.header = odomAftPGOthis.header;
    poseStampAftPGO.pose   = odomAftPGOthis.pose.pose;

    pathAftPGO.header.stamp = odomAftPGOthis.header.stamp;
    pathAftPGO.header.frame_id = "camera_init";
    pathAftPGO.poses.push_back(poseStampAftPGO);
  }
  kfMutex.unlock();

  if (odomAftPGO.pose.pose.position.x != 0 || odomAftPGO.pose.pose.position.y != 0 || odomAftPGO.pose.pose.position.z != 0) {
    pubOdomAftPGO.publish(odomAftPGO);
    pubPathAftPGO.publish(pathAftPGO);

    static tf::TransformBroadcaster br;
    tf::Transform transform;
    tf::Quaternion q;
    transform.setOrigin(tf::Vector3(odomAftPGO.pose.pose.position.x, odomAftPGO.pose.pose.position.y, odomAftPGO.pose.pose.position.z));
    q.setW(odomAftPGO.pose.pose.orientation.w);
    q.setX(odomAftPGO.pose.pose.orientation.x);
    q.setY(odomAftPGO.pose.pose.orientation.y);
    q.setZ(odomAftPGO.pose.pose.orientation.z);
    transform.setRotation(q);
    br.sendTransform(tf::StampedTransform(transform, odomAftPGO.header.stamp, "camera_init", "/aft_pgo"));
  }
}

void updatePoses(void) {
  kfMutex.lock();
  for (int node_idx = 0; node_idx < int(isamCurrentEstimate.size()); node_idx++) {
    Pose6D& p = keyframePosesUpdated[node_idx];
    p.x = isamCurrentEstimate.at<gtsam::Pose3>(node_idx).translation().x();
    p.y = isamCurrentEstimate.at<gtsam::Pose3>(node_idx).translation().y();
    p.z = isamCurrentEstimate.at<gtsam::Pose3>(node_idx).translation().z();
    p.roll  = isamCurrentEstimate.at<gtsam::Pose3>(node_idx).rotation().roll();
    p.pitch = isamCurrentEstimate.at<gtsam::Pose3>(node_idx).rotation().pitch();
    p.yaw   = isamCurrentEstimate.at<gtsam::Pose3>(node_idx).rotation().yaw();
  }

  if (voxelmap_manager != nullptr) {
    voxelmap_manager->updateWithOptimizedPoses(keyframePosesUpdated);
    std::cout << "[PGO] Updated voxel map with " << keyframePosesUpdated.size() << " optimized poses\n";
  } else {
    std::cout << "[PGO] Warning: voxelmap_manager is null, cannot update voxel map\n";
  }
  kfMutex.unlock();

  mtxRecentPose.lock();
  const gtsam::Pose3& lastOptimizedPose = isamCurrentEstimate.at<gtsam::Pose3>(int(isamCurrentEstimate.size()) - 1);
  recentOptimizedX = lastOptimizedPose.translation().x();
  recentOptimizedY = lastOptimizedPose.translation().y();
  recentIdxUpdated = int(keyframePosesUpdated.size()) - 1;
  mtxRecentPose.unlock();
}

void runISAM2opt() {
  gtsam::NonlinearFactorGraph local_graph;
  gtsam::Values               local_values;

  {
    std::lock_guard<std::mutex> lk(mtxPosegraph);
    // 复制+清空（你的 GTSAM 没有 NonlinearFactorGraph::swap）
    local_graph = gtSAMgraph;
    gtSAMgraph  = gtsam::NonlinearFactorGraph();

    for (const auto& kv : initialEstimate) {
      local_values.insert(kv.key, kv.value);
    }
    initialEstimate.clear();
  }

  if (!local_graph.empty() || !local_values.empty()) {
    isam->update(local_graph, local_values);
    for (int i = graphUpdateTimes; i > 0; --i) {
      isam->update();
    }
    isamCurrentEstimate = isam->calculateEstimate();
    updatePoses();
    pubPath();
  }
}

pcl::PointCloud<PointType>::Ptr transformPointCloud(pcl::PointCloud<PointType>::Ptr cloudIn,
                                                    gtsam::Pose3 transformIn) {
  pcl::PointCloud<PointType>::Ptr cloudOut(new pcl::PointCloud<PointType>());
  int cloudSize = cloudIn->size();
  cloudOut->resize(cloudSize);

  Eigen::Affine3f transCur = pcl::getTransformation(
      transformIn.translation().x(), transformIn.translation().y(), transformIn.translation().z(),
      transformIn.rotation().roll(), transformIn.rotation().pitch(), transformIn.rotation().yaw());

  int numberOfCores = 8;
  #pragma omp parallel for num_threads(numberOfCores)
  for (int i = 0; i < cloudSize; ++i) {
    auto* pointFrom = &cloudIn->points[i];
    cloudOut->points[i].x = transCur(0,0) * pointFrom->x + transCur(0,1) * pointFrom->y + transCur(0,2) * pointFrom->z + transCur(0,3);
    cloudOut->points[i].y = transCur(1,0) * pointFrom->x + transCur(1,1) * pointFrom->y + transCur(1,2) * pointFrom->z + transCur(1,3);
    cloudOut->points[i].z = transCur(2,0) * pointFrom->x + transCur(2,1) * pointFrom->y + transCur(2,2) * pointFrom->z + transCur(2,3);
    cloudOut->points[i].intensity = pointFrom->intensity;
  }
  return cloudOut;
}

void loopFindNearKeyframesCloud(pcl::PointCloud<PointType>::Ptr& nearKeyframes,
                                const int& key, const int& submap_size, const int& root_idx) {
  nearKeyframes->clear();
  for (int i = -submap_size; i <= submap_size; ++i) {
    int keyNear = root_idx + i;
    if (keyNear < 0 || keyNear >= int(keyframeLaserClouds.size()))
      continue;
    kfMutex.lock();
    *nearKeyframes += *local2global(keyframeLaserClouds[keyNear], keyframePosesUpdated[keyNear]);
    kfMutex.unlock();
  }

  if (nearKeyframes->empty()) return;

  pcl::PointCloud<PointType>::Ptr cloud_temp(new pcl::PointCloud<PointType>());
  downSizeFilterICP.setInputCloud(nearKeyframes);
  downSizeFilterICP.filter(*cloud_temp);
  *nearKeyframes = *cloud_temp;
}

bool loopFindNearKeyframes(pcl::PointCloud<PointType>::Ptr& nearKeyframes,
                           const int& key, const int& searchNum) {
  if (!nearKeyframes) nearKeyframes.reset(new pcl::PointCloud<PointType>());
  nearKeyframes->clear();

  std::vector<pcl::PointCloud<PointType>::Ptr> localClouds;
  std::vector<Pose6D>                          localPoses;
  {
    std::lock_guard<std::mutex> lk(kfMutex);
    const int cloudSize = static_cast<int>(keyframeLaserClouds.size());
    if (cloudSize == 0) return false;

    int s = std::max(0, key - std::max(0, searchNum));
    int e = std::min(cloudSize - 1, key + std::max(0, searchNum));
    localClouds.reserve(e - s + 1);
    localPoses.reserve (e - s + 1);
    for (int i = s; i <= e; ++i) {
      localClouds.push_back(keyframeLaserClouds[i]);
      localPoses.push_back(keyframePosesUpdated[i]);
    }
  }

  for (size_t i = 0; i < localClouds.size(); ++i) {
    const auto& srcPtr = localClouds[i];
    if (!srcPtr || srcPtr->empty()) continue;
    auto transformed = local2global(srcPtr, localPoses[i]);
    *nearKeyframes += *transformed;
  }
  if (nearKeyframes->points.empty()) return false;

  nearKeyframes->width  = static_cast<uint32_t>(nearKeyframes->points.size());
  nearKeyframes->height = 1;
  nearKeyframes->is_dense = false;

  {
    std::lock_guard<std::mutex> lk(mICPFilter);
    pcl::PointCloud<PointType>::Ptr cloud_temp(new pcl::PointCloud<PointType>());
    downSizeFilterICP.setInputCloud(nearKeyframes);
    downSizeFilterICP.filter(*cloud_temp);
    nearKeyframes->swap(*cloud_temp);
  }
  return true;
}

Eigen::Affine3f Pose6dToAffine3f(Pose6D pose) {
  return pcl::getTransformation(pose.x, pose.y, pose.z, pose.roll, pose.pitch, pose.yaw);
}

gtsam::Pose3 Pose6dTogtsamPose3(Pose6D pose) {
  return gtsam::Pose3(gtsam::Rot3::RzRyRx(double(pose.roll), double(pose.pitch), double(pose.yaw)),
                      gtsam::Point3(double(pose.x), double(pose.y), double(pose.z)));
}

gtsam::Pose3 doICPVirtualRelative(const pcl::PointCloud<PointType>::Ptr& cloudFrom,
                                  const pcl::PointCloud<PointType>::Ptr& cloudTo,
                                  int idx1, int idx2) {
  pcl::IterativeClosestPoint<PointType, PointType> icp;
  icp.setMaxCorrespondenceDistance(150);
  icp.setMaximumIterations(100);
  icp.setTransformationEpsilon(1e-6);
  icp.setEuclideanFitnessEpsilon(1e-6);
  icp.setRANSACIterations(0);

  icp.setInputSource(cloudFrom);
  icp.setInputTarget(cloudTo);
  pcl::PointCloud<PointType>::Ptr aligned(new pcl::PointCloud<PointType>());
  icp.align(*aligned);

  sensor_msgs::PointCloud2 alignedMsg;
  pcl::toROSMsg(*aligned, alignedMsg);
  alignedMsg.header.frame_id = "camera_init";
  pubLoopScanLocalRegisted.publish(alignedMsg);

  if (!icp.hasConverged() || icp.getFitnessScore() > loopFitnessScoreThreshold) {
    std::cout << "[SC loop] ICP failed (" << icp.getFitnessScore()
              << " > " << loopFitnessScoreThreshold << ")\n";
    return gtsam::Pose3();
  }

  float x, y, z, roll, pitch, yaw;
  Eigen::Affine3f correctionLidarFrame(Eigen::Affine3f(icp.getFinalTransformation()));
  Eigen::Affine3f tWrong   = Pose6dToAffine3f(keyframePosesUpdated[idx1]);
  Eigen::Affine3f tCorrect = correctionLidarFrame * tWrong;
  pcl::getTranslationAndEulerAngles(tCorrect, x, y, z, roll, pitch, yaw);

  gtsam::Pose3 poseFrom = Pose3(Rot3::RzRyRx(roll, pitch, yaw), Point3(x, y, z));
  gtsam::Pose3 poseTo   = Pose6dTogtsamPose3(keyframePosesUpdated[idx2]);
  return poseFrom.between(poseTo);
}

gtsam::Pose3 doICPVirtualRelative(const int& _curr_kf_idx, const int& _loop_kf_idx) {
  pcl::PointCloud<PointType>::Ptr cureKeyframeCloud(new pcl::PointCloud<PointType>());
  pcl::PointCloud<PointType>::Ptr targetKeyframeCloud(new pcl::PointCloud<PointType>());
  loopFindNearKeyframes(cureKeyframeCloud, _curr_kf_idx, 0);
  loopFindNearKeyframes(targetKeyframeCloud, _loop_kf_idx, historyKeyframeSearchNum);

  sensor_msgs::PointCloud2 cureKeyframeCloudMsg;
  pcl::toROSMsg(*cureKeyframeCloud, cureKeyframeCloudMsg);
  cureKeyframeCloudMsg.header.frame_id = "camera_init";
  pubLoopScanLocal.publish(cureKeyframeCloudMsg);

  sensor_msgs::PointCloud2 targetKeyframeCloudMsg;
  pcl::toROSMsg(*targetKeyframeCloud, targetKeyframeCloudMsg);
  targetKeyframeCloudMsg.header.frame_id = "camera_init";
  pubLoopSubmapLocal.publish(targetKeyframeCloudMsg);

  pcl::IterativeClosestPoint<PointType, PointType> icp;
  icp.setMaxCorrespondenceDistance(150);
  icp.setMaximumIterations(100);
  icp.setTransformationEpsilon(1e-6);
  icp.setEuclideanFitnessEpsilon(1e-6);
  icp.setRANSACIterations(0);

  icp.setInputSource(cureKeyframeCloud);
  icp.setInputTarget(targetKeyframeCloud);
  pcl::PointCloud<PointType>::Ptr unused_result(new pcl::PointCloud<PointType>());
  icp.align(*unused_result);

  sensor_msgs::PointCloud2 cureKeyframeCloudRegMsg;
  pcl::toROSMsg(*unused_result, cureKeyframeCloudRegMsg);
  cureKeyframeCloudRegMsg.header.frame_id = "camera_init";
  pubLoopScanLocalRegisted.publish(cureKeyframeCloudRegMsg);

  if (icp.hasConverged() == false || icp.getFitnessScore() > loopFitnessScoreThreshold) {
    std::cout << "[SC loop] ICP fitness test failed (" << icp.getFitnessScore()
              << " > " << loopFitnessScoreThreshold << "). Reject this SC loop.\n";
    return gtsam::Pose3();
  } else {
    std::cout << "[SC loop] ICP fitness test passed (" << icp.getFitnessScore()
              << " < " << loopFitnessScoreThreshold << "). Add this SC loop.\n";
  }

  float x, y, z, roll, pitch, yaw;
  Eigen::Affine3f correctionLidarFrame;
  correctionLidarFrame = icp.getFinalTransformation();

  Eigen::Affine3f tWrong   = Pose6dToAffine3f(keyframePosesUpdated[_curr_kf_idx]);
  Eigen::Affine3f tCorrect = correctionLidarFrame * tWrong;
  pcl::getTranslationAndEulerAngles(tCorrect, x, y, z, roll, pitch, yaw);

  gtsam::Pose3 poseFrom = Pose3(Rot3::RzRyRx(roll, pitch, yaw), Point3(x, y, z));
  gtsam::Pose3 poseTo   = Pose6dTogtsamPose3(keyframePosesUpdated[_loop_kf_idx]);
  return poseFrom.between(poseTo);
}

void process_pg() {
  while (1) {
    while (!odometryBuf.empty() && !fullResBuf.empty()) {
      mBuf.lock();
      while (!odometryBuf.empty() && odometryBuf.front()->header.stamp.toSec() < fullResBuf.front()->header.stamp.toSec())
        odometryBuf.pop();
      if (odometryBuf.empty()) {
        mBuf.unlock();
        break;
      }

      timeLaserOdometry = odometryBuf.front()->header.stamp.toSec();
      timeLaser         = fullResBuf.front()->header.stamp.toSec();

      laserCloudFullRes->clear();
      pcl::PointCloud<PointType>::Ptr thisKeyFrame(new pcl::PointCloud<PointType>());
      pcl::fromROSMsg(*fullResBuf.front(), *thisKeyFrame);
      fullResBuf.pop();

      Pose6D pose_curr = getOdom(odometryBuf.front());
      odometryBuf.pop();

      double eps = 0.1;
      while (!gpsBuf.empty()) {
        auto thisGPS     = gpsBuf.front();
        auto thisGPSTime = thisGPS->header.stamp.toSec();
        if (std::abs(thisGPSTime - timeLaserOdometry) < eps) {
          currGPS = thisGPS;
          hasGPSforThisKF = true;
          break;
        } else {
          hasGPSforThisKF = false;
        }
        gpsBuf.pop();
      }
      mBuf.unlock();

      odom_pose_prev = odom_pose_curr;
      odom_pose_curr = pose_curr;
      Pose6D dtf = diffTransformation(odom_pose_prev, odom_pose_curr);

      double delta_translation = std::sqrt(dtf.x*dtf.x + dtf.y*dtf.y + dtf.z*dtf.z);
      translationAccumulated += delta_translation;
      rotaionAccumulated     += (dtf.roll + dtf.pitch + dtf.yaw);

      if (translationAccumulated > keyframeMeterGap || rotaionAccumulated > keyframeRadGap) {
        isNowKeyFrame = true;
        translationAccumulated = 0.0;
        rotaionAccumulated     = 0.0;
      } else {
        isNowKeyFrame = false;
      }
      if (!isNowKeyFrame) continue;

      if (!gpsOffsetInitialized) {
        if (hasGPSforThisKF) {
          gpsAltitudeInitOffset = currGPS->altitude;
          gpsOffsetInitialized  = true;
        }
      }

      // 从体素地图拿邻域体素（注意 4 个参数）
      std::vector<VoxelPlane*> keyframe_voxels;
      if (g_voxel_map) {
        keyframe_voxels = g_voxel_map->getVoxelsInRange(pose_curr.x, pose_curr.y, pose_curr.z, PC_MAX_RADIUS);
      }

      kfMutex.lock();
      keyframeLaserClouds.push_back(thisKeyFrame);
      keyframePoses.push_back(pose_curr);
      {
        std_msgs::Header keyFrameHeader;
        keyFrameHeader.seq   = pose_curr.seq;
        keyFrameHeader.stamp = ros::Time::now();
        pubKeyFramesId.publish(keyFrameHeader);
      }
      keyframePosesUpdated.push_back(pose_curr);
      keyframeTimes.push_back(timeLaserOdometry);

      // laserPosegraphOptimization.cpp 约703行
      if (g_voxel_map && g_voxel_map->octree()) {
         scManager.makeAndSaveScancontextAndKeys(g_voxel_map->octree(), pose_curr);
      } else {
          ROS_DEBUG("[PGO] octree() is null; skip ScanContext update.");
      }


      laserCloudMapPGORedraw = true;
      kfMutex.unlock();

      const int prev_node_idx = keyframePoses.size() - 2;
      const int curr_node_idx = keyframePoses.size() - 1;

      if (!gtSAMgraphMade) {
        const int init_node_idx = 0;
        gtsam::Pose3 poseOrigin = Pose6DtoGTSAMPose3(keyframePoses.at(init_node_idx));

        std::lock_guard<std::mutex> lk(mtxPosegraph);
        gtSAMgraph.add(gtsam::PriorFactor<gtsam::Pose3>(init_node_idx, poseOrigin, priorNoise));
        initialEstimate.insert(init_node_idx, poseOrigin);

        gtSAMgraphMade = true;
        cout << "posegraph prior node " << init_node_idx << " added\n";
      } else {
        gtsam::Pose3 poseFrom = Pose6DtoGTSAMPose3(keyframePoses.at(prev_node_idx));
        gtsam::Pose3 poseTo   = Pose6DtoGTSAMPose3(keyframePoses.at(curr_node_idx));

        std::lock_guard<std::mutex> lk(mtxPosegraph);
        gtSAMgraph.add(gtsam::BetweenFactor<gtsam::Pose3>(prev_node_idx, curr_node_idx,
                                                          poseFrom.between(poseTo), odomNoise));

        if (hasGPSforThisKF) {
          double curr_altitude_offseted = currGPS->altitude - gpsAltitudeInitOffset;
          mtxRecentPose.lock();
          gtsam::Point3 gpsConstraint(recentOptimizedX, recentOptimizedY, curr_altitude_offseted);
          mtxRecentPose.unlock();
          gtSAMgraph.add(gtsam::GPSFactor(curr_node_idx, gpsConstraint, robustGPSNoise));
          cout << "GPS factor added at node " << curr_node_idx << endl;
        }
        initialEstimate.insert(curr_node_idx, poseTo);

        if (curr_node_idx % 100 == 0)
          cout << "posegraph odom node " << curr_node_idx << " added.\n";
      }

      std::string curr_node_idx_str = padZeros(curr_node_idx);
      pcl::io::savePCDFileBinary(pgScansDirectory + curr_node_idx_str + ".pcd", *thisKeyFrame);
      pgTimeSaveStream << timeLaser << std::endl;
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
}

void performSCLoopClosure(void) {
  if (int(keyframePoses.size()) < scManager.NUM_EXCLUDE_RECENT) return;

  auto detectResult = scManager.detectLoopClosureID();
  int SCclosestHistoryFrameID = detectResult.first;
  if (SCclosestHistoryFrameID != -1) {
    const int prev_node_idx = SCclosestHistoryFrameID;
    const int curr_node_idx = keyframePoses.size() - 1;
    cout << "Loop detected! - between " << prev_node_idx << " and " << curr_node_idx << "\n";

    std::lock_guard<std::mutex> lk(mBuf);
    scLoopICPBuf.push(std::pair<int, int>(prev_node_idx, curr_node_idx));
  }
}

pcl::PointCloud<pcl::PointXYZ>::Ptr vector2pc(const std::vector<Pose6D> vectorPose6d) {
  pcl::PointCloud<pcl::PointXYZ>::Ptr res(new pcl::PointCloud<pcl::PointXYZ>);
  for (auto p : vectorPose6d) {
    res->points.emplace_back(p.x, p.y, p.z);
  }
  return res;
}

bool detectLoopClosureDistance(int* loopKeyCur, int* loopKeyPre) {
  auto it = loopIndexContainer.find(*loopKeyCur);
  if (it != loopIndexContainer.end()) return false;

  pcl::PointCloud<pcl::PointXYZ>::Ptr copy_cloudKeyPoses3D = vector2pc(keyframePoses);
  std::vector<int>   pointSearchIndLoop;
  std::vector<float> pointSearchSqDisLoop;
  kdtreeHistoryKeyPoses->setInputCloud(copy_cloudKeyPoses3D);
  kdtreeHistoryKeyPoses->radiusSearch(copy_cloudKeyPoses3D->back(), historyKeyframeSearchRadius,
                                      pointSearchIndLoop, pointSearchSqDisLoop, 0);

  for (int i = 0; i < (int)pointSearchIndLoop.size(); ++i) {
    int id = pointSearchIndLoop[i];
    if (std::abs(keyframeTimes[id] - keyframeTimes[*loopKeyCur]) > historyKeyframeSearchTimeDiff) {
      *loopKeyPre = id;
      break;
    }
  }
  if (*loopKeyPre == -1 || *loopKeyCur == *loopKeyPre) return false;
  return true;
}

void performRSLoopClosure(void) {
  if (keyframePoses.empty()) return;

  int loopKeyCur = keyframePoses.size() - 1;
  int loopKeyPre = -1;
  if (detectLoopClosureDistance(&loopKeyCur, &loopKeyPre)) {
    cout << "Loop detected! - between " << loopKeyPre << " and " << loopKeyCur << "\n";
    std::lock_guard<std::mutex> lk(mBuf);
    scLoopICPBuf.push(std::pair<int, int>(loopKeyPre, loopKeyCur));
    loopIndexContainer[loopKeyCur] = loopKeyPre;
  } else {
    return;
  }
}

void visualizeLoopClosure() {
  if (loopIndexContainer.empty()) return;

  visualization_msgs::MarkerArray markerArray;

  visualization_msgs::Marker markerNode;
  markerNode.header.frame_id = "camera_init";
  markerNode.header.stamp    = ros::Time().fromSec(keyframeTimes.back());
  markerNode.action = visualization_msgs::Marker::ADD;
  markerNode.type   = visualization_msgs::Marker::SPHERE_LIST;
  markerNode.ns     = "loop_nodes";
  markerNode.id     = 0;
  markerNode.pose.orientation.w = 1;
  markerNode.scale.x = 0.3; markerNode.scale.y = 0.3; markerNode.scale.z = 0.3;
  markerNode.color.r = 0; markerNode.color.g = 0.8; markerNode.color.b = 1;
  markerNode.color.a = 1;

  visualization_msgs::Marker markerEdge;
  markerEdge.header.frame_id = "camera_init";
  markerEdge.header.stamp    = ros::Time().fromSec(keyframeTimes.back());
  markerEdge.action = visualization_msgs::Marker::ADD;
  markerEdge.type   = visualization_msgs::Marker::LINE_LIST;
  markerEdge.ns     = "loop_edges";
  markerEdge.id     = 1;
  markerEdge.pose.orientation.w = 1;
  markerEdge.scale.x = 0.1;
  markerEdge.color.r = 0.9; markerEdge.color.g = 0.9; markerEdge.color.b = 0; // 正确写法
  markerEdge.color.a = 1;

  for (auto it = loopIndexContainer.begin(); it != loopIndexContainer.end(); ++it) {
    int key_cur = it->first;
    int key_pre = it->second;
    geometry_msgs::Point p;
    p.x = keyframePosesUpdated[key_cur].x;
    p.y = keyframePosesUpdated[key_cur].y;
    p.z = keyframePosesUpdated[key_cur].z;
    markerNode.points.push_back(p);
    markerEdge.points.push_back(p);
    p.x = keyframePosesUpdated[key_pre].x;
    p.y = keyframePosesUpdated[key_pre].y;
    p.z = keyframePosesUpdated[key_pre].z;
    markerNode.points.push_back(p);
    markerEdge.points.push_back(p);
  }

  markerArray.markers.push_back(markerNode);
  markerArray.markers.push_back(markerEdge);
  pubLoopConstraintEdge.publish(markerArray);
}

void process_lcd(void) {
  ros::Rate rate(loopClosureFrequency);
  while (ros::ok()) {
    rate.sleep();
    // performSCLoopClosure();
    performRSLoopClosure();
    visualizeLoopClosure();
  }
}

void process_icp(void) {
  while (1) {
    while (!scLoopICPBuf.empty()) {
      if (scLoopICPBuf.size() > 30) {
        ROS_WARN("Too many loop clousre candidates to be ICPed is waiting ... Do process_lcd less frequently (adjust loopClosureFrequency)");
      }

      mBuf.lock();
      std::pair<int, int> loop_idx_pair = scLoopICPBuf.front();
      scLoopICPBuf.pop();
      mBuf.unlock();

      const int prev_node_idx = loop_idx_pair.first;
      const int curr_node_idx = loop_idx_pair.second;
      auto cloudFromPtr = keyframeLaserClouds[prev_node_idx];
      auto cloudToPtr   = keyframeLaserClouds[curr_node_idx];

      pcl::PointCloud<PointType>::Ptr cloudFrom(new pcl::PointCloud<PointType>(*cloudFromPtr));
      pcl::PointCloud<PointType>::Ptr cloudTo  (new pcl::PointCloud<PointType>(*cloudToPtr));

      auto relative_pose = doICPVirtualRelative(cloudFrom, cloudTo, prev_node_idx, curr_node_idx);

      if (!relative_pose.equals(gtsam::Pose3::identity())) {
        std::lock_guard<std::mutex> lk(mtxPosegraph);
        gtSAMgraph.add(gtsam::BetweenFactor<gtsam::Pose3>(curr_node_idx, prev_node_idx, relative_pose, robustLoopNoise));
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
}

void process_viz_path(void) {
  float hz = vizPathFrequency;
  ros::Rate rate(hz);
  while (ros::ok()) {
    rate.sleep();
    if (recentIdxUpdated > 1) {
      pubPath();
    }
  }
}

void process_isam() {
  const float hz = graphUpdateFrequency;
  ros::Rate rate(hz);
  while (ros::ok()) {
    rate.sleep();
    if (gtSAMgraphMade) {
      runISAM2opt();
      saveOptimizedVerticesKITTIformat(isamCurrentEstimate, pgKITTIformat);
      saveOdometryVerticesKITTIformat(odomKITTIformat);
    }
  }
}

void pubMap() {
  pcl::PointCloud<pcl::PointXYZI>::Ptr input(new pcl::PointCloud<pcl::PointXYZI>);
  {
    std::lock_guard<std::mutex> lk(mtxMap);
    if (!globalMap || globalMap->empty()) return;
    *input = *globalMap;
  }

  input->width  = static_cast<uint32_t>(input->points.size());
  input->height = 1;
  input->is_dense = true;

  pcl::VoxelGrid<pcl::PointXYZI> vg;
  vg.setLeafSize(mapviz_filter_size, mapviz_filter_size, mapviz_filter_size);
  vg.setInputCloud(input);

  pcl::PointCloud<pcl::PointXYZI>::Ptr down(new pcl::PointCloud<pcl::PointXYZI>);
  vg.filter(*down);

  down->width  = static_cast<uint32_t>(down->points.size());
  down->height = 1;
  down->is_dense = true;

  sensor_msgs::PointCloud2 msg;
  pcl::toROSMsg(*down, msg);
  msg.header.frame_id = "map";
  msg.header.stamp    = ros::Time::now();
  pubMapAftPGO.publish(msg);
}

void process_viz_map(void) {
  ros::Rate rate(vizmapFrequency);
  while (ros::ok()) {
    rate.sleep();
    if (recentIdxUpdated > 1) {
      pubMap();
    }
  }
}

int main(int argc, char** argv) {
  ros::init(argc, argv, "laserPGO");
  ros::NodeHandle nh;

  nh.param<std::string>("save_directory", save_directory, "/");
  pgKITTIformat   = save_directory + "optimized_poses.txt";
  odomKITTIformat = save_directory + "odom_poses.txt";
  pgTimeSaveStream = std::fstream(save_directory + "times.txt", std::fstream::out);
  pgTimeSaveStream.precision(std::numeric_limits<double>::max_digits10);
  pgScansDirectory = save_directory + "Scans/";
  auto unused = system((std::string("exec rm -r ") + pgScansDirectory).c_str());
  unused      = system((std::string("mkdir -p ") + pgScansDirectory).c_str());

  nh.param<double>("keyframe_meter_gap", keyframeMeterGap, 2.0);
  nh.param<double>("keyframe_deg_gap",   keyframeDegGap,   10.0);
  keyframeRadGap = deg2rad(keyframeDegGap);

  nh.param<double>("sc_dist_thres", scDistThres, 0.2);
  nh.param<double>("sc_max_radius", scMaximumRadius, 80.0);

  nh.param<double>("historyKeyframeSearchRadius", historyKeyframeSearchRadius, 10.0);
  nh.param<double>("historyKeyframeSearchTimeDiff", historyKeyframeSearchTimeDiff, 30.0);
  nh.param<int>("historyKeyframeSearchNum", historyKeyframeSearchNum, 25);
  nh.param<double>("loopNoiseScore", loopNoiseScore, 0.5);
  nh.param<int>("graphUpdateTimes", graphUpdateTimes, 2);
  nh.param<double>("loopFitnessScoreThreshold", loopFitnessScoreThreshold, 0.3);

  nh.param<double>("speedFactor", speedFactor, 1);
  {
    nh.param<double>("loopClosureFrequency",  loopClosureFrequency,  2);
    loopClosureFrequency *= speedFactor;
    nh.param<double>("graphUpdateFrequency",  graphUpdateFrequency,  1.0);
    graphUpdateFrequency  *= speedFactor;
    nh.param<double>("vizmapFrequency",       vizmapFrequency,       0.1);
    vizmapFrequency       *= speedFactor;
    nh.param<double>("vizPathFrequency",      vizPathFrequency,      10);
    vizPathFrequency      *= speedFactor;
  }

  ISAM2Params parameters;
  parameters.relinearizeThreshold = 0.01;
  parameters.relinearizeSkip      = 1;
  isam = new ISAM2(parameters);
  initNoises();

  scManager.setSCdistThres(scDistThres);
  scManager.setMaximumRadius(scMaximumRadius);

  float filter_size = 0.4;
  downSizeFilterScancontext.setLeafSize(filter_size, filter_size, filter_size);
  downSizeFilterICP.setLeafSize(filter_size, filter_size, filter_size);

  double mapVizFilterSize;
  nh.param<double>("mapviz_filter_size", mapVizFilterSize, 0.4);
  downSizeFilterMapPGO.setLeafSize(mapVizFilterSize, mapVizFilterSize, mapVizFilterSize);

  ros::Subscriber subLaserCloudFullRes = nh.subscribe<sensor_msgs::PointCloud2>("/cloud_registered_local", 100, laserCloudFullResHandler);
  ros::Subscriber subLaserOdometry     = nh.subscribe<nav_msgs::Odometry>("/aft_mapped_to_init", 100, laserOdometryHandler);
  ros::Subscriber subGPS               = nh.subscribe<sensor_msgs::NavSatFix>("/gps/fix", 100, gpsHandler);

  pubOdomAftPGO       = nh.advertise<nav_msgs::Odometry>("/aft_pgo_odom", 100);
  pubOdomRepubVerifier= nh.advertise<nav_msgs::Odometry>("/repub_odom", 100);

  pubKeyFramesId      = nh.advertise<std_msgs::Header>("/key_frames_ids", 10);

  pubLoopConstraintEdge    = nh.advertise<visualization_msgs::MarkerArray>("/loop_closure_constraints", 1);
  pubLoopScanLocalRegisted = nh.advertise<sensor_msgs::PointCloud2>("/loop_scan_local_registed", 100);

  pubPathAftPGO = nh.advertise<nav_msgs::Path>("/aft_pgo_path", 100);
  pubMapAftPGO  = nh.advertise<sensor_msgs::PointCloud2>("/aft_pgo_map", 100);

  pubLoopScanLocal  = nh.advertise<sensor_msgs::PointCloud2>("/loop_scan_local", 100);
  pubLoopSubmapLocal= nh.advertise<sensor_msgs::PointCloud2>("/loop_submap_local", 100);

  std::thread posegraph_slam {process_pg};
  std::thread lc_detection   {process_lcd};
  std::thread icp_calculation{process_icp};
  std::thread isam_update    {process_isam};

  std::thread viz_map        {process_viz_map};
  // std::thread viz_path     {process_viz_path};

  ros::spin();
  return 0;
}

// =================== 可选：当未链接真实 voxel_map 实现时，提供 stub ===================
#ifdef PGO_FORCE_VOXELMAP_STUB
// 仅当没链接到真正实现库时才会参与编译/链接
// 注意：签名需与 voxel_map.h 中一致
VoxelOctoTree* VoxelMapManager::getVoxelMap() { return nullptr; }

void VoxelMapManager::updateWithOptimizedPoses(const std::vector<Pose6D>&) {
  // no-op
}

std::vector<VoxelPlane*> VoxelMapManager::getVoxelsInRange(double, double, double, double) {
  return {};
}
#endif
// ====================== END FILE ======================
