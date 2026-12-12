/****************************************************************************
 *
 *   Copyright (c) 2026 PX4 Development Team. All rights reserved.
 *
 ****************************************************************************/

#pragma once

#include <gz/msgs/double.pb.h>
#include <gz/msgs/float_v.pb.h>
#include <gz/sim/Model.hh>
#include <gz/sim/System.hh>
#include <gz/sim/Types.hh>
#include <gz/transport/Node.hh>

#include <array>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <string>

namespace px4
{

// Adds a fixed deflection bias to the control surface commands before they
// reach the joint position controllers. The bias is supplied at runtime on a
// Gazebo transport topic, so it can be engaged after the vehicle is airborne
// and is not visible to the PX4 allocator (it enters the loop as an execution
// side disturbance). Actual joint positions are logged from the ECM for
// verification.
class ServoBiasPlugin :
	public gz::sim::System,
	public gz::sim::ISystemConfigure,
	public gz::sim::ISystemPreUpdate
{
public:
	void Configure(const gz::sim::Entity &entity,
		       const std::shared_ptr<const sdf::Element> &sdf,
		       gz::sim::EntityComponentManager &ecm,
		       gz::sim::EventManager &event_mgr) override;

	void PreUpdate(const gz::sim::UpdateInfo &info,
		       gz::sim::EntityComponentManager &ecm) override;

private:
	static constexpr int kControlJointCount = 6;

	void rawCommandCallback(int index, const gz::msgs::Double &msg);
	void biasCallback(const gz::msgs::Float_V &msg);
	void publishBiasedCommand(int index, double raw_rad);

	gz::sim::Model _model{gz::sim::kNullEntity};
	std::string _model_name;
	std::array<gz::sim::Entity, kControlJointCount> _joint_entities{};
	std::array<std::string, kControlJointCount> _joint_names;
	gz::transport::Node _node;
	std::array<gz::transport::Node::Publisher, kControlJointCount> _biased_pubs;

	std::mutex _mutex;
	std::array<double, kControlJointCount> _raw_rad{};
	std::array<double, kControlJointCount> _bias_rad{};
	std::array<double, kControlJointCount> _commanded_rad{};
	bool _has_raw{false};

	std::string _bias_topic;
	double _max_angle_rad{};
	double _log_rate_hz{100.0};
	double _last_log_time_sec{-1.0};
	std::FILE *_log_file{nullptr};
	bool _has_log_header{false};
};

} // namespace px4
