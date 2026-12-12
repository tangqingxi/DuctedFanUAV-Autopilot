/****************************************************************************
 *
 *   Copyright (c) 2026 PX4 Development Team. All rights reserved.
 *
 ****************************************************************************/

#include "ServoBiasPlugin.hpp"

#include <gz/math/Helpers.hh>
#include <gz/plugin/Register.hh>
#include <gz/sim/components/JointPosition.hh>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>

using namespace px4;

namespace
{

template<typename T>
void ReadIfPresent(const std::shared_ptr<const sdf::Element> &sdf, const std::string &name, T &value)
{
	if (sdf->HasElement(name)) {
		value = sdf->Get<T>(name);
	}
}

constexpr double kRadToDeg = 180.0 / GZ_PI;
constexpr double kDegToRad = GZ_PI / 180.0;
constexpr int kControlJointCount = 6;

} // namespace

void ServoBiasPlugin::Configure(const gz::sim::Entity &entity,
				const std::shared_ptr<const sdf::Element> &sdf,
				gz::sim::EntityComponentManager &ecm,
				gz::sim::EventManager &)
{
	_model = gz::sim::Model(entity);

	if (!_model.Valid(ecm)) {
		gzerr << "[ServoBiasPlugin] Plugin must be attached to a model entity.\n";
		return;
	}

	_model_name = _model.Name(ecm);

	for (int i = 0; i < kControlJointCount; ++i) {
		const std::string tag = "control_joint_name_" + std::to_string(i + 1);
		_joint_names[i] = "CS" + std::to_string(i + 1) + "_joint";

		if (sdf->HasElement(tag)) {
			_joint_names[i] = sdf->Get<std::string>(tag);
		}

		_joint_entities[i] = _model.JointByName(ecm, _joint_names[i]);

		if (_joint_entities[i] == gz::sim::kNullEntity) {
			gzerr << "[ServoBiasPlugin] Joint " << _joint_names[i] << " not found.\n";
		}
	}

	std::string bias_topic{"servo_bias"};
	ReadIfPresent(sdf, "bias_topic", bias_topic);

	double max_angle_deg{40.0};
	ReadIfPresent(sdf, "max_angle_deg", max_angle_deg);
	_max_angle_rad = max_angle_deg * kDegToRad;

	ReadIfPresent(sdf, "log_rate", _log_rate_hz);

	std::string log_file;
	ReadIfPresent(sdf, "log_file", log_file);

	if (log_file.empty()) {
		const char *env_log = std::getenv("PX4_SERVO_BIAS_LOG");

		if (env_log != nullptr) {
			log_file = env_log;
		}
	}

	if (!log_file.empty()) {
		_log_file = std::fopen(log_file.c_str(), "w");

		if (_log_file != nullptr) {
			gzmsg << "[ServoBiasPlugin] Logging servo bias trace to " << log_file << "\n";

		} else {
			gzwarn << "[ServoBiasPlugin] Failed to open " << log_file << " for writing.\n";
		}
	}

	_bias_topic = "/model/" + _model_name + "/" + bias_topic;

	for (int i = 0; i < kControlJointCount; ++i) {
		const std::string raw_topic = "/model/" + _model_name + "/servo_" + std::to_string(i);
		const std::string biased_topic = "/model/" + _model_name + "/servo_cmd_" + std::to_string(i);

		_biased_pubs[i] = _node.Advertise<gz::msgs::Double>(biased_topic);

		if (!_biased_pubs[i].Valid()) {
			gzerr << "[ServoBiasPlugin] Failed to advertise " << biased_topic << ".\n";
		}

		if (!_node.Subscribe<gz::msgs::Double>(raw_topic, [this, i](const gz::msgs::Double &msg) {
		rawCommandCallback(i, msg);
		})) {
			gzerr << "[ServoBiasPlugin] Failed to subscribe to " << raw_topic << ".\n";
		}
	}

	if (!_node.Subscribe(_bias_topic, &ServoBiasPlugin::biasCallback, this)) {
		gzerr << "[ServoBiasPlugin] Failed to subscribe to " << _bias_topic << ".\n";
	}

	gzmsg << "[ServoBiasPlugin] Servo bias path active for " << _model_name
	      << " (raw servo_N -> servo_cmd_N, bias topic " << _bias_topic << ")\n";
}

void ServoBiasPlugin::rawCommandCallback(const int index, const gz::msgs::Double &msg)
{
	double biased = 0.0;

	{
		std::lock_guard<std::mutex> lock(_mutex);
		_raw_rad[index] = msg.data();
		biased = std::clamp(_raw_rad[index] + _bias_rad[index], -_max_angle_rad, _max_angle_rad);
		_commanded_rad[index] = biased;
		_has_raw = true;
	}

	publishBiasedCommand(index, biased);
}

void ServoBiasPlugin::biasCallback(const gz::msgs::Float_V &msg)
{
	if (msg.data_size() != kControlJointCount) {
		gzerr << "[ServoBiasPlugin] Bias message must contain " << kControlJointCount
		      << " values (received " << msg.data_size() << ").\n";
		return;
	}

	std::array<double, kControlJointCount> biased{};
	bool has_raw = false;

	{
		std::lock_guard<std::mutex> lock(_mutex);
		has_raw = _has_raw;

		for (int i = 0; i < kControlJointCount; ++i) {
			_bias_rad[i] = static_cast<double>(msg.data(i)) * kDegToRad;
			_commanded_rad[i] = std::clamp(_raw_rad[i] + _bias_rad[i], -_max_angle_rad, _max_angle_rad);
			biased[i] = _commanded_rad[i];
		}
	}

	gzmsg << "[ServoBiasPlugin] Bias update [deg]:";

	for (int i = 0; i < kControlJointCount; ++i) {
		gzmsg << " " << msg.data(i);
	}

	gzmsg << "\n";

	if (has_raw) {
		for (int i = 0; i < kControlJointCount; ++i) {
			publishBiasedCommand(i, biased[i]);
		}
	}
}

void ServoBiasPlugin::publishBiasedCommand(const int index, const double raw_rad)
{
	if (index < 0 || index >= kControlJointCount || !_biased_pubs[index].Valid()) {
		return;
	}

	gz::msgs::Double msg;
	msg.set_data(raw_rad);
	_biased_pubs[index].Publish(msg);
}

void ServoBiasPlugin::PreUpdate(const gz::sim::UpdateInfo &info,
				gz::sim::EntityComponentManager &ecm)
{
	if (info.paused || _log_file == nullptr) {
		return;
	}

	const double sim_time = std::chrono::duration<double>(info.simTime).count();

	if (_log_rate_hz > 0.0 && _last_log_time_sec >= 0.0
	    && sim_time - _last_log_time_sec < 1.0 / _log_rate_hz) {
		return;
	}

	_last_log_time_sec = sim_time;

	std::array<double, kControlJointCount> raw{};
	std::array<double, kControlJointCount> command{};
	std::array<double, kControlJointCount> bias{};
	std::array<double, kControlJointCount> actual{};

	{
		std::lock_guard<std::mutex> lock(_mutex);
		raw = _raw_rad;
		command = _commanded_rad;
		bias = _bias_rad;
	}

	for (int i = 0; i < kControlJointCount; ++i) {
		if (_joint_entities[i] != gz::sim::kNullEntity) {
			const auto *joint_position = ecm.Component<gz::sim::components::JointPosition>(_joint_entities[i]);

			if (joint_position != nullptr && !joint_position->Data().empty()) {
				actual[i] = joint_position->Data()[0];
			}
		}
	}

	if (!_has_log_header) {
		std::fprintf(_log_file, "sim_time_s");

		for (int i = 0; i < kControlJointCount; ++i) {
			std::fprintf(_log_file, ",raw_%d_deg", i + 1);
		}

		for (int i = 0; i < kControlJointCount; ++i) {
			std::fprintf(_log_file, ",cmd_%d_deg", i + 1);
		}

		for (int i = 0; i < kControlJointCount; ++i) {
			std::fprintf(_log_file, ",actual_%d_deg", i + 1);
		}

		for (int i = 0; i < kControlJointCount; ++i) {
			std::fprintf(_log_file, ",bias_%d_deg", i + 1);
		}

		std::fprintf(_log_file, "\n");
		_has_log_header = true;
	}

	std::fprintf(_log_file, "%.6f", sim_time);

	for (int i = 0; i < kControlJointCount; ++i) {
		std::fprintf(_log_file, ",%.6f", raw[i] * kRadToDeg);
	}

	for (int i = 0; i < kControlJointCount; ++i) {
		std::fprintf(_log_file, ",%.6f", command[i] * kRadToDeg);
	}

	for (int i = 0; i < kControlJointCount; ++i) {
		std::fprintf(_log_file, ",%.6f", actual[i] * kRadToDeg);
	}

	for (int i = 0; i < kControlJointCount; ++i) {
		std::fprintf(_log_file, ",%.6f", bias[i] * kRadToDeg);
	}

	std::fprintf(_log_file, "\n");
	std::fflush(_log_file);
}

GZ_ADD_PLUGIN(
	ServoBiasPlugin,
	gz::sim::System,
	ServoBiasPlugin::ISystemConfigure,
	ServoBiasPlugin::ISystemPreUpdate
)

GZ_ADD_PLUGIN_ALIAS(ServoBiasPlugin, "px4::ServoBiasPlugin")
