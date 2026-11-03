# Compact successor to SensorBundle. Camera JPEGs only; no tactile JPEGs.
# Original host read-completion timestamps are preserved in every nested header.
std_msgs/Header header
uint64 sequence
string reference_sensor
# Span across all four camera stamps AND both tactile pressure stamps.
uint64 span_ns
# In configured camera order: usb_camera_0, usb_camera_1, gopro, realsense.
sensor_msgs/CompressedImage[4] images
# Calibrated 0..1 32FC1 pressure arrays: tactile_0, tactile_1.
sensor_msgs/Image[2] pressures
