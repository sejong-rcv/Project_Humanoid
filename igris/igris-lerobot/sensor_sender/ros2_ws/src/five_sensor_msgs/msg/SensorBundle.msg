# header.stamp is the reference camera's ORIGINAL host reception time.
# Every nested header keeps its own original stamp and sensor name/frame_id.
# This is software alignment of host delivery times, not hardware exposure sync.
std_msgs/Header header
uint64 sequence
string reference_sensor
# max(image stamps) - min(image stamps), nanoseconds.
uint64 span_ns
# Five JPEG images, in sensors.yaml order; identify by header.frame_id.
sensor_msgs/CompressedImage[5] images
# Two unsmoothed 32FC1 matrices; stamps exactly match the tactile images.
sensor_msgs/Image[2] pressures
