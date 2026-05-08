from adxl355 import Adxl355
import time
accelerometer = Adxl355()
id = accelerometer.read_register(0x00)
print(f"Device ID: {hex(id)}")
while True:

	x,y,z = accelerometer.get_axis()
	print(f"acceleration - X: {x} g, Y: {y} g, Z: {z} g")
	time.sleep(0.01)
