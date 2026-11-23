# from emotiv_lsl.emotiv_epoc_x import EmotivEpocX

# if __name__ == "__main__":
#     emotiv_epoc_x = EmotivEpocX()
#     emotiv_epoc_x.main_loop()

from threading import Event, Thread
from emotiv_lsl.emotiv_epoc_x import EmotivEpocX
import hid

def start_device_stream(device_path, stop_event):
    try:
        device = EmotivEpocX(device_path=device_path)
        device.main_loop(stop_event=stop_event)
    except Exception as e:
        if not stop_event.is_set():
            print(f"Error starting device stream for path {device_path}: {e}")

if __name__ == "__main__":
    emotiv_devices = [device for device in hid.enumerate() if device['manufacturer_string'] == 'Emotiv' and device['usage'] == 2]
    stop_event = Event()

    threads = []
    if not emotiv_devices:
        print("No Emotiv devices found.")

    for device in emotiv_devices:
        device_path = device['path']
        print(f"Starting thread for device: {device_path}")
        thread = Thread(target=start_device_stream, args=(device_path, stop_event), daemon=True)
        threads.append(thread)
        thread.start()

    try:
        while any(thread.is_alive() for thread in threads):
            for thread in threads:
                thread.join(timeout=0.2)
    except KeyboardInterrupt:
        print("\nCtrl+C detected. Stopping streams...")
        stop_event.set()
    finally:
        stop_event.set()
        for thread in threads:
            thread.join(timeout=2.0)
