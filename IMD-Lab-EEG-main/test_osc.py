from pythonosc.udp_client import SimpleUDPClient
import random, time

c = SimpleUDPClient("127.0.0.1", 6969)
print("Sending fake data... press Ctrl+C to stop")
while True:
    for addr in ["/alpha", "/beta", "/theta", "/gamma"]:
        c.send_message(addr, [random.random() for _ in range(14)])
    time.sleep(0.1)