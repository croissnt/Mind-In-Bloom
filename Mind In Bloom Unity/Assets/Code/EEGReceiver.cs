using UnityEngine;
using OscJack;

public class EEGReceiver : MonoBehaviour
{
    public int port = 6969;

    // Other scripts can read these
    public float Alpha { get; private set; }
    public float Beta  { get; private set; }
    public float Theta { get; private set; }
    public float Gamma { get; private set; }
    public float FullFreq { get; private set; }

    OscServer server;

    void OnEnable()
    {
        server = new OscServer(port);
        server.MessageDispatcher.AddCallback("/alpha", (addr, data) => Alpha = data.GetElementAsFloat(0));
        server.MessageDispatcher.AddCallback("/beta",  (addr, data) => Beta  = data.GetElementAsFloat(0));
        server.MessageDispatcher.AddCallback("/theta", (addr, data) => Theta = data.GetElementAsFloat(0));
        server.MessageDispatcher.AddCallback("/gamma", (addr, data) => Gamma = data.GetElementAsFloat(0));
        server.MessageDispatcher.AddCallback("/full-freq", (addr, data) => FullFreq = data.GetElementAsFloat(0));
    }

    void OnDisable()
    {
        server?.Dispose();
    }

    void Update()
    {
        Debug.Log($"Alpha: {Alpha}  Beta: {Beta}  Theta: {Theta}  Gamma: {Gamma}");
    }
}