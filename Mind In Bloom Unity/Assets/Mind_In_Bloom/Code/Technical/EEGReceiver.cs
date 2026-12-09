using UnityEngine;
using OscJack;

public class EEGReceiver : MonoBehaviour
{
    public int port = 6969;

    // Same order as the Python channel_names list
    public const int AF3 = 0, F7 = 1, F3 = 2, FC5 = 3, T7 = 4, P7 = 5, O1 = 6,
                     O2 = 7, P8 = 8, T8 = 9, FC6 = 10, F4 = 11, F8 = 12, AF4 = 13;

    public float[] Alpha = new float[14];
    public float[] Beta  = new float[14];
    public float[] Theta = new float[14];
    public float[] Gamma = new float[14];

    OscServer server;

    void OnEnable()
    {
        server = new OscServer(port);
        server.MessageDispatcher.AddCallback("/alpha", (a, d) => Store(Alpha, d));
        server.MessageDispatcher.AddCallback("/beta",  (a, d) => Store(Beta,  d));
        server.MessageDispatcher.AddCallback("/theta", (a, d) => Store(Theta, d));
        server.MessageDispatcher.AddCallback("/gamma", (a, d) => Store(Gamma, d));
    }

    void Store(float[] target, OscDataHandle data)
    {
        for (int i = 0; i < target.Length; i++)
            target[i] = data.GetElementAsFloat(i);
    }

    void OnDisable() => server?.Dispose();
}