using UnityEngine;

public class Converter : MonoBehaviour
{
    [Header("Arousal and Valence (-1 to 1)")]
    [field: SerializeField] public float Arousal { get; private set; }
    [field: SerializeField] public float Valence { get; private set; }

    [Header("Left and Right Hemisphere Information")]
    [field: SerializeField] public float FAA { get; private set; }
    [field: SerializeField, Tooltip("Left Hemisphere")] public float F3 { get; private set; }
    [field: SerializeField, Tooltip("Right Hemisphere")] public float F4 { get; private set; }

    [Header("Wave Information (mean across channels)")]
    [SerializeField] private float Beta;
    [SerializeField] private float Alpha;
    [SerializeField] private float Gamma;
    [SerializeField] private float Theta;

    EEGReceiver receiver;
    const float Eps = 1e-6f;

    void Start()
    {
        receiver = GameObject.Find("EEGReceiver").GetComponent<EEGReceiver>();
    }

    void Update()
    {
        // Left (channels 0-6) vs right (7-13) alpha
        float left = 0f, right = 0f;
        if(receiver != null && receiver.Alpha.Length >= 14)
        {
            for (int i = 0; i < 7; i++) left += receiver.Alpha[i];
            for (int i = 7; i < 14; i++) right += receiver.Alpha[i];

            // Mean of each band across all channels
            Alpha = Mean(receiver.Alpha);
            Beta  = Mean(receiver.Beta);
            Gamma = Mean(receiver.Gamma);
            Theta = Mean(receiver.Theta);
        }

        F3 = left;
        F4 = right;

        // Debug.Log(
        //     $"F3: {F3:F6} | F4: {F4:F6} | " +
        //     $"FAA: {FAA:F6} | Valence: {Valence:F6}"
        // );

        // Valence: already in [-1, 1], clamp as a safety net
        FAA = (F4 - F3) / (F4 + F3 + Eps);
        Valence = Mathf.Clamp(FAA, -1f, 1f);

        // Arousal: ratio -> log -> tanh -> [-1, 1]
        float ratio = (Beta + Gamma) / (Alpha + Theta + Eps);
        Arousal = Mathf.Clamp((float)System.Math.Tanh(Mathf.Log(ratio + Eps)), -1f, 1f);
    }

    static float Mean(float[] a)
    {
        float sum = 0f;
        for (int i = 0; i < a.Length; i++) sum += a[i];
        return sum / a.Length;
    }
}