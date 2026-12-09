using UnityEngine;

public class LightController : MonoBehaviour
{
    public Light sun;
    public Material SkyboxMaterial;

    [Header("Lighting Bounds")]
    public float DefaultSunIntensity = 35f;
    public float LowSunIntensity = 0f;
    public float DefaultSkyboxExposure = 1.75f;
    public float LowSkyboxExposure = 0.3f;

    [Header("Smoothing")]
    [Tooltip("How fast the lighting reacts to arousal changes (lower = slower glide)")]
    public float transitionSpeed = 0.5f;

    EmotionDetector emotionGraph;
    float currentSmoothedArousal;

    void Start()
    {
        emotionGraph = FindAnyObjectByType<EmotionDetector>();
        
        // Start at neutral (0) or match initial arousal if available
        currentSmoothedArousal = emotionGraph != null ? emotionGraph.Arousal : 0f;
        ApplyLighting(currentSmoothedArousal);
    }

    void Update()
    {
        if (emotionGraph == null) return;

        // Slowly glide our tracked arousal toward the live arousal value
        currentSmoothedArousal = Mathf.MoveTowards(
            currentSmoothedArousal, 
            emotionGraph.Arousal, 
            transitionSpeed * Time.deltaTime
        );

        ApplyLighting(currentSmoothedArousal);
    }

    void ApplyLighting(float arousal)
    {
        // Convert [-0.75, 0.75] to [0, 1] (total span is 1.5)
        float t = Mathf.Clamp01((arousal + 0.75f) / 1.5f);

        // Weighted average without Lerp
        sun.intensity = LowSunIntensity + (DefaultSunIntensity - LowSunIntensity) * t;
        float exposure = LowSkyboxExposure + (DefaultSkyboxExposure - LowSkyboxExposure) * t;

        SkyboxMaterial.SetFloat("_Exposure", exposure);
    }

}
